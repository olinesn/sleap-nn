"""Workers that average their weights every few hundred steps: local SGD and DiLoCo.

An ordinary multi-GPU run (DDP) all-reduces every gradient on every step, so the
processes must sit on a fast link. Here each of the run's processes trains its own
copy of the model on its own share of the data (the same ``DistributedSampler``
shards an ordinary run uses), with no gradient all-reduce, and every ``sync_every``
of its optimizer steps the processes average their weights:

- ``local_sgd``: every worker takes the average (Stich 2019; Lin et al. 2020).
- ``diloco``: the average's change since the last sync is a pseudo-gradient for an
  outer Nesterov SGD step on the last synced weights (Douillard et al. 2023). This is
  the update torchft's ``DiLoCo`` makes; each worker keeps its own inner optimizer
  state (Adam's moments), as there.

Floating-point buffers (BatchNorm statistics) are averaged in both, never stepped.
The averaging runs on CPU copies over a separate ``gloo`` process group, the one
``torch.distributed`` backend that also connects GPUs of different vendors.

Only the averaging crosses the network between syncs' worth of steps: the run's own
process group (NCCL on CUDA) carries nothing per step but the start-up broadcast
and the epoch-end logging Lightning does in any multi-process run.

torchft (pytorch/torchft) has both algorithms too, with fault tolerance, but tied to
its ``Manager`` and a lighthouse server per job; this module needs neither.
"""

import json
import math
import time
from pathlib import Path
from typing import List, Optional

import torch
import torch.distributed as dist
from lightning.pytorch.callbacks import Callback
from loguru import logger

OUTER_SYNC_METHODS = ("local_sgd", "diloco")


def local_gradients_hook(state, bucket):
    """DDP communication hook that keeps each worker's own gradient.

    DDP calls its hook with each bucket of flattened gradients and copies the
    future's result back into the parameters' ``.grad``. A registered hook is
    responsible for any division by the world size, so returning the bucket
    unchanged leaves every gradient exactly as this worker computed it, and no
    gradient crosses the process group.
    """
    fut = torch.futures.Future()
    fut.set_result(bucket.buffer())
    return fut


def make_outer_sync_strategy(**kwargs):
    """Lightning DDP strategy for an outer-sync run.

    Lightning's DDP launches the processes, shards the data, keeps the run folder's
    files on global rank 0, and broadcasts rank 0's initial weights, so every worker
    starts from the same model. ``broadcast_buffers=False`` stops DDP replacing every
    worker's buffers with rank 0's on each forward; the buffers are averaged at each
    sync instead. ``OuterSyncCallback`` registers ``local_gradients_hook`` itself
    (Lightning registers a ``ddp_comm_hook`` on CUDA only, and the hook must also hold
    on CPU).
    """
    from lightning.pytorch.strategies import DDPStrategy

    kwargs.setdefault("broadcast_buffers", False)
    kwargs.setdefault("find_unused_parameters", False)
    return DDPStrategy(**kwargs)


class OuterSyncCallback(Callback):
    """Average the workers' weights every ``sync_every`` optimizer steps.

    Use with ``make_outer_sync_strategy()``. Every worker must take the same number
    of steps per epoch (sleap-nn's loaders give each rank
    ``train_steps_per_epoch / world_size``), or the averaging collectives would wait
    on each other forever.

    Checkpoints are written at the end of an epoch by global rank 0, so they hold the
    averaged model only when a sync falls there: when ``sync_every`` divides each
    worker's steps per epoch. Otherwise they hold rank 0's own weights, and the run
    starts with a warning. The last step of the last epoch always syncs. A run stopped
    between syncs (early stopping) syncs in ``on_train_end`` and saves
    ``outer_synced.ckpt`` in the run folder.

    Rank 0 writes ``outer_sync_stats.json`` to the run folder: the number of syncs,
    bytes averaged per sync and per step, seconds spent syncing, and per sync the
    workers' RMS distance from their average (``drift_rms``).

    Resuming from a checkpoint starts the outer optimizer afresh (DiLoCo's momentum
    is not saved).
    """

    def __init__(
        self,
        method: str,
        sync_every: int,
        outer_lr: float = 0.7,
        outer_momentum: float = 0.5,
        nesterov: bool = True,
        backend: str = "gloo",
        run_dir: Optional[str] = None,
    ):
        """Set up the callback (no process group is touched until ``setup``)."""
        if method not in OUTER_SYNC_METHODS:
            raise ValueError(
                f"outer_sync.method must be one of {OUTER_SYNC_METHODS}, got {method!r}"
            )
        if int(sync_every) < 1:
            raise ValueError(f"outer_sync.sync_every must be >= 1, got {sync_every}")
        self.method = method
        self.sync_every = int(sync_every)
        self.outer_lr = float(outer_lr)
        self.outer_momentum = float(outer_momentum)
        self.nesterov = bool(nesterov)
        self.backend = backend
        self.run_dir = run_dir

        self._group = None
        self._world = 1
        self._tensors: List[torch.Tensor] = []
        self._n_param_elems = 0
        self._flat: Optional[torch.Tensor] = None
        self._global: Optional[torch.nn.Parameter] = None
        self._outer_opt: Optional[torch.optim.Optimizer] = None
        self._steps = 0
        self._since_sync = 0
        # DiLoCo's last sync: the workers' plain average before the outer step (local
        # SGD's model ends on it anyway). The outer step moves the final weights by
        # momentum gathered over the run, so both are worth scoring.
        self.final_plain_average: Optional[torch.Tensor] = None
        self.stats = {
            "method": method,
            "sync_every": self.sync_every,
            "outer_lr": self.outer_lr if method == "diloco" else None,
            "outer_momentum": self.outer_momentum if method == "diloco" else None,
            "nesterov": self.nesterov if method == "diloco" else None,
            "backend": backend,
            "world_size": 1,
            "syncs": 0,
            "local_steps": 0,
            "bytes_per_sync": 0,
            "bytes_total": 0,
            "sync_seconds": 0.0,
            "allreduce_seconds": 0.0,
            "history": [],
        }

    # -- set-up -------------------------------------------------------------------

    def setup(self, trainer, pl_module, stage):
        """Open the averaging process group (collective: every rank calls it)."""
        if stage != "fit":
            return
        self._world = int(trainer.world_size)
        self.stats["world_size"] = self._world
        if self._world < 2:
            logger.warning(
                f"outer_sync.method={self.method!r} on a single process: nothing to "
                "average, so training is ordinary."
            )
            return
        if not (dist.is_available() and dist.is_initialized()):
            raise RuntimeError(
                "outer_sync needs torch.distributed: run with trainer_devices x "
                "trainer_num_nodes > 1 (one process per device)."
            )
        accumulate = getattr(trainer, "accumulate_grad_batches", 1)
        if accumulate != 1:
            raise ValueError(
                "outer_sync counts training batches as optimizer steps, so it needs "
                f"accumulate_grad_batches == 1 (got {accumulate})."
            )
        self._group = dist.new_group(backend=self.backend)

    def on_train_start(self, trainer, pl_module):
        """Stop the gradient all-reduce and take the starting weights."""
        if self._group is None:
            return
        from torch.nn.parallel import DistributedDataParallel

        ddp = trainer.strategy.model
        if not isinstance(ddp, DistributedDataParallel):
            raise RuntimeError(
                "outer_sync needs Lightning's DDP strategy "
                f"(make_outer_sync_strategy); got {type(ddp).__name__}."
            )
        if ddp.broadcast_buffers:
            raise RuntimeError(
                "outer_sync needs DDP(broadcast_buffers=False): with it on, every "
                "forward copies rank 0's buffers over every worker's."
            )
        ddp.register_comm_hook(state=None, hook=local_gradients_hook)
        self.attach(
            [p for p in pl_module.parameters() if p.requires_grad],
            [b for b in pl_module.buffers() if b.is_floating_point()],
        )
        logger.info(
            f"outer_sync: {self.method}, {self._world} workers, every "
            f"{self.sync_every} steps, {self.stats['bytes_per_sync'] / 1e6:.1f} MB "
            f"per sync over {self.backend}"
        )
        self._warn_if_epochs_end_between_syncs(trainer)

    def _warn_if_epochs_end_between_syncs(self, trainer):
        """Warn when the epochs' checkpoints will hold one worker's own weights."""
        steps = trainer.num_training_batches
        if steps == float("inf") or steps % self.sync_every == 0:
            return
        if trainer.max_epochs == 1:
            return  # the only epoch ends with the last step, which syncs
        logger.warning(
            f"outer_sync: each worker takes {steps} steps per epoch, which sync_every="
            f"{self.sync_every} does not divide, so epochs end between syncs. best.ckpt "
            "(and last.ckpt before the last epoch) will hold global rank 0's own "
            "weights, not the workers' average. To save the average every epoch, make "
            f"train_steps_per_epoch a multiple of {self.sync_every * self._world} "
            f"(sync_every x {self._world} processes)."
        )

    def attach(self, params: List[torch.Tensor], buffers: List[torch.Tensor]):
        """Take the tensors to average and, for DiLoCo, the starting weights.

        Every worker must hold the same weights when this is called (DDP's start-up
        broadcast sees to it).
        """
        self._tensors = list(params) + list(buffers)
        self._n_param_elems = sum(p.numel() for p in params)
        n_total = sum(t.numel() for t in self._tensors)
        pin = torch.cuda.is_available() and any(t.is_cuda for t in self._tensors)
        self._flat = torch.empty(n_total, dtype=torch.float32, pin_memory=pin)
        self.stats["bytes_per_sync"] = n_total * self._flat.element_size()
        self.stats["params"] = self._n_param_elems
        self.stats["buffer_elements"] = n_total - self._n_param_elems

        if self.method == "diloco":
            self._pack()
            self._global = torch.nn.Parameter(
                self._flat[: self._n_param_elems].clone(), requires_grad=False
            )
            self._outer_opt = torch.optim.SGD(
                [self._global],
                lr=self.outer_lr,
                momentum=self.outer_momentum,
                nesterov=self.nesterov and self.outer_momentum > 0,
            )

    # -- the sync -----------------------------------------------------------------

    def _pack(self):
        """Copy every averaged tensor into the flat CPU buffer."""
        offset = 0
        with torch.no_grad():
            for t in self._tensors:
                n = t.numel()
                self._flat[offset : offset + n].copy_(t.detach().reshape(-1))
                offset += n

    def _unpack(self, flat: Optional[torch.Tensor] = None):
        """Copy the flat CPU buffer (or ``flat``, laid out the same) into the model."""
        flat = self._flat if flat is None else flat
        offset = 0
        with torch.no_grad():
            for t in self._tensors:
                n = t.numel()
                t.copy_(flat[offset : offset + n].view_as(t))
                offset += n

    def model_flat(self) -> torch.Tensor:
        """A copy of the model's averaged tensors, laid out as the sync buffer."""
        self._pack()
        return self._flat.clone()

    def load_flat(self, flat: torch.Tensor):
        """Put ``flat`` (from ``model_flat`` or ``final_plain_average``) into the model."""
        self._unpack(flat)

    def _sync(self, trainer=None, last: bool = False):
        """Average every worker's tensors (collective: every rank calls it)."""
        start = time.perf_counter()
        self._pack()
        local = self._flat[: self._n_param_elems].clone()

        t_ar = time.perf_counter()
        dist.all_reduce(self._flat, op=dist.ReduceOp.SUM, group=self._group)
        self._flat.div_(self._world)
        ar_seconds = time.perf_counter() - t_ar

        avg = self._flat[: self._n_param_elems]
        # Each worker's squared distance from the average, summed over workers.
        sq = torch.tensor([float((local - avg).pow(2).sum())], dtype=torch.float64)
        dist.all_reduce(sq, op=dist.ReduceOp.SUM, group=self._group)
        drift_rms = math.sqrt(float(sq) / (self._world * max(1, self._n_param_elems)))
        del local

        record = {"step": self._steps, "drift_rms": drift_rms}
        if self.method == "diloco" and last:
            self.final_plain_average = self._flat.clone()
        if self.method == "diloco":
            with torch.no_grad():
                pseudo_grad = self._global.data - avg
                record["pseudo_grad_rms"] = float(pseudo_grad.pow(2).mean().sqrt())
                self._global.grad = pseudo_grad
                self._outer_opt.step()
                self._global.grad = None
                avg.copy_(self._global.data)
        self._unpack()

        seconds = time.perf_counter() - start
        record["seconds"] = seconds
        self._since_sync = 0
        self.stats["syncs"] += 1
        self.stats["bytes_total"] += self.stats["bytes_per_sync"]
        self.stats["sync_seconds"] += seconds
        self.stats["allreduce_seconds"] += ar_seconds
        self.stats["history"].append(record)

    # -- the hooks that count steps -------------------------------------------------

    def _is_last_step(self, trainer, batch_idx: int) -> bool:
        """Whether this batch is the run's last (from the loop's own counts).

        Lightning's ``is_last_batch`` stays False on loaders that never run out
        (sleap-nn's ``InfiniteDataLoader``), so this reads the number of batches
        Lightning will run per epoch instead.
        """
        max_steps = getattr(trainer, "max_steps", -1)
        if max_steps is not None and max_steps > 0 and trainer.global_step >= max_steps:
            return True
        max_epochs = trainer.max_epochs
        if max_epochs is None or max_epochs < 0:
            return False
        n = trainer.num_training_batches
        if n is None or n == float("inf"):
            return False
        return trainer.current_epoch + 1 >= max_epochs and batch_idx + 1 >= n

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        """Count the optimizer step; sync every ``sync_every`` and at the end."""
        if self._group is None:
            return
        self._steps += 1
        self._since_sync += 1
        last = self._is_last_step(trainer, batch_idx)
        if self._since_sync >= self.sync_every or last:
            self._sync(trainer, last=last)

    def on_train_end(self, trainer, pl_module):
        """Sync any steps a stopped run left, then write the statistics."""
        if self._group is None:
            return
        if self._since_sync > 0:
            logger.warning(
                f"outer_sync: training stopped {self._since_sync} steps after the "
                "last sync; averaging now and saving outer_synced.ckpt (the run's "
                "other checkpoints hold global rank 0's own weights)."
            )
            self._sync(trainer)
            if self.run_dir is not None:
                trainer.save_checkpoint(
                    (Path(self.run_dir) / "outer_synced.ckpt").as_posix()
                )
        self.stats["local_steps"] = self._steps
        self.stats["bytes_per_step"] = (
            self.stats["bytes_total"] / self._steps if self._steps else 0.0
        )
        logger.info(
            f"outer_sync: {self.stats['syncs']} syncs, "
            f"{self.stats['bytes_total'] / 1e9:.2f} GB averaged per worker, "
            f"{self.stats['sync_seconds']:.1f} s syncing"
        )
        if trainer.global_rank == 0 and self.run_dir is not None:
            path = Path(self.run_dir) / "outer_sync_stats.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(self.stats, indent=1))
