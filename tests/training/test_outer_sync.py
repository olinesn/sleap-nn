"""Tests for local SGD / DiLoCo weight averaging (``sleap_nn.training.outer_sync``).

The averaging runs between real processes: each test spawns two CPU workers joined
by a Gloo process group, as a multi-node run would be, and checks what every worker
holds afterwards against the same arithmetic done by hand.
"""

import json
import os
import socket
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from omegaconf import OmegaConf
from packaging.version import Version
from torch import nn

from sleap_nn.config.trainer_config import OuterSyncConfig, TrainerConfig
from sleap_nn.training.outer_sync import OuterSyncCallback, local_gradients_hook

WORLD = 2

# PyTorch's Windows builds from 2.8 to 2.10 lack Gloo's network layer, so the workers stop
# in ``init_process_group``, before any code under test. Strict: once a PyTorch with a
# working Gloo is mistaken for one of these, the tests fail for passing.
starts_workers = pytest.mark.xfail(
    sys.platform == "win32"
    and (2, 8) <= Version(torch.__version__).release[:2] <= (2, 10),
    reason="no Gloo in this PyTorch on Windows (pytorch/pytorch#150381; works from 2.11)",
    raises=mp.ProcessRaisedException,
    strict=True,
)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _init(rank: int, port: int):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)


def _run(fn, tmp_path, *args):
    """Run ``fn(rank, port, out_dir, *args)`` on WORLD processes; return each rank's result."""
    port = _free_port()
    mp.spawn(fn, args=(port, str(tmp_path), *args), nprocs=WORLD, join=True)
    return [torch.load(tmp_path / f"rank{r}.pt") for r in range(WORLD)]


class _Net(nn.Module):
    """A layer with weights and a BatchNorm, whose running stats are buffers."""

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(3, 2)
        self.bn = nn.BatchNorm1d(2)


def _set_weights(net: _Net, value: float):
    with torch.no_grad():
        for i, p in enumerate(net.parameters()):
            p.copy_(torch.full_like(p, value) + 0.01 * i)
        net.bn.running_mean.fill_(10 * value)
        net.bn.running_var.fill_(1 + value)


def _flat_params(net):
    return torch.cat([p.detach().reshape(-1) for p in net.parameters()])


# --- the averaging itself --------------------------------------------------------------


def _worker_local_sgd(rank, port, out_dir):
    _init(rank, port)
    net = _Net()
    _set_weights(net, 0.0)
    cb = OuterSyncCallback("local_sgd", sync_every=1)
    cb._group = dist.new_group(backend="gloo")
    cb._world = WORLD
    cb.attach(
        [p for p in net.parameters()],
        [b for b in net.buffers() if b.is_floating_point()],
    )
    before = []
    for value in ([1.0, 3.0], [-2.0, 6.0]):
        _set_weights(net, value[rank])  # what each worker's own steps left
        before.append(_flat_params(net).clone())
        cb._sync()
    torch.save(
        {
            "params": _flat_params(net),
            "running_mean": net.bn.running_mean.clone(),
            "running_var": net.bn.running_var.clone(),
            "before": before,
            "stats": cb.stats,
        },
        f"{out_dir}/rank{rank}.pt",
    )
    dist.destroy_process_group()


@starts_workers
def test_local_sgd_takes_the_average(tmp_path):
    """Every worker ends with the mean of the weights and buffers they held."""
    r0, r1 = _run(_worker_local_sgd, tmp_path)
    expected = (r0["before"][1] + r1["before"][1]) / 2
    assert torch.allclose(r0["params"], expected)
    assert torch.allclose(r1["params"], expected)
    # Buffers are averaged as well: running_mean 10*v, running_var 1+v.
    assert torch.allclose(r0["running_mean"], torch.full((2,), 10 * (-2.0 + 6.0) / 2))
    assert torch.allclose(r1["running_var"], torch.full((2,), 1 + (-2.0 + 6.0) / 2))
    n_params = sum(p.numel() for p in _Net().parameters())
    stats = r0["stats"]
    assert stats["syncs"] == 2
    assert stats["bytes_per_sync"] == (n_params + 4) * 4  # + running mean and var
    # Worker drift before the 2nd sync: each worker sits 4.0 from the mean.
    assert stats["history"][1]["drift_rms"] == pytest.approx(4.0, rel=1e-6)


def _worker_diloco(rank, port, out_dir, lr, momentum):
    _init(rank, port)
    net = _Net()
    _set_weights(net, 0.5)
    cb = OuterSyncCallback(
        "diloco", sync_every=1, outer_lr=lr, outer_momentum=momentum, nesterov=True
    )
    cb._group = dist.new_group(backend="gloo")
    cb._world = WORLD
    cb.attach(
        [p for p in net.parameters()],
        [b for b in net.buffers() if b.is_floating_point()],
    )
    start = _flat_params(net).clone()
    locals_, after, kept = [], [], []
    for k, offsets in enumerate(([0.2, 0.6], [-0.4, 0.0])):
        with torch.no_grad():
            for p in net.parameters():
                p.add_(offsets[rank])
            net.bn.running_mean.fill_(offsets[rank])
        locals_.append(_flat_params(net).clone())
        cb._sync(last=k == 1)  # the second sync is the run's last
        after.append(_flat_params(net).clone())
        kept.append(cb.final_plain_average is not None)
    # The plain average kept at the last sync, swapped in and out of the model.
    outer = cb.model_flat()
    cb.load_flat(cb.final_plain_average)
    plain = _flat_params(net).clone()
    plain_running_mean = net.bn.running_mean.clone()
    cb.load_flat(outer)
    torch.save(
        {
            "start": start,
            "locals": locals_,
            "after": after,
            "kept": kept,
            "plain": plain,
            "plain_running_mean": plain_running_mean,
            "restored": _flat_params(net).clone(),
            "running_mean": net.bn.running_mean.clone(),
            "stats": cb.stats,
        },
        f"{out_dir}/rank{rank}.pt",
    )
    dist.destroy_process_group()


@starts_workers
def test_diloco_takes_an_outer_nesterov_step(tmp_path):
    """The averaged change is a pseudo-gradient for Nesterov SGD on the synced weights."""
    lr, mu = 0.7, 0.9
    r0, r1 = _run(_worker_diloco, tmp_path, lr, mu)
    # By hand, torch.optim.SGD(nesterov=True): buf = mu*buf + g; step = g + mu*buf.
    w = r0["start"].clone()
    buf = None
    for k in range(2):
        avg = (r0["locals"][k] + r1["locals"][k]) / 2
        g = w - avg
        buf = g.clone() if buf is None else mu * buf + g
        w = w - lr * (g + mu * buf)
        assert torch.allclose(r0["after"][k], w, atol=1e-6)
        assert torch.allclose(r1["after"][k], w, atol=1e-6)
    # Buffers take the plain average, with no outer step.
    assert torch.allclose(r0["running_mean"], torch.full((2,), (-0.4 + 0.0) / 2))
    assert r0["stats"]["history"][0]["pseudo_grad_rms"] > 0


@starts_workers
def test_diloco_keeps_the_plain_average_of_its_last_sync(tmp_path):
    """Only the last sync keeps the workers' plain average, and it swaps in and out."""
    r0, r1 = _run(_worker_diloco, tmp_path, 0.7, 0.9)
    assert r0["kept"] == [False, True]
    plain = (r0["locals"][1] + r1["locals"][1]) / 2
    for r in (r0, r1):
        assert torch.allclose(r["plain"], plain, atol=1e-6)
        assert not torch.allclose(r["plain"], r["after"][1])  # the outer step moved it
        assert torch.equal(r["restored"], r["after"][1])
        assert torch.allclose(r["plain_running_mean"], torch.full((2,), -0.2))


# --- no gradient crosses the process group -------------------------------------------------


def _worker_hook(rank, port, out_dir):
    _init(rank, port)
    torch.manual_seed(0)
    net = nn.Linear(3, 1)
    ddp = nn.parallel.DistributedDataParallel(net, broadcast_buffers=False)
    ddp.register_comm_hook(state=None, hook=local_gradients_hook)
    x = torch.full((4, 3), float(rank + 1))  # each worker has its own data
    ddp(x).sum().backward()
    torch.save({"grad": net.weight.grad.clone()}, f"{out_dir}/rank{rank}.pt")
    dist.destroy_process_group()


@starts_workers
def test_local_gradients_hook_keeps_each_workers_gradient(tmp_path):
    """Under DDP with the hook, each worker's gradient is its own, not the mean."""
    r0, r1 = _run(_worker_hook, tmp_path)
    # d(sum(Wx+b))/dW = sum over the batch of x: 4 rows of (rank + 1).
    assert torch.allclose(r0["grad"], torch.full((1, 3), 4.0))
    assert torch.allclose(r1["grad"], torch.full((1, 3), 8.0))


# --- through Lightning ---------------------------------------------------------------------


class _TinyModule:
    """Built inside the worker (Lightning imports stay out of the parent)."""

    @staticmethod
    def make():
        import lightning as L

        class Tiny(L.LightningModule):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(4, 1)

            def training_step(self, batch, batch_idx):
                (x,) = batch
                return (self.fc(x) - 1.0).pow(2).mean()

            def validation_step(self, batch, batch_idx):
                self.log("val/loss", self.training_step(batch, batch_idx))

            def configure_optimizers(self):
                return torch.optim.Adam(self.parameters(), lr=1e-2)

        return Tiny()


def _worker_lightning(rank, port, out_dir, method, sync_every, steps):
    import lightning as L
    from lightning.pytorch.callbacks import Callback
    from torch.utils.data import DataLoader, TensorDataset

    from sleap_nn.training.outer_sync import make_outer_sync_strategy

    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        WORLD_SIZE=str(WORLD),
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        NODE_RANK="0",
    )
    torch.manual_seed(rank)  # different starting weights: DDP must broadcast rank 0's

    class Record(Callback):
        def __init__(self):
            self.after_first = None

        def on_train_batch_end(self, trainer, pl_module, *args):
            if self.after_first is None:
                self.after_first = _flat_params(pl_module).clone()

    record = Record()
    sync = OuterSyncCallback(method, sync_every=sync_every, run_dir=out_dir)
    data = TensorDataset(torch.randn(64, 4) * (rank + 1))  # each worker's own data
    trainer = L.Trainer(
        accelerator="cpu",
        devices=WORLD,
        strategy=make_outer_sync_strategy(),
        max_epochs=1,
        limit_train_batches=steps,
        callbacks=[sync, record],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        use_distributed_sampler=False,
    )
    module = _TinyModule.make()
    trainer.fit(module, DataLoader(data, batch_size=4))
    torch.save(
        {
            "final": _flat_params(module),
            "after_first": record.after_first,
            "stats": sync.stats,
        },
        f"{out_dir}/rank{rank}.pt",
    )


@starts_workers
@pytest.mark.parametrize("method", ["local_sgd", "diloco"])
def test_lightning_run_trains_apart_and_ends_averaged(tmp_path, method):
    """Workers train apart between syncs, sync every H steps and at the end."""
    r0, r1 = _run(_worker_lightning, tmp_path, method, 3, 7)
    # Step 1 is before any sync, on different data: the workers differ.
    assert not torch.allclose(r0["after_first"], r1["after_first"])
    # The last step syncs, so both end with the same model.
    assert torch.allclose(r0["final"], r1["final"])
    stats = json.loads((tmp_path / "outer_sync_stats.json").read_text())
    assert stats["syncs"] == 3  # steps 3, 6 and the last (7)
    assert stats["local_steps"] == 7
    assert stats["world_size"] == WORLD
    assert stats["bytes_per_sync"] == 5 * 4  # Linear(4, 1): 5 float32
    assert stats["bytes_per_step"] == pytest.approx(3 * 5 * 4 / 7)


def _worker_checkpoints(rank, port, out_dir, sync_every):
    """Two epochs of 4 steps, with a checkpoint at the end of each (Lightning's own)."""
    import lightning as L
    from lightning.pytorch.callbacks import Callback, ModelCheckpoint
    from loguru import logger
    from torch.utils.data import DataLoader, TensorDataset

    from sleap_nn.training.outer_sync import make_outer_sync_strategy

    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        WORLD_SIZE=str(WORLD),
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        NODE_RANK="0",
    )

    class Record(Callback):
        def __init__(self):
            self.epochs = []

        def on_validation_end(self, trainer, pl_module):
            if not trainer.sanity_checking:
                self.epochs.append(_flat_params(pl_module).clone())

    record, messages = Record(), []
    logger.add(lambda m: messages.append(m.record["message"]), level="WARNING")
    data = DataLoader(TensorDataset(torch.randn(16, 4) * (rank + 1)), batch_size=4)
    trainer = L.Trainer(
        accelerator="cpu",
        devices=WORLD,
        strategy=make_outer_sync_strategy(),
        max_epochs=2,
        callbacks=[
            OuterSyncCallback("local_sgd", sync_every=sync_every),
            record,
            ModelCheckpoint(dirpath=out_dir, filename="{epoch}", save_top_k=-1),
        ],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        use_distributed_sampler=False,
    )
    trainer.fit(_TinyModule.make(), data, data)
    torch.save(
        {
            "epochs": record.epochs,
            "warned": [m for m in messages if "epochs end between syncs" in m],
        },
        f"{out_dir}/rank{rank}.pt",
    )


@starts_workers
@pytest.mark.parametrize("sync_every, on_a_sync", [(2, True), (3, False)])
def test_checkpoints_hold_the_average_only_when_epochs_end_on_a_sync(
    tmp_path, sync_every, on_a_sync
):
    """4 steps per epoch: a sync every 2 lands on the epoch's end, every 3 does not.
    Then the checkpoint holds rank 0's own weights, and the run warned about it."""
    r0, r1 = _run(_worker_checkpoints, tmp_path, sync_every)

    def saved(epoch):
        state = torch.load(tmp_path / f"epoch={epoch}.ckpt")["state_dict"]
        return torch.cat([v.reshape(-1) for v in state.values()])

    assert torch.allclose(saved(0), r0["epochs"][0])
    assert torch.allclose(saved(0), r1["epochs"][0]) == on_a_sync
    # The last epoch always ends on a sync.
    assert torch.allclose(saved(1), r0["epochs"][1])
    assert torch.allclose(saved(1), r1["epochs"][1])
    assert bool(r0["warned"]) == (not on_a_sync)
    if not on_a_sync:
        assert "a multiple of 6 " in r0["warned"][0]  # 3 steps x 2 processes


# --- config ------------------------------------------------------------------------------------


def test_outer_sync_config_defaults_off():
    """Off unless asked for; one node by default."""
    cfg = TrainerConfig()
    assert cfg.outer_sync.method is None
    assert cfg.trainer_num_nodes == 1


def test_diloco_outer_momentum_defaults_to_one_that_trains():
    """0.5 in the config and the callback: DiLoCo's published 0.9 did not train."""
    assert OuterSyncConfig(method="diloco").outer_momentum == 0.5
    assert OuterSyncCallback("diloco", sync_every=10).outer_momentum == 0.5


def test_outer_sync_config_validates():
    """Unknown methods, H < 1 and zero nodes are refused."""
    assert OuterSyncConfig(method="diloco", sync_every=50).sync_every == 50
    with pytest.raises(ValueError):
        OuterSyncConfig(method="fedavg")
    with pytest.raises(ValueError):
        OuterSyncConfig(method="local_sgd", sync_every=0)
    with pytest.raises(ValueError):
        TrainerConfig(trainer_num_nodes=0)


def test_callback_rejects_unknown_method():
    """The callback refuses a method it does not know."""
    with pytest.raises(ValueError):
        OuterSyncCallback("fedavg", sync_every=10)


def test_model_trainer_sets_up_an_outer_sync_run_over_two_nodes(
    config, tmp_path, minimal_instance, monkeypatch
):
    """The config's settings reach the callback, Lightning gets DDP and the nodes, and
    the data is split over every process of the run (2 nodes x 1 device)."""
    import sleap_io as sio
    from lightning.pytorch.strategies import DDPStrategy

    from sleap_nn.training import model_trainer

    cfg = config.copy()
    cfg.trainer_config.ckpt_dir = tmp_path.as_posix()
    cfg.trainer_config.run_name = "outer"
    cfg.trainer_config.trainer_devices = 1
    OmegaConf.update(cfg, "trainer_config.trainer_num_nodes", 2, force_add=True)
    OmegaConf.update(
        cfg,
        "trainer_config.outer_sync",
        {"method": "diloco", "sync_every": 7, "outer_lr": 0.6, "outer_momentum": 0.4},
        force_add=True,
    )
    labels = sio.load_slp(minimal_instance)
    trainer = model_trainer.ModelTrainer.get_model_trainer_from_config(
        cfg, train_labels=[labels], val_labels=[labels]
    )

    seen = {}

    class FakeTrainer:
        num_devices, num_nodes, world_size, global_rank = 1, 2, 2, 0
        strategy = SimpleNamespace(barrier=lambda: None, root_device="cpu")

        def __init__(self, **kwargs):
            seen["trainer"] = kwargs

    class Stop(Exception):
        pass

    def loaders(**kwargs):
        seen["loaders"] = kwargs
        raise Stop

    monkeypatch.setattr(model_trainer.L, "Trainer", FakeTrainer)
    monkeypatch.setattr(model_trainer, "get_train_val_dataloaders", loaders)
    with pytest.raises(Stop):
        trainer.train()

    assert seen["trainer"]["num_nodes"] == 2
    strategy = seen["trainer"]["strategy"]
    assert isinstance(strategy, DDPStrategy)
    assert strategy._ddp_kwargs["broadcast_buffers"] is False
    (sync,) = [
        c for c in seen["trainer"]["callbacks"] if isinstance(c, OuterSyncCallback)
    ]
    assert (sync.method, sync.sync_every) == ("diloco", 7)
    assert (sync.outer_lr, sync.outer_momentum) == (0.6, 0.4)
    assert sync.run_dir == (tmp_path / "outer").as_posix()
    assert seen["loaders"]["trainer_devices"] == 2
