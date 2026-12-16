"""Tests for the DMI config's evaluation settings: fixed val set, limited test, checkpointing."""

from pathlib import Path

import fiddle as fdl
import pytorch_lightning as pl
import torch
from fiddle.experimental.yaml_serialization import dump_yaml
from pytorch_lightning.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader, Dataset

from mlcast.config import dmi_500m_10min_convgru_experiment, load_yaml_config
from mlcast.config.dmi import VAL_N_WINDOWS, VAL_SEED
from mlcast.data.source_data.sampling import StridedSelector, UniformSelector
from mlcast.models.convgru import ConvGruModel
from mlcast.nowcasting_module import NowcastLightningModule


def test_dmi_config_validates_on_a_fixed_time_spread_val_set() -> None:
    """The val set is `VAL_N_WINDOWS` windows strided over the val year after the eval
    selector's uniform 10%, at fixed window starts and with seeded ensemble noise, the same
    as `val_diagnostics.py --check checkpoints` (2000 windows, seed 0)."""
    experiment = fdl.build(dmi_500m_10min_convgru_experiment())

    val_selector = experiment.data.val_selector
    assert isinstance(val_selector, StridedSelector)
    assert val_selector.n_windows == VAL_N_WINDOWS == 2000
    assert isinstance(val_selector.base, UniformSelector)
    assert val_selector.base.keep_fraction == experiment.data.eval_selector.keep_fraction == 0.1
    assert val_selector.base is not experiment.data.eval_selector  # a copy, not a shared node
    assert experiment.data.fixed_eval_windows is True
    assert experiment.pl_module.val_seed == VAL_SEED == 0
    # the whole fixed val set is scored on every pass
    assert experiment.trainer.limit_val_batches == 1.0


def test_dmi_config_limits_the_test_phase() -> None:
    experiment = fdl.build(dmi_500m_10min_convgru_experiment())
    assert experiment.trainer.limit_test_batches == 100


def test_dmi_config_train_loss_checkpoint_saves_at_epoch_end() -> None:
    callbacks = fdl.build(dmi_500m_10min_convgru_experiment()).trainer.callbacks
    (ckpt,) = [cb for cb in callbacks if isinstance(cb, ModelCheckpoint) and cb.monitor == "train_loss_epoch"]
    # `_save_on_train_epoch_end` is Lightning's private copy of the constructor argument.
    assert ckpt._save_on_train_epoch_end is True


def test_dmi_config_checkpoints_survive_mid_epoch_validation(tmp_path: Path) -> None:
    """With validation every 2 steps of a 4-step epoch, the DMI config's checkpoint
    callbacks don't crash (the base config's `train_loss_epoch` checkpoint did, at the
    first validation)."""
    callbacks = [fdl.build(cb) for cb in dmi_500m_10min_convgru_experiment().trainer.callbacks]
    checkpoints = [cb for cb in callbacks if isinstance(cb, ModelCheckpoint)]
    data = _TinyWindows()
    module = NowcastLightningModule(
        network=ConvGruModel(input_channels=1, num_blocks=2), ensemble_size=2, loss_class="afcrps", val_seed=0
    )
    trainer = pl.Trainer(
        accelerator="cpu",
        max_steps=4,
        val_check_interval=2,
        callbacks=checkpoints,
        logger=False,
        default_root_dir=tmp_path,
        enable_progress_bar=False,
        num_sanity_val_steps=0,
    )
    trainer.fit(module, DataLoader(data, batch_size=2), DataLoader(data, batch_size=2))

    assert trainer.global_step == 4
    train_loss_ckpt = next(cb for cb in checkpoints if cb.monitor == "train_loss_epoch")
    assert train_loss_ckpt.best_model_path  # saved at the end of the epoch


class _TinyWindows(Dataset):
    def __init__(self) -> None:
        self.data = torch.rand((8, 4, 1, 16, 16), generator=torch.Generator().manual_seed(0)) * 2 - 1

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {"input": self.data[idx, :2], "target": self.data[idx, 2:]}


def test_dmi_config_val_selector_survives_yaml_round_trip(tmp_path: Path) -> None:
    yaml_path = tmp_path / "config.yaml"
    yaml_path.write_text(dump_yaml(dmi_500m_10min_convgru_experiment()))
    experiment = fdl.build(load_yaml_config(str(yaml_path)))

    assert isinstance(experiment.data.val_selector, StridedSelector)
    assert experiment.data.val_selector.n_windows == 2000
    assert experiment.data.val_selector.base.keep_fraction == 0.1
    assert experiment.data.fixed_eval_windows is True
    assert experiment.pl_module.val_seed == 0
