"""Tests for the DMI config's evaluation settings: fixed val and test sets, checkpointing."""

from pathlib import Path

import fiddle as fdl
import pytest
import pytorch_lightning as pl
import torch
from fiddle.experimental.yaml_serialization import dump_yaml
from pytorch_lightning.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader, Dataset

from mlcast.config import dmi_500m_10min_convgru_experiment, load_yaml_config
from mlcast.config.consistency_checks import validate_config
from mlcast.config.dmi import EVAL_N_WINDOWS, VAL_SEED
from mlcast.data.source_data.sampling import StridedSelector, UniformSelector
from mlcast.models.convgru import ConvGruModel
from mlcast.nowcasting_module import NowcastLightningModule


def test_dmi_config_evaluates_on_fixed_time_spread_val_and_test_sets() -> None:
    """Val and test are each `EVAL_N_WINDOWS` windows strided over their year after the
    uniform 10% eval selection, starting at their window's first step, with seeded val
    ensemble noise: the same as `val_diagnostics.py --check checkpoints` (2000 windows,
    seed 0). Train keeps a random start within its windows."""
    experiment = fdl.build(dmi_500m_10min_convgru_experiment())

    eval_selector = experiment.data.eval_selector
    assert isinstance(eval_selector, StridedSelector)
    assert eval_selector.n_windows == EVAL_N_WINDOWS == 2000
    assert isinstance(eval_selector.base, UniformSelector)
    assert eval_selector.base.keep_fraction == 0.1
    assert experiment.data.window_start == {"train": "random", "val": "first", "test": "first"}
    assert experiment.pl_module.val_seed == VAL_SEED == 0
    # the whole fixed val and test sets are scored
    assert experiment.trainer.limit_val_batches == 1.0
    assert experiment.trainer.limit_test_batches == 1.0


def test_dmi_config_rejects_limits_that_truncate_the_eval_sets() -> None:
    """B0's old `limit_val_batches=100`/`limit_test_batches=100` at batch 16 would score
    only the first 1600 of the 2000 windows (January to October)."""
    for name in ("limit_val_batches", "limit_test_batches"):
        cfg = dmi_500m_10min_convgru_experiment()
        cfg.data.batch_size = 16
        setattr(cfg.trainer, name, 100)
        with pytest.raises(ValueError, match=f"Contract 5 violated: trainer.{name}"):
            validate_config(cfg)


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


def test_dmi_config_eval_settings_survive_yaml_round_trip(tmp_path: Path) -> None:
    yaml_path = tmp_path / "config.yaml"
    yaml_path.write_text(dump_yaml(dmi_500m_10min_convgru_experiment()))
    experiment = fdl.build(load_yaml_config(str(yaml_path)))

    assert isinstance(experiment.data.eval_selector, StridedSelector)
    assert experiment.data.eval_selector.n_windows == 2000
    assert experiment.data.eval_selector.base.keep_fraction == 0.1
    assert experiment.data.window_start == {"train": "random", "val": "first", "test": "first"}
    assert experiment.pl_module.val_seed == 0
