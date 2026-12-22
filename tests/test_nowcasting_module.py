"""Tests for NowcastLightningModule's seeded validation (``val_seed``)."""

import pytest
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset

from mlcast.models.convgru import ConvGruModel
from mlcast.nowcasting_module import NowcastLightningModule


class _RandomWindows(Dataset):
    """A few fixed random (input, target) samples, the same on every access."""

    def __init__(self, n: int = 4, input_steps: int = 2, forecast_steps: int = 2, size: int = 16) -> None:
        g = torch.Generator().manual_seed(0)
        self.data = torch.rand((n, input_steps + forecast_steps, 1, size, size), generator=g) * 2 - 1
        self.input_steps = input_steps

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {"input": self.data[idx, : self.input_steps], "target": self.data[idx, self.input_steps :]}


def _module(val_seed: int | None) -> NowcastLightningModule:
    torch.manual_seed(0)  # same weights for every module
    return NowcastLightningModule(
        network=ConvGruModel(input_channels=1, num_blocks=2), ensemble_size=2, loss_class="afcrps", val_seed=val_seed
    )


def _validate(module: NowcastLightningModule) -> float:
    trainer = pl.Trainer(
        accelerator="cpu", devices=1, logger=False, enable_checkpointing=False, enable_progress_bar=False
    )
    (metrics,) = trainer.validate(module, dataloaders=DataLoader(_RandomWindows(), batch_size=2), verbose=False)
    return float(metrics["val_loss"])


def test_val_seed_makes_val_loss_repeatable() -> None:
    module = _module(val_seed=0)
    torch.manual_seed(1)
    first = _validate(module)
    torch.manual_seed(2)  # a different global state before the pass must not matter
    second = _validate(module)
    assert first == second


def test_without_val_seed_val_loss_varies_with_the_noise() -> None:
    module = _module(val_seed=None)
    torch.manual_seed(1)
    first = _validate(module)
    torch.manual_seed(2)
    second = _validate(module)
    assert first != second


@pytest.mark.parametrize("val_seed", [0, 7])
def test_val_seed_seeds_the_pass_and_restores_the_rng_state(val_seed: int) -> None:
    module = _module(val_seed=val_seed)
    torch.manual_seed(123)
    state_before = torch.get_rng_state()

    module.on_validation_epoch_start()
    drawn = torch.randn(5)
    module.on_validation_epoch_end()

    # the default CPU generator seeded with `val_seed` gives the same draws as a fresh one
    assert torch.equal(drawn, torch.randn(5, generator=torch.Generator().manual_seed(val_seed)))
    # training continues from where it was, not from the val seed
    assert torch.equal(torch.get_rng_state(), state_before)


def test_hooks_do_nothing_without_val_seed() -> None:
    module = _module(val_seed=None)
    torch.manual_seed(123)
    module.on_validation_epoch_start()
    drawn = torch.randn(5)
    module.on_validation_epoch_end()
    torch.manual_seed(123)
    assert torch.equal(drawn, torch.randn(5))
