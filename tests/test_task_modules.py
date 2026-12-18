from functools import partial
from pathlib import Path

import numpy as np
import pytest
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader

from mlcast.models.autoencoder import AutoencoderNet, Decoder, Encoder
from mlcast.models.diffusion import ConditionerNet, DenoiserUNet, DiffusionScheduler, LatentDiffusionNet
from mlcast.models.diffusion.ema import ExponentialMovingAverage
from mlcast.modules.forecasting import LatentSpaceForecastingTaskModule, ObservationSpaceForecastingTaskModule
from mlcast.modules.reconstruction import ReconstructionTaskModule


class IdentityReconstructionNetwork(torch.nn.Module):
    """Minimal reconstruction network used in wrapper tests."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the input unchanged."""
        return x


def test_reconstruction_module_uses_batch_as_target() -> None:
    """ReconstructionTaskModule should compute loss against the input batch itself."""
    module = ReconstructionTaskModule(network=IdentityReconstructionNetwork(), loss_class="mse")
    batch = torch.randn(2, 3, 1, 4, 4)

    loss = module.training_step(batch, 0)

    assert torch.isfinite(loss)
    assert loss.ndim == 0


def test_observation_space_forecasting_task_module_trainable_parameters_match_network() -> None:
    """ObservationSpaceForecastingTaskModule should optimize the forecasting network parameters."""

    class TinyForecastNetwork(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    network = TinyForecastNetwork()
    module = ObservationSpaceForecastingTaskModule(network=network, loss_class="mse")

    assert module.trainable_parameters == list(network.parameters())


def _build_autoencoder() -> AutoencoderNet:
    encoder = Encoder(input_channels=1, hidden_channels=4, latent_channels=4, num_blocks=1)
    decoder = Decoder(output_channels=1, hidden_channels=4, latent_channels=4, num_blocks=1)
    return AutoencoderNet(encoder=encoder, decoder=decoder)


def _build_diffusion_net() -> LatentDiffusionNet:
    conditioner = ConditionerNet(latent_channels=4, hidden_channels=8, num_blocks=1)
    denoiser = DenoiserUNet(latent_channels=4, condition_channels=8, hidden_channels=8, num_blocks=2)
    scheduler = DiffusionScheduler(n_diffusion_steps=2)
    return LatentDiffusionNet(conditioner=conditioner, denoiser=denoiser, scheduler=scheduler)


def test_latent_space_forecasting_module_training_step_runs() -> None:
    """LatentSpaceForecastingTaskModule should encode forecasting batches and return scalar loss."""
    module = LatentSpaceForecastingTaskModule(
        autoencoder=_build_autoencoder(), diffusion_net=_build_diffusion_net(), forecast_steps=3
    )
    batch = {
        "input": torch.randn(2, 2, 1, 8, 8),
        "target": torch.randn(2, 3, 1, 8, 8),
    }

    loss = module.training_step(batch, 0)

    assert torch.isfinite(loss)
    assert loss.ndim == 0


def test_latent_space_forecasting_task_module_trainable_parameters_exclude_autoencoder() -> None:
    """LatentSpaceForecastingTaskModule should optimize only diffusion-net parameters."""
    autoencoder = _build_autoencoder()
    diffusion_net = _build_diffusion_net()
    module = LatentSpaceForecastingTaskModule(autoencoder=autoencoder, diffusion_net=diffusion_net, forecast_steps=3)

    assert module.trainable_parameters == list(diffusion_net.parameters())
    assert module.trainable_parameters != list(autoencoder.parameters())


def test_latent_space_forecasting_module_predict_uses_configured_output_shape() -> None:
    """LatentSpaceForecastingTaskModule prediction should decode configured ensemble forecasts."""
    module = LatentSpaceForecastingTaskModule(
        autoencoder=_build_autoencoder(),
        diffusion_net=_build_diffusion_net(),
        forecast_steps=3,
        ensemble_size=2,
    )
    past = torch.ones(2, 8, 8)

    preds = module.predict(past, standard_name="rainfall_rate")

    assert isinstance(preds, np.ndarray)
    assert preds.shape == (2, 3, 1, 8, 8)


def test_ema_state_dict_round_trip() -> None:
    """ExponentialMovingAverage.load_state_dict should restore the stored decay and shadow weights."""
    ema = ExponentialMovingAverage(_build_diffusion_net(), decay=0.9)
    for shadow_param in ema.shadow_params:
        shadow_param.add_(1.0)
    state = ema.state_dict()

    restored = ExponentialMovingAverage(_build_diffusion_net(), decay=0.5)
    restored.load_state_dict(state)

    assert restored.decay == 0.9
    for restored_param, shadow_param in zip(restored.shadow_params, ema.shadow_params, strict=True):
        assert torch.equal(restored_param, shadow_param)


def test_ema_load_state_dict_rejects_mismatched_module() -> None:
    """ExponentialMovingAverage.load_state_dict should refuse shadow weights of a different module."""
    state = ExponentialMovingAverage(_build_diffusion_net(), decay=0.9).state_dict()
    other_module = torch.nn.Linear(4, 4)

    with pytest.raises(ValueError, match="EMA state does not match"):
        ExponentialMovingAverage(other_module, decay=0.9).load_state_dict(state)


def _build_forecasting_dataloader() -> DataLoader:
    generator = torch.Generator().manual_seed(0)
    samples = [
        {
            "input": torch.randn(2, 1, 8, 8, generator=generator),
            "target": torch.randn(3, 1, 8, 8, generator=generator),
        }
        for _ in range(4)
    ]
    return DataLoader(samples, batch_size=2)


@pytest.mark.parametrize("val_check_interval", [1.0, 0.5])
def test_latent_space_checkpoint_stores_raw_and_ema_weights(tmp_path: Path, val_check_interval: float) -> None:
    """Checkpoints should hold the raw weights in state_dict and the EMA weights under "ema".

    With one validation per epoch (``val_check_interval=1.0``), ModelCheckpoint saves in ``on_train_epoch_end``.
    With several (``0.5``), it saves in its ``on_validation_end`` hook, which Lightning calls before the module's:
    the EMA weights swapped in for validation must already be restored by then, otherwise they are saved as the
    raw ones.
    """
    pl.seed_everything(0)
    module = LatentSpaceForecastingTaskModule(
        autoencoder=_build_autoencoder(),
        diffusion_net=_build_diffusion_net(),
        forecast_steps=3,
        optimizer=partial(torch.optim.SGD, lr=0.1),
        # Low decay so that the EMA and raw weights clearly differ after a few steps.
        ema_decay=0.5,
    )
    # Without a monitored metric, the single kept checkpoint is the latest one.
    checkpoint_callback = ModelCheckpoint(dirpath=tmp_path, save_top_k=1)
    trainer = pl.Trainer(
        accelerator="cpu",
        max_epochs=1,
        val_check_interval=val_check_interval,
        callbacks=[checkpoint_callback],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=tmp_path,
    )
    trainer.fit(
        module,
        train_dataloaders=_build_forecasting_dataloader(),
        val_dataloaders=_build_forecasting_dataloader(),
    )

    # Training ends with the validation run that saved the checkpoint, so the module holds the saved state.
    checkpoint = torch.load(checkpoint_callback.best_model_path, weights_only=False)
    trainable_names = [name for name, parameter in module.diffusion_net.named_parameters() if parameter.requires_grad]
    raw_params = [parameter.detach() for parameter in module.diffusion_net.parameters() if parameter.requires_grad]
    saved_raw_params = [checkpoint["state_dict"][f"diffusion_net.{name}"] for name in trainable_names]
    saved_ema_params = checkpoint["ema"]["shadow_params"]

    assert checkpoint["ema"]["decay"] == 0.5
    for raw_param, saved_raw_param in zip(raw_params, saved_raw_params, strict=True):
        assert torch.equal(raw_param, saved_raw_param)
    for shadow_param, saved_ema_param in zip(module.ema.shadow_params, saved_ema_params, strict=True):
        assert torch.equal(shadow_param.cpu(), saved_ema_param)
    assert any(
        not torch.equal(saved_raw_param, saved_ema_param)
        for saved_raw_param, saved_ema_param in zip(saved_raw_params, saved_ema_params, strict=True)
    )

    reloaded = LatentSpaceForecastingTaskModule.load_from_checkpoint(
        checkpoint_callback.best_model_path,
        autoencoder=_build_autoencoder(),
        diffusion_net=_build_diffusion_net(),
        weights_only=False,
    )
    for reloaded_param, saved_ema_param in zip(reloaded.ema.shadow_params, saved_ema_params, strict=True):
        assert torch.equal(reloaded_param, saved_ema_param)
