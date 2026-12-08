"""Tests of the ``BaseDenoiser`` interface and that its implementations plug into ``LatentDiffusionNet``."""

import pytest
import torch
from beartype import beartype
from jaxtyping import Float, Int, jaxtyped

from mlcast.models.diffusion import (
    BaseDenoiser,
    ConditionerNet,
    DDIMSampler,
    DenoiserUNet,
    DiffusionScheduler,
    LatentDiffusionNet,
)
from mlcast.models.diffusion.diagnostics import GaussianOptimalDenoiser, OracleDenoiser


class _ZeroDenoiser(BaseDenoiser):
    """Minimal ``BaseDenoiser`` that predicts zero noise, standing in for a non-U-Net architecture."""

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        noisy: Float[torch.Tensor, "batch latent_channels forecast_steps height width"],
        diffusion_step_index: Int[torch.Tensor, " batch"],
        context: Float[torch.Tensor, "batch condition_channels input_steps height width"],
    ) -> Float[torch.Tensor, "batch latent_channels forecast_steps height width"]:
        return torch.zeros_like(noisy)


def test_base_denoiser_cannot_be_instantiated() -> None:
    """``BaseDenoiser`` is abstract, and so is a subclass that does not implement ``forward``."""

    class _Incomplete(BaseDenoiser):
        pass

    with pytest.raises(TypeError, match="abstract"):
        BaseDenoiser()  # type: ignore[abstract]
    with pytest.raises(TypeError, match="abstract"):
        _Incomplete()  # type: ignore[abstract]


def test_denoiser_unet_is_a_base_denoiser() -> None:
    """``DenoiserUNet`` implements ``BaseDenoiser``."""
    denoiser = DenoiserUNet(latent_channels=1, condition_channels=4, hidden_channels=4, num_blocks=1)

    assert isinstance(denoiser, BaseDenoiser)


def test_diagnostic_denoisers_are_base_denoisers() -> None:
    """The closed-form denoisers used to check the sampler implement ``BaseDenoiser`` too."""
    scheduler = DiffusionScheduler(n_diffusion_steps=10)
    oracle = OracleDenoiser(clean_latent=torch.zeros(1, 1, 2, 4, 4), scheduler=scheduler)
    gaussian_optimal = GaussianOptimalDenoiser(mu=0.0, sigma=1.0, scheduler=scheduler)

    assert isinstance(oracle, BaseDenoiser)
    assert isinstance(gaussian_optimal, BaseDenoiser)


def test_custom_base_denoiser_plugs_into_latent_diffusion_net() -> None:
    """Any ``BaseDenoiser`` can be used as the denoiser of ``LatentDiffusionNet``, in training and in sampling."""
    latent_channels, input_steps, forecast_steps, height, width = 2, 3, 4, 8, 8
    net = LatentDiffusionNet(
        conditioner=ConditionerNet(latent_channels=latent_channels, hidden_channels=4, num_blocks=1),
        denoiser=_ZeroDenoiser(),
        scheduler=DiffusionScheduler(n_diffusion_steps=10),
    )
    input_latents = torch.randn(2, latent_channels, input_steps, height, width)
    noised_target = torch.randn(2, latent_channels, forecast_steps, height, width)

    predicted_noise = net(noised_target, torch.tensor([0, 9]), input_latents)
    sample = DDIMSampler(net, n_sampling_steps=5).sample(input_latents, output_shape=tuple(noised_target.shape))

    assert torch.equal(predicted_noise, torch.zeros_like(noised_target))
    assert sample.shape == noised_target.shape
    assert torch.isfinite(sample).all()
