"""Fast tests of the synthetic moving-blob latents used by the slow diffusion tests."""

import pytest
import torch

from mlcast.models.diffusion.synthetic import (
    build_small_diffusion_net,
    compute_diffusion_loss,
    measure_blob_centres,
    render_blobs,
    sample_moving_blob_batch,
    sample_two_outcome_blob_batch,
)


def test_measure_blob_centres_recovers_rendered_centres() -> None:
    """The centre measured on a rendered blob is within a small fraction of a pixel of the true centre."""
    torch.manual_seed(0)
    centres = 4 + 8 * torch.rand(5, 3, 2)
    fields = render_blobs(centres, height=16, width=16)

    measured = measure_blob_centres(fields)

    assert torch.allclose(measured, centres, atol=0.05)


def test_measure_blob_centres_is_nan_for_empty_frames() -> None:
    """Frames with nothing above the threshold give NaN centres."""
    measured = measure_blob_centres(torch.zeros(2, 1, 3, 8, 8))

    assert bool(measured.isnan().all())


@pytest.mark.parametrize("max_speed", [0.5, 1.5])
def test_moving_blob_batch_moves_at_constant_velocity_inside_field(max_speed: float) -> None:
    """Moving-blob trajectories have constant velocity within bounds and stay inside the field."""
    torch.manual_seed(0)
    margin = 2.5
    batch = sample_moving_blob_batch(64, input_steps=2, forecast_steps=3, max_speed=max_speed, margin=margin)

    velocity = batch.centres.diff(dim=1)
    assert batch.input_latents.shape == (64, 1, 2, 16, 16)
    assert batch.target_latents.shape == (64, 1, 3, 16, 16)
    assert torch.allclose(velocity, velocity[:, :1].expand_as(velocity), atol=1e-5)
    assert float(velocity.abs().max()) <= max_speed
    assert float(batch.centres.min()) >= margin - 1e-5
    assert float(batch.centres.max()) <= 15 - margin + 1e-5
    assert torch.allclose(
        measure_blob_centres(torch.cat([batch.input_latents, batch.target_latents], dim=2)), batch.centres, atol=0.1
    )


def test_two_outcome_batch_rests_then_moves_left_or_right() -> None:
    """Two-outcome blobs rest during the history, then move +-speed per step in x, each about half the time."""
    torch.manual_seed(0)
    speed = 2.0
    batch = sample_two_outcome_blob_batch(400, input_steps=2, forecast_steps=2, speed=speed)

    assert torch.equal(batch.input_latents[:, :, 0], batch.input_latents[:, :, 1])
    displacement = batch.centres[:, -1] - batch.centres[:, 1]
    assert torch.allclose(displacement[:, 0], torch.zeros(400))
    assert torch.allclose(displacement[:, 1].abs(), torch.full((400,), 2 * speed))
    assert 0.4 < float((displacement[:, 1] < 0).float().mean()) < 0.6
    assert float(batch.centres.min()) >= 2.5 - 1e-5
    assert float(batch.centres.max()) <= 15 - 2.5 + 1e-5


def test_compute_diffusion_loss_is_per_sample_and_reproducible() -> None:
    """The loss has one value per sample and is identical for the same steps and noise."""
    torch.manual_seed(0)
    net = build_small_diffusion_net(hidden_channels=8, condition_channels=4, n_diffusion_steps=10)
    batch = sample_moving_blob_batch(3)
    steps = torch.tensor([0, 5, 9])
    noise = torch.randn_like(batch.target_latents)

    with torch.no_grad():
        first = compute_diffusion_loss(net, batch.input_latents, batch.target_latents, steps, noise)
        second = compute_diffusion_loss(net, batch.input_latents, batch.target_latents, steps, noise)

    assert first.shape == (3,)
    assert torch.equal(first, second)
