"""Slow tests: train small latent diffusion models on synthetic moving-blob latents (verification 0.2).

These train :class:`LatentDiffusionNet` directly on synthetic latents (no
autoencoder) and check that

- it can fit a single batch (0.2.1),
- its samples move a blob with the velocity seen in the input history, so it
  uses its conditioning (0.2.2),
- when the future is left or right with equal probability, its samples cover
  both outcomes rather than a blurred average (0.2.3),
- shuffling the input histories within a batch clearly raises the loss (0.2.4).

They are marked ``slow`` (each takes a few minutes on a CPU) and are skipped
unless run with ``--run-slow`` or ``-m slow``; add ``--plot-dir DIR`` to write
figures and animations. Thresholds are loose: they catch a model that does not
learn or ignores its input, not small changes in skill. The latents are
16 x 16 with one channel, two input and two forecast steps; the noise schedule
has 1000 steps (as in the experiment config) and sampling uses 50-step DDIM.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import torch
from loguru import logger

from mlcast.models.diffusion import DDIMSampler, LatentDiffusionNet
from mlcast.models.diffusion.synthetic import (
    BlobBatch,
    TrainingHistory,
    build_small_diffusion_net,
    compute_diffusion_loss,
    measure_blob_centres,
    plot_displacement_histograms,
    plot_displacement_scatter,
    plot_forecast_grid,
    plot_loss_by_diffusion_step,
    plot_training_history,
    sample_moving_blob_batch,
    sample_two_outcome_blob_batch,
    save_forecast_animation,
    train_diffusion_net,
)

if TYPE_CHECKING:
    from matplotlib.figure import Figure

pytestmark = pytest.mark.slow

SEED = 0
INPUT_STEPS = 2
FORECAST_STEPS = 2
HEIGHT = WIDTH = 16
BLOB_AMPLITUDE = 2.0
HIDDEN_CHANNELS = 16
CONDITION_CHANNELS = 8
BATCH_SIZE = 32
N_TRAINING_ITERATIONS = 1500
N_SAMPLING_STEPS = 50
TWO_OUTCOME_SPEED = 2.0


def _build_net() -> LatentDiffusionNet:
    """Build the small network all tests here train.

    Returns
    -------
    LatentDiffusionNet
        Untrained network with 1000 diffusion steps.
    """
    return build_small_diffusion_net(hidden_channels=HIDDEN_CHANNELS, condition_channels=CONDITION_CHANNELS)


def _sample_ensemble(
    net: LatentDiffusionNet, input_latents: torch.Tensor, n_members: int, eta: float = 0.0
) -> torch.Tensor:
    """Draw ``n_members`` forecasts for each input history with DDIM.

    Parameters
    ----------
    net : LatentDiffusionNet
        Trained network.
    input_latents : torch.Tensor
        Input histories, shape ``(cases, 1, input_steps, height, width)``.
    n_members : int
        Ensemble size.
    eta : float, optional
        DDIM ``eta``. Default is ``0.0`` (as in the experiment config).

    Returns
    -------
    torch.Tensor
        Samples, shape ``(cases, members, 1, forecast_steps, height, width)``.
    """
    n_cases = input_latents.shape[0]
    sampler = DDIMSampler(net, n_sampling_steps=N_SAMPLING_STEPS, eta=eta)
    with torch.no_grad():
        samples = sampler.sample(
            input_latents.repeat_interleave(n_members, dim=0),
            (n_cases * n_members, 1, FORECAST_STEPS, HEIGHT, WIDTH),
        )
    return samples.reshape(n_cases, n_members, *samples.shape[1:])


def _save(fig: "Figure", plot_dir: Path, name: str) -> None:
    """Save a matplotlib figure as PNG in the plot directory.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save.
    plot_dir : Path
        Output directory.
    name : str
        File name without extension.
    """
    fig.savefig(plot_dir / f"{name}.png", dpi=150)


@dataclass
class TrainedMovingBlobModel:
    """A network trained on moving blobs, with the fixed evaluation set used during training.

    Attributes
    ----------
    net : LatentDiffusionNet
        The trained network.
    history : TrainingHistory
        Training loss and evaluation losses with true and shuffled histories.
    eval_batch : BlobBatch
        Held-out evaluation batch.
    eval_diffusion_steps, eval_noise : torch.Tensor
        Fixed diffusion steps and noise for evaluating the loss on ``eval_batch``.
    shuffle : torch.Tensor
        Permutation of the batch that gives every sample another sample's history.
    """

    net: LatentDiffusionNet
    history: TrainingHistory
    eval_batch: BlobBatch
    eval_diffusion_steps: torch.Tensor
    eval_noise: torch.Tensor
    shuffle: torch.Tensor

    def eval_losses(self, net: LatentDiffusionNet) -> dict[str, torch.Tensor]:
        """Per-sample loss on the evaluation batch with the true and with shuffled histories.

        The noised targets are identical in both cases; only the history passed
        to the network differs.

        Parameters
        ----------
        net : LatentDiffusionNet
            Network to evaluate.

        Returns
        -------
        dict of str to torch.Tensor
            Per-sample losses keyed ``"true history"`` and ``"shuffled history"``.
        """
        batch = self.eval_batch
        return {
            label: compute_diffusion_loss(
                net, inputs, batch.target_latents, self.eval_diffusion_steps, self.eval_noise
            ).detach()
            for label, inputs in (
                ("true history", batch.input_latents),
                ("shuffled history", batch.input_latents[self.shuffle]),
            )
        }


@pytest.fixture(scope="module")
def moving_blob_model() -> TrainedMovingBlobModel:
    """Train the network on blobs moving at random velocities (shared by 0.2.2 and 0.2.4).

    Returns
    -------
    TrainedMovingBlobModel
        The trained network and its evaluation set.
    """
    torch.manual_seed(SEED)
    n_eval = 256
    model = TrainedMovingBlobModel(
        net=_build_net(),
        history=TrainingHistory(),
        eval_batch=sample_moving_blob_batch(n_eval),
        eval_diffusion_steps=torch.randint(0, 1000, (n_eval,)),
        eval_noise=torch.randn(n_eval, 1, FORECAST_STEPS, HEIGHT, WIDTH),
        # Rolling by one gives every sample a history that is not its own.
        shuffle=torch.roll(torch.arange(n_eval), 1),
    )
    model.history = train_diffusion_net(
        model.net,
        lambda: sample_moving_blob_batch(BATCH_SIZE),
        N_TRAINING_ITERATIONS,
        eval_fn=lambda net: {
            f"held-out, {label}": float(loss.mean()) for label, loss in model.eval_losses(net).items()
        },
        eval_every=100,
    )
    return model


def test_overfit_one_batch(plot_dir: Path | None) -> None:
    """A small network fits a single fixed batch: low loss and near-exact samples (0.2.1).

    The batch of 8 cases is repeated ``BATCH_SIZE / 8`` times in every iteration (with fresh noise
    and diffusion steps), so that low-noise diffusion steps, which decide the fine detail of the
    final sample, are seen often enough.
    """
    torch.manual_seed(SEED)
    batch = sample_moving_blob_batch(8)
    repeats = BATCH_SIZE // 8
    repeated = BlobBatch(
        input_latents=batch.input_latents.repeat(repeats, 1, 1, 1, 1),
        target_latents=batch.target_latents.repeat(repeats, 1, 1, 1, 1),
        centres=batch.centres.repeat(repeats, 1, 1),
    )
    net = _build_net()
    history = train_diffusion_net(net, lambda: repeated, n_iterations=N_TRAINING_ITERATIONS)

    samples = _sample_ensemble(net, batch.input_latents, n_members=2)
    rmse = float(((samples - batch.target_latents[:, None]) ** 2).mean().sqrt())
    initial_loss = sum(history.train_loss[:10]) / 10
    final_loss = sum(history.train_loss[-100:]) / 100
    logger.info(
        "0.2.1: loss {:.4f} -> {:.4f} (mean of first 10 / last 100 iterations), sample RMSE {:.3f}, training {:.0f} s",
        initial_loss,
        final_loss,
        rmse,
        history.seconds,
    )

    if plot_dir is not None:
        _save(plot_training_history(history, "0.2.1 overfit one batch of 8"), plot_dir, "0.2.1_loss")
        _save(
            plot_forecast_grid(
                batch.input_latents,
                batch.target_latents,
                samples,
                f"0.2.1 overfit one batch: training targets vs samples (RMSE {rmse:.3f}, blob amplitude 2)",
            ),
            plot_dir,
            "0.2.1_target_vs_samples",
        )

    assert final_loss < 0.05 * initial_loss
    assert rmse < 0.1 * BLOB_AMPLITUDE


def test_moving_blob_samples_follow_history(moving_blob_model: TrainedMovingBlobModel, plot_dir: Path | None) -> None:
    """Samples move the blob with the velocity seen in the input history (0.2.2, H1).

    Each case has its own random velocity, so the forecast is only right if
    the network reads the velocity from the history. The sampled blob must be
    much closer to the true position than persistence (the blob staying where
    it was last seen), and the sampled displacement must track the true one.
    """
    torch.manual_seed(SEED + 1)
    n_cases, n_members = 32, 8
    test_batch = sample_moving_blob_batch(n_cases)
    samples = _sample_ensemble(moving_blob_model.net, test_batch.input_latents, n_members)

    sampled_centres = measure_blob_centres(samples.flatten(0, 1))
    true_centres = test_batch.centres[:, INPUT_STEPS:].repeat_interleave(n_members, dim=0)
    last_seen = test_batch.centres[:, INPUT_STEPS - 1 : INPUT_STEPS].repeat_interleave(n_members, dim=0)
    error = (sampled_centres - true_centres).norm(dim=-1)
    persistence_error = (last_seen - true_centres).norm(dim=-1)
    sampled_displacement = (sampled_centres - last_seen)[:, -1]
    true_displacement = (true_centres - last_seen)[:, -1]
    correlation = torch.corrcoef(torch.stack([sampled_displacement.flatten(), true_displacement.flatten()]))[0, 1]
    logger.info(
        "0.2.2: centre error median {:.2f} px, mean {:.2f} px (persistence median {:.2f} px), "
        "no blob found in {:.1%} of frames, displacement correlation {:.3f}, training {:.0f} s",
        float(error.nanmedian()),
        float(error.nanmean()),
        float(persistence_error.median()),
        float(error.isnan().float().mean()),
        float(correlation),
        moving_blob_model.history.seconds,
    )

    if plot_dir is not None:
        history = moving_blob_model.history
        _save(plot_training_history(history, "0.2.2 moving blob, random velocity"), plot_dir, "0.2.2_loss")
        _save(
            plot_forecast_grid(
                test_batch.input_latents[:4], test_batch.target_latents[:4], samples[:4, :4], "0.2.2 moving blob"
            ),
            plot_dir,
            "0.2.2_target_vs_samples",
        )
        save_forecast_animation(
            test_batch.input_latents[:4],
            test_batch.target_latents[:4],
            samples[:4, :4],
            plot_dir / "0.2.2_moving_blob.gif",
            "0.2.2 moving blob: truth and 4 ensemble members",
        )
        _save(
            plot_displacement_scatter(
                true_displacement,
                sampled_displacement,
                f"0.2.2 displacement at t=+{FORECAST_STEPS}: {n_cases} cases x {n_members} members, "
                f"r = {float(correlation):.3f}",
            ),
            plot_dir,
            "0.2.2_displacement_scatter",
        )

    assert float(error.isnan().float().mean()) < 0.05
    assert float(error.nanmedian()) < 1.0
    assert float(error.nanmedian()) < 0.5 * float(persistence_error.median())
    assert float(correlation) > 0.9


def test_two_outcome_samples_are_bimodal(plot_dir: Path | None) -> None:
    """When the blob moves left or right with 50% each, samples cover both outcomes (0.2.3, H2).

    The blob rests during the input history and then moves
    ``TWO_OUTCOME_SPEED`` pixels per step to the left or the right. A model that
    blurs the two futures would put the blob in the middle (or two half-height
    blobs at both ends); a model that collapses to one mode would only go one
    way. Checked for deterministic (eta 0, as in the experiment config) and
    ancestral (eta 1) DDIM.
    """
    torch.manual_seed(SEED)
    net = _build_net()
    history = train_diffusion_net(net, lambda: sample_two_outcome_blob_batch(BATCH_SIZE), N_TRAINING_ITERATIONS)

    torch.manual_seed(SEED + 1)
    n_cases, n_members = 8, 32
    test_batch = sample_two_outcome_blob_batch(n_cases)
    mode_displacement = TWO_OUTCOME_SPEED * FORECAST_STEPS
    displacements: dict[str, torch.Tensor] = {}
    peaks: dict[str, torch.Tensor] = {}
    samples_by_eta: dict[float, torch.Tensor] = {}
    for eta in (0.0, 1.0):
        samples = _sample_ensemble(net, test_batch.input_latents, n_members, eta=eta)
        samples_by_eta[eta] = samples
        centres = measure_blob_centres(samples.flatten(0, 1))
        start = test_batch.centres[:, INPUT_STEPS - 1].repeat_interleave(n_members, dim=0)
        displacements[f"eta = {eta:g}"] = centres[:, -1, 1] - start[:, 1]
        peaks[f"eta = {eta:g}"] = samples.flatten(0, 1)[:, 0, -1].amax(dim=(-2, -1))

    if plot_dir is not None:
        _save(plot_training_history(history, "0.2.3 two outcomes (left or right)"), plot_dir, "0.2.3_loss")
        _save(
            plot_displacement_histograms(
                displacements,
                (-mode_displacement, mode_displacement),
                f"0.2.3 blob displacement: {n_cases} histories x {n_members} members (dashed: the two outcomes)",
            ),
            plot_dir,
            "0.2.3_displacement_histogram",
        )
        _save(
            plot_forecast_grid(
                test_batch.input_latents[:4],
                test_batch.target_latents[:4],
                samples_by_eta[0.0][:4, :6],
                "0.2.3 two outcomes (eta 0): one target shown; the other direction is equally likely",
            ),
            plot_dir,
            "0.2.3_target_vs_samples",
        )
        save_forecast_animation(
            test_batch.input_latents[:3],
            test_batch.target_latents[:3],
            samples_by_eta[0.0][:3, :6],
            plot_dir / "0.2.3_two_outcomes.gif",
            "0.2.3 two outcomes (eta 0): truth and 6 members",
        )

    for label, displacement in displacements.items():
        left = float((displacement < -mode_displacement / 2).float().mean())
        right = float((displacement > mode_displacement / 2).float().mean())
        logger.info(
            "0.2.3 {}: left {:.1%}, right {:.1%}, between {:.1%}, mode means {:.2f} / {:.2f} px (truth -/+{:g}), "
            "median peak {:.2f} (amplitude {:g}), training {:.0f} s",
            label,
            left,
            right,
            1 - left - right,
            float(displacement[displacement < -mode_displacement / 2].mean()),
            float(displacement[displacement > mode_displacement / 2].mean()),
            mode_displacement,
            float(peaks[label].median()),
            BLOB_AMPLITUDE,
            history.seconds,
        )
    for label, displacement in displacements.items():
        left = float((displacement < -mode_displacement / 2).float().mean())
        right = float((displacement > mode_displacement / 2).float().mean())
        assert 0.3 < left < 0.7, f"{label}: fraction moving left {left:.2f}"
        assert 0.3 < right < 0.7, f"{label}: fraction moving right {right:.2f}"
        assert 1 - left - right < 0.15, f"{label}: fraction between the modes {1 - left - right:.2f}"
        for sign, in_mode in ((-1, displacement < -mode_displacement / 2), (1, displacement > mode_displacement / 2)):
            assert abs(float(displacement[in_mode].mean()) - sign * mode_displacement) < 1.0
        # A blurred average of the two outcomes would have two blobs of half the amplitude.
        assert float(peaks[label].median()) > 0.75 * BLOB_AMPLITUDE


def test_shuffled_histories_raise_loss(moving_blob_model: TrainedMovingBlobModel, plot_dir: Path | None) -> None:
    """Giving each sample another sample's history clearly raises the loss (0.2.4, H1).

    Same noised targets, same diffusion steps; only the history differs. Also
    checks that samples drawn with a wrong history miss the target.
    """
    losses = moving_blob_model.eval_losses(moving_blob_model.net)
    true_loss = float(losses["true history"].mean())
    shuffled_loss = float(losses["shuffled history"].mean())

    torch.manual_seed(SEED + 2)
    n_cases, n_members = 32, 4
    batch = moving_blob_model.eval_batch
    inputs, targets, centres = batch.input_latents[:n_cases], batch.target_latents[:n_cases], batch.centres[:n_cases]
    wrong_inputs = inputs[torch.roll(torch.arange(n_cases), 1)]
    true_samples = _sample_ensemble(moving_blob_model.net, inputs, n_members)
    wrong_samples = _sample_ensemble(moving_blob_model.net, wrong_inputs, n_members)
    true_centres = centres[:, INPUT_STEPS:].repeat_interleave(n_members, dim=0)
    true_history_error = (measure_blob_centres(true_samples.flatten(0, 1)) - true_centres).norm(dim=-1)
    wrong_history_error = (measure_blob_centres(wrong_samples.flatten(0, 1)) - true_centres).norm(dim=-1)
    logger.info(
        "0.2.4: held-out loss {:.4f} with true, {:.4f} with shuffled histories (ratio {:.1f}); "
        "sample centre error median {:.2f} px with true, {:.2f} px with wrong history",
        true_loss,
        shuffled_loss,
        shuffled_loss / true_loss,
        float(true_history_error.nanmedian()),
        float(wrong_history_error.nanmedian()),
    )

    if plot_dir is not None:
        _save(
            plot_loss_by_diffusion_step(
                moving_blob_model.eval_diffusion_steps,
                losses,
                1000,
                f"0.2.4 held-out loss: shuffled / true = {shuffled_loss / true_loss:.1f}",
            ),
            plot_dir,
            "0.2.4_loss_by_diffusion_step",
        )
        _save(
            plot_training_history(moving_blob_model.history, "0.2.4 loss with true and shuffled histories"),
            plot_dir,
            "0.2.4_loss_true_vs_shuffled",
        )
        # Rows alternate: a case with its own history, then the same target with another case's history.
        n_shown = 3
        _save(
            plot_forecast_grid(
                torch.stack([inputs[:n_shown], wrong_inputs[:n_shown]], dim=1).flatten(0, 1),
                targets[:n_shown].repeat_interleave(2, dim=0),
                torch.stack([true_samples[:n_shown], wrong_samples[:n_shown]], dim=1).flatten(0, 1),
                "0.2.4 same target, rows alternate: true history, then another case's history",
            ),
            plot_dir,
            "0.2.4_samples_true_vs_wrong_history",
        )

    assert shuffled_loss > 2 * true_loss
    assert float(wrong_history_error.nanmedian()) > 2 * float(true_history_error.nanmedian())
