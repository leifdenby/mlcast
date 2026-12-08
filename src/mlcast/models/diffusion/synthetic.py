"""Synthetic moving-blob latents and a minimal training loop for checking a latent diffusion model.

These helpers are used by the slow tests in ``tests/models/test_diffusion_synthetic.py``
(verification steps 0.2.1 to 0.2.4 in ``pr16-todo.md``). They train a small
:class:`LatentDiffusionNet` directly on synthetic latents, without an
autoencoder, to check that the model learns at all, that it uses its
conditioning (the input history), and that it can represent more than one
possible future.

Every sample is a single Gaussian blob on an otherwise zero field, moving at
constant velocity over the input and forecast steps. Because the blob's
position in every frame is known, a forecast can be checked by locating the
blob in it (:func:`measure_blob_centres`).

matplotlib is only imported inside the plotting functions, so importing this
module does not require it.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from beartype import beartype
from jaxtyping import Float, Int, jaxtyped
from loguru import logger

from mlcast.models.diffusion.conditioner import ConditionerNet
from mlcast.models.diffusion.denoiser import DenoiserUNet
from mlcast.models.diffusion.net import LatentDiffusionNet
from mlcast.models.diffusion.scheduler import DiffusionScheduler

if TYPE_CHECKING:
    from matplotlib.figure import Figure


@dataclass
class BlobBatch:
    """A batch of moving-blob input histories and forecast targets.

    Attributes
    ----------
    input_latents : torch.Tensor
        Input history, shape ``(batch, 1, input_steps, height, width)``.
    target_latents : torch.Tensor
        Forecast target, shape ``(batch, 1, forecast_steps, height, width)``.
    centres : torch.Tensor
        Blob centre ``(y, x)`` in pixels in every input and forecast frame,
        shape ``(batch, input_steps + forecast_steps, 2)``.
    """

    input_latents: torch.Tensor
    target_latents: torch.Tensor
    centres: torch.Tensor


@jaxtyped(typechecker=beartype)
def render_blobs(
    centres: Float[torch.Tensor, "batch time 2"],
    height: int,
    width: int,
    amplitude: float = 2.0,
    blob_width: float = 1.5,
) -> Float[torch.Tensor, "batch 1 time {height} {width}"]:
    """Render one Gaussian blob per frame at the given centres.

    Parameters
    ----------
    centres : Float[torch.Tensor, "batch time 2"]
        Blob centre ``(y, x)`` in pixels for every frame.
    height, width : int
        Spatial size of the field.
    amplitude : float, optional
        Peak value of the blob. Default is ``2.0``.
    blob_width : float, optional
        Standard deviation of the blob in pixels. Default is ``1.5``.

    Returns
    -------
    Float[torch.Tensor, "batch 1 time height width"]
        The rendered fields, with a channel dimension of size one.
    """
    yy = torch.arange(height, dtype=centres.dtype)[:, None]
    xx = torch.arange(width, dtype=centres.dtype)[None, :]
    squared_distance = (yy - centres[..., 0, None, None]) ** 2 + (xx - centres[..., 1, None, None]) ** 2
    return (amplitude * torch.exp(-squared_distance / (2 * blob_width**2)))[:, None]


def _build_blob_batch(
    start: torch.Tensor, velocity: torch.Tensor, input_steps: int, forecast_steps: int, height: int, width: int
) -> BlobBatch:
    """Render a batch of blobs moving from ``start`` at constant ``velocity``.

    Parameters
    ----------
    start : torch.Tensor
        Centre ``(y, x)`` in the first input frame, shape ``(batch, 2)``.
    velocity : torch.Tensor
        Displacement per frame ``(dy, dx)``, shape ``(batch, 2)``.
    input_steps, forecast_steps : int
        Number of input and forecast frames.
    height, width : int
        Spatial size of the field.

    Returns
    -------
    BlobBatch
        The batch.
    """
    frame_index = torch.arange(input_steps + forecast_steps, dtype=start.dtype)
    centres = start[:, None, :] + frame_index[None, :, None] * velocity[:, None, :]
    fields = render_blobs(centres, height=height, width=width)
    return BlobBatch(
        input_latents=fields[:, :, :input_steps].contiguous(),
        target_latents=fields[:, :, input_steps:].contiguous(),
        centres=centres,
    )


def _sample_start_positions(
    batch_size: int, velocity: torch.Tensor, n_frames: int, height: int, width: int, margin: float
) -> torch.Tensor:
    """Draw start positions so that the whole trajectory stays ``margin`` pixels inside the field.

    Parameters
    ----------
    batch_size : int
        Number of samples.
    velocity : torch.Tensor
        Displacement per frame, shape ``(batch, 2)``.
    n_frames : int
        Number of frames in the trajectory.
    height, width : int
        Spatial size of the field.
    margin : float
        Minimum distance of the blob centre from the field edge.

    Returns
    -------
    torch.Tensor
        Start positions ``(y, x)``, shape ``(batch, 2)``.
    """
    travel = velocity * (n_frames - 1)
    size = torch.tensor([height - 1, width - 1], dtype=velocity.dtype)
    low = margin - travel.clamp(max=0)
    high = size - margin - travel.clamp(min=0)
    if bool((high < low).any()):
        raise ValueError("The field is too small for the trajectory and margin.")
    return low + torch.rand(batch_size, 2) * (high - low)


def sample_moving_blob_batch(
    batch_size: int,
    input_steps: int = 2,
    forecast_steps: int = 2,
    height: int = 16,
    width: int = 16,
    max_speed: float = 1.5,
    margin: float = 2.5,
) -> BlobBatch:
    """Sample blobs moving at a random constant velocity (verification 0.2.2).

    Each sample has its own velocity, drawn uniformly from
    ``[-max_speed, max_speed]`` in both directions, and its own start
    position. The future is fully determined by the input history, but only
    if the model infers the velocity from the history.

    Parameters
    ----------
    batch_size : int
        Number of samples.
    input_steps, forecast_steps : int, optional
        Number of input and forecast frames. Defaults are ``2``.
    height, width : int, optional
        Spatial size of the field. Defaults are ``16``.
    max_speed : float, optional
        Maximum displacement per frame in each direction, in pixels.
        Default is ``1.5``.
    margin : float, optional
        Minimum distance of the blob centre from the field edge. Default is
        ``2.5``.

    Returns
    -------
    BlobBatch
        The batch; uses the global torch random state.
    """
    velocity = (2 * torch.rand(batch_size, 2) - 1) * max_speed
    start = _sample_start_positions(batch_size, velocity, input_steps + forecast_steps, height, width, margin)
    return _build_blob_batch(start, velocity, input_steps, forecast_steps, height, width)


def sample_two_outcome_blob_batch(
    batch_size: int,
    input_steps: int = 2,
    forecast_steps: int = 2,
    height: int = 16,
    width: int = 16,
    speed: float = 2.0,
    margin: float = 2.5,
    start: torch.Tensor | None = None,
) -> BlobBatch:
    """Sample blobs that rest during the input history and then move left or right (verification 0.2.3).

    The blob stays at its start position for all input frames, then moves
    ``speed`` pixels per frame along ``x``, left or right with probability
    0.5 each. The history carries no information about the direction, so the
    distribution of futures given a history has two equally likely modes.

    Parameters
    ----------
    batch_size : int
        Number of samples.
    input_steps, forecast_steps : int, optional
        Number of input and forecast frames. Defaults are ``2``.
    height, width : int, optional
        Spatial size of the field. Defaults are ``16``.
    speed : float, optional
        Displacement per forecast frame in pixels. Default is ``2.0``.
    margin : float, optional
        Minimum distance of the blob centre from the field edge. Default is
        ``2.5``.
    start : torch.Tensor or None, optional
        Blob centre ``(y, x)`` during the input history, shape ``(batch, 2)``.
        If ``None``, drawn uniformly so that both possible trajectories stay
        inside the field. Default is ``None``.

    Returns
    -------
    BlobBatch
        The batch; uses the global torch random state.
    """
    direction = torch.where(torch.rand(batch_size) < 0.5, -1.0, 1.0)
    if start is None:
        # Keep both the left and the right trajectory inside the field.
        reach = torch.tensor([0.0, speed * forecast_steps])
        low = margin + reach
        high = torch.tensor([height - 1.0, width - 1.0]) - margin - reach
        if bool((high < low).any()):
            raise ValueError("The field is too small for the trajectory and margin.")
        start = low + torch.rand(batch_size, 2) * (high - low)
    frame_index = torch.arange(input_steps + forecast_steps, dtype=torch.float32)
    steps_moved = (frame_index - (input_steps - 1)).clamp(min=0)
    centres = start[:, None, :].repeat(1, input_steps + forecast_steps, 1)
    centres[..., 1] += direction[:, None] * speed * steps_moved[None, :]
    fields = render_blobs(centres, height=height, width=width)
    return BlobBatch(
        input_latents=fields[:, :, :input_steps].contiguous(),
        target_latents=fields[:, :, input_steps:].contiguous(),
        centres=centres,
    )


@jaxtyped(typechecker=beartype)
def measure_blob_centres(
    latents: Float[torch.Tensor, "batch 1 time height width"], threshold: float = 0.5
) -> Float[torch.Tensor, "batch time 2"]:
    """Locate the blob in each frame as the centre of mass of the values above ``threshold``.

    Thresholding keeps small residual noise in a sampled forecast from
    pulling the estimate towards the middle of the field.

    Parameters
    ----------
    latents : Float[torch.Tensor, "batch 1 time height width"]
        Fields containing one blob per frame.
    threshold : float, optional
        Values up to this are ignored. Default is ``0.5`` (a quarter of the
        default blob amplitude).

    Returns
    -------
    Float[torch.Tensor, "batch time 2"]
        Estimated centre ``(y, x)`` in pixels, NaN for frames with no value
        above the threshold.
    """
    weights = (latents[:, 0] - threshold).clamp(min=0)
    total = weights.sum(dim=(-2, -1))
    yy = torch.arange(latents.shape[-2], dtype=latents.dtype)[:, None]
    xx = torch.arange(latents.shape[-1], dtype=latents.dtype)[None, :]
    centre_y = (weights * yy).sum(dim=(-2, -1)) / total
    centre_x = (weights * xx).sum(dim=(-2, -1)) / total
    centres = torch.stack([centre_y, centre_x], dim=-1)
    return torch.where(total[..., None] > 0, centres, torch.nan)


def build_small_diffusion_net(
    hidden_channels: int = 32, condition_channels: int = 16, n_diffusion_steps: int = 1000
) -> LatentDiffusionNet:
    """Build a small ``LatentDiffusionNet`` for one-channel synthetic latents.

    Parameters
    ----------
    hidden_channels : int, optional
        Hidden channels of the denoiser U-Net (two resolution levels).
        Default is ``32``.
    condition_channels : int, optional
        Channels of the conditioning context (one conditioner block).
        Default is ``16``.
    n_diffusion_steps : int, optional
        Number of diffusion steps; the default ``1000`` matches the
        experiment config, so the last step is close to pure noise.

    Returns
    -------
    LatentDiffusionNet
        The untrained network.
    """
    return LatentDiffusionNet(
        conditioner=ConditionerNet(latent_channels=1, hidden_channels=condition_channels, num_blocks=1),
        denoiser=DenoiserUNet(
            latent_channels=1, condition_channels=condition_channels, hidden_channels=hidden_channels, num_blocks=2
        ),
        scheduler=DiffusionScheduler(n_diffusion_steps=n_diffusion_steps),
    )


@jaxtyped(typechecker=beartype)
def compute_diffusion_loss(
    net: LatentDiffusionNet,
    input_latents: Float[torch.Tensor, "batch latent_channels input_steps height width"],
    target_latents: Float[torch.Tensor, "batch latent_channels forecast_steps height width"],
    diffusion_step_index: Int[torch.Tensor, " batch"] | None = None,
    noise: Float[torch.Tensor, "batch latent_channels forecast_steps height width"] | None = None,
) -> Float[torch.Tensor, " batch"]:
    """Noise-prediction loss per sample, as in ``LatentSpaceForecastingTaskModule``'s training step.

    Parameters
    ----------
    net : LatentDiffusionNet
        The diffusion network.
    input_latents : Float[torch.Tensor, "batch latent_channels input_steps height width"]
        Input-history latents.
    target_latents : Float[torch.Tensor, "batch latent_channels forecast_steps height width"]
        Clean target latents.
    diffusion_step_index : Int[torch.Tensor, "batch"] or None, optional
        Diffusion step per sample; drawn uniformly if ``None``. Passing the
        same steps and noise makes two evaluations directly comparable.
    noise : Float[torch.Tensor, "batch latent_channels forecast_steps height width"] or None, optional
        Noise to add; standard Gaussian if ``None``.

    Returns
    -------
    Float[torch.Tensor, "batch"]
        Mean squared error between the predicted and the added noise, per sample.
    """
    if diffusion_step_index is None:
        diffusion_step_index = torch.randint(0, net.n_diffusion_steps, (target_latents.shape[0],))
    if noise is None:
        noise = torch.randn_like(target_latents)
    noised_target = net.q_sample(target_latents, diffusion_step_index=diffusion_step_index, noise=noise)
    predicted_noise = net(noised_target, diffusion_step_index, input_latents)
    return ((predicted_noise - noise) ** 2).flatten(start_dim=1).mean(dim=1)


@dataclass
class TrainingHistory:
    """Losses recorded while training with :func:`train_diffusion_net`.

    Attributes
    ----------
    train_loss : list of float
        Training loss at every iteration.
    eval_iterations : list of int
        Iterations at which ``eval_fn`` was called.
    eval_metrics : dict of str to list of float
        Values returned by ``eval_fn``, one list per metric name.
    seconds : float
        Wall-clock training time.
    """

    train_loss: list[float] = field(default_factory=list)
    eval_iterations: list[int] = field(default_factory=list)
    eval_metrics: dict[str, list[float]] = field(default_factory=dict)
    seconds: float = 0.0


def train_diffusion_net(
    net: LatentDiffusionNet,
    sample_batch: Callable[[], BlobBatch],
    n_iterations: int,
    learning_rate: float = 2e-3,
    eval_fn: Callable[[LatentDiffusionNet], dict[str, float]] | None = None,
    eval_every: int = 100,
) -> TrainingHistory:
    """Train a diffusion network with Adam on batches from ``sample_batch``.

    The learning rate decays with a cosine schedule to zero, which helps a
    small model settle within a short run.

    Parameters
    ----------
    net : LatentDiffusionNet
        Network to train in place.
    sample_batch : callable
        Returns the batch for one iteration; return the same batch every
        time to overfit it.
    n_iterations : int
        Number of optimiser steps.
    learning_rate : float, optional
        Peak learning rate. Default is ``2e-3``.
    eval_fn : callable or None, optional
        Called (under ``torch.no_grad``) every ``eval_every`` iterations and
        at the end; returns named metrics to record. Default is ``None``.
    eval_every : int, optional
        Evaluation interval in iterations. Default is ``100``.

    Returns
    -------
    TrainingHistory
        The recorded losses and the training time.
    """
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_iterations)
    history = TrainingHistory()

    def evaluate(iteration: int) -> None:
        """Record ``eval_fn``'s metrics at an iteration.

        Parameters
        ----------
        iteration : int
            Current iteration.
        """
        if eval_fn is None:
            return
        net.eval()
        with torch.no_grad():
            metrics = eval_fn(net)
        net.train()
        history.eval_iterations.append(iteration)
        for name, value in metrics.items():
            history.eval_metrics.setdefault(name, []).append(value)

    start_time = time.perf_counter()
    net.train()
    for iteration in range(n_iterations):
        if iteration % eval_every == 0:
            evaluate(iteration)
        batch = sample_batch()
        loss = compute_diffusion_loss(net, batch.input_latents, batch.target_latents).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        lr_scheduler.step()
        history.train_loss.append(loss.item())
        if (iteration + 1) % 500 == 0:
            logger.info("iteration {}: loss {:.4f}", iteration + 1, loss.item())
    evaluate(n_iterations)
    net.eval()
    history.seconds = time.perf_counter() - start_time
    return history


def _smooth(values: list[float], window: int) -> torch.Tensor:
    """Running mean over ``window`` values (shorter at the start).

    Parameters
    ----------
    values : list of float
        Values to smooth.
    window : int
        Window length.

    Returns
    -------
    torch.Tensor
        Smoothed values, same length.
    """
    cumulative = torch.cumsum(torch.tensor([0.0, *values], dtype=torch.float64), dim=0)
    index = torch.arange(1, len(values) + 1)
    start = (index - window).clamp(min=0)
    return (cumulative[index] - cumulative[start]) / (index - start)


def plot_training_history(history: TrainingHistory, title: str, smoothing_window: int = 50) -> "Figure":
    """Plot the training loss (raw and smoothed) and any evaluation metrics against iteration.

    Parameters
    ----------
    history : TrainingHistory
        Recorded losses.
    title : str
        Figure title.
    smoothing_window : int, optional
        Window of the running mean of the training loss. Default is ``50``.

    Returns
    -------
    matplotlib.figure.Figure
        The figure, with a logarithmic loss axis.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(6.5, 3.8), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    iterations = range(1, len(history.train_loss) + 1)
    ax.plot(iterations, history.train_loss, color="0.75", lw=0.6, label="training loss (per batch)")
    ax.plot(iterations, _smooth(history.train_loss, smoothing_window).numpy(), color="0.2", label="running mean")
    for name, values in history.eval_metrics.items():
        ax.plot(history.eval_iterations, values, "o-", ms=3, label=name)
    ax.set_yscale("log")
    ax.set_xlabel("iteration")
    ax.set_ylabel("noise-prediction MSE")
    ax.set_title(f"{title} ({history.seconds:.0f} s on CPU)", fontsize=10)
    ax.legend(fontsize=8)
    return fig


def plot_forecast_grid(
    input_latents: torch.Tensor,
    target_latents: torch.Tensor,
    sample_latents: torch.Tensor,
    title: str,
    sample_labels: list[str] | None = None,
) -> "Figure":
    """Plot inputs, target and sampled forecasts for one or more cases, one row per case.

    Parameters
    ----------
    input_latents : torch.Tensor
        Input histories, shape ``(cases, 1, input_steps, height, width)``.
    target_latents : torch.Tensor
        Targets, shape ``(cases, 1, forecast_steps, height, width)``.
    sample_latents : torch.Tensor
        Samples, shape ``(cases, members, 1, forecast_steps, height, width)``.
    title : str
        Figure title.
    sample_labels : list of str or None, optional
        Column labels for the members; ``"member i"`` if ``None``.

    Returns
    -------
    matplotlib.figure.Figure
        The figure. Columns are the input frames, then the target and each
        member's frames, all on the same colour scale.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    n_cases, n_members = sample_latents.shape[:2]
    input_steps, forecast_steps = input_latents.shape[2], target_latents.shape[2]
    sample_labels = sample_labels or [f"member {member}" for member in range(n_members)]
    columns = [(f"input t={t - input_steps + 1}", None, t) for t in range(input_steps)]
    columns += [(f"target t=+{t + 1}", None, t) for t in range(forecast_steps)]
    columns += [(f"{sample_labels[m]}\nt=+{t + 1}", m, t) for m in range(n_members) for t in range(forecast_steps)]
    vmax = float(target_latents.abs().max())

    fig = Figure(figsize=(1.15 * len(columns) + 0.6, 1.25 * n_cases + 0.9), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(n_cases, len(columns), squeeze=False)
    for case in range(n_cases):
        for column, (label, member, t) in enumerate(columns):
            if column < input_steps:
                image = input_latents[case, 0, t]
            elif member is None:
                image = target_latents[case, 0, t]
            else:
                image = sample_latents[case, member, 0, t]
            ax = axes[case, column]
            mappable = ax.imshow(image.numpy(), vmin=-vmax, vmax=vmax, cmap="RdBu_r")
            ax.set_xticks([])
            ax.set_yticks([])
            if case == 0:
                ax.set_title(label, fontsize=7)
    fig.colorbar(mappable, ax=axes, shrink=0.8)
    fig.suptitle(title, fontsize=10)
    return fig


def save_forecast_animation(
    input_latents: torch.Tensor,
    target_latents: torch.Tensor,
    sample_latents: torch.Tensor,
    path: Path,
    title: str,
    fps: int = 2,
    dpi: int = 80,
) -> Path:
    """Save a GIF that plays the input frames and then the forecast frames, per case and member.

    Each row is a case. The first panel plays the input history followed by
    the target; each following panel plays the same input history followed
    by one sampled ensemble member.

    Parameters
    ----------
    input_latents : torch.Tensor
        Input histories, shape ``(cases, 1, input_steps, height, width)``.
    target_latents : torch.Tensor
        Targets, shape ``(cases, 1, forecast_steps, height, width)``.
    sample_latents : torch.Tensor
        Samples, shape ``(cases, members, 1, forecast_steps, height, width)``.
    path : Path
        Output GIF path.
    title : str
        Figure title.
    fps : int, optional
        Frames per second. Default is ``2``.
    dpi : int, optional
        Resolution. Default is ``80``.

    Returns
    -------
    Path
        The path the animation was written to.
    """
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    n_cases, n_members = sample_latents.shape[:2]
    input_steps, forecast_steps = input_latents.shape[2], target_latents.shape[2]
    target_sequences = torch.cat([input_latents, target_latents], dim=2)[:, None]
    member_sequences = torch.cat([input_latents[:, None].expand(-1, n_members, -1, -1, -1, -1), sample_latents], dim=3)
    sequences = torch.cat([target_sequences, member_sequences], dim=1)[:, :, 0]
    vmax = float(target_latents.abs().max())

    fig = Figure(figsize=(1.4 * (n_members + 1) + 0.4, 1.45 * n_cases + 0.7), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(n_cases, n_members + 1, squeeze=False)
    images = []
    for case in range(n_cases):
        for panel in range(n_members + 1):
            ax = axes[case, panel]
            images.append(ax.imshow(sequences[case, panel, 0].numpy(), vmin=-vmax, vmax=vmax, cmap="RdBu_r"))
            ax.set_xticks([])
            ax.set_yticks([])
            if case == 0:
                ax.set_title("truth" if panel == 0 else f"member {panel - 1}", fontsize=8)
    suptitle = fig.suptitle(title, fontsize=9)

    def draw_frame(frame: int) -> list:
        """Draw one time step for every panel.

        Parameters
        ----------
        frame : int
            Index into the input-then-forecast sequence.

        Returns
        -------
        list
            The updated artists.
        """
        for index, image in enumerate(images):
            case, panel = divmod(index, n_members + 1)
            image.set_data(sequences[case, panel, frame].numpy())
        phase = (
            f"input t={frame - input_steps + 1}" if frame < input_steps else f"forecast t=+{frame - input_steps + 1}"
        )
        suptitle.set_text(f"{title}\n{phase}")
        return [*images, suptitle]

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    FuncAnimation(fig, draw_frame, frames=input_steps + forecast_steps).save(
        path, writer=PillowWriter(fps=fps), dpi=dpi
    )
    return path


def plot_displacement_scatter(
    true_displacement: Float[torch.Tensor, "n 2"], sampled_displacement: Float[torch.Tensor, "n 2"], title: str
) -> "Figure":
    """Plot sampled against true blob displacement, one panel per direction.

    Parameters
    ----------
    true_displacement : Float[torch.Tensor, "n 2"]
        True displacement ``(dy, dx)`` from the last input frame, in pixels.
    sampled_displacement : Float[torch.Tensor, "n 2"]
        Displacement of the blob in the sampled forecasts.
    title : str
        Figure title.

    Returns
    -------
    matplotlib.figure.Figure
        The figure, with the one-to-one line.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(7, 3.6), layout="constrained")
    FigureCanvasAgg(fig)
    limit = float(torch.cat([true_displacement, sampled_displacement]).nan_to_num().abs().max()) + 0.5
    for ax, index, name in zip(fig.subplots(1, 2), (0, 1), ("y", "x"), strict=True):
        ax.plot([-limit, limit], [-limit, limit], color="k", lw=0.8, label="perfect forecast")
        ax.scatter(true_displacement[:, index], sampled_displacement[:, index], s=6, alpha=0.4, label="samples")
        ax.axhline(0, color="0.6", lw=0.8, ls=":", label="persistence")
        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)
        ax.set_aspect("equal")
        ax.set_xlabel(f"true displacement in {name} (px)")
        ax.set_ylabel(f"sampled displacement in {name} (px)")
    ax.legend(fontsize=8)
    fig.suptitle(title, fontsize=10)
    return fig


def plot_displacement_histograms(
    displacements: dict[str, torch.Tensor], expected_modes: tuple[float, ...], title: str
) -> "Figure":
    """Plot histograms of the blob's sampled displacement, one panel per sampler setting.

    Parameters
    ----------
    displacements : dict of str to torch.Tensor
        One-dimensional displacements in pixels, keyed by panel label.
    expected_modes : tuple of float
        Displacements of the true outcomes, drawn as vertical lines.
    title : str
        Figure title.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(3.6 * len(displacements), 3.2), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, len(displacements), squeeze=False, sharey=True)[0]
    limit = max(abs(mode) for mode in expected_modes) * 1.75
    for ax, (label, values) in zip(axes, displacements.items(), strict=True):
        values = values[~values.isnan()]
        ax.hist(values.numpy(), bins=torch.linspace(-limit, limit, 36).numpy(), alpha=0.7)
        for mode in expected_modes:
            ax.axvline(mode, color="k", lw=1, ls="--")
        ax.set_title(f"{label} (n={len(values)})", fontsize=9)
        ax.set_xlabel("displacement in x after the last forecast step (px)")
    axes[0].set_ylabel("number of samples")
    fig.suptitle(title, fontsize=10)
    return fig


def plot_loss_by_diffusion_step(
    diffusion_step_index: Int[torch.Tensor, " n"],
    losses: dict[str, Float[torch.Tensor, " n"]],
    n_diffusion_steps: int,
    title: str,
    n_bins: int = 20,
) -> "Figure":
    """Plot the mean loss in bins of the diffusion step, one line per evaluation.

    Parameters
    ----------
    diffusion_step_index : Int[torch.Tensor, "n"]
        Diffusion step of each evaluated sample.
    losses : dict of str to Float[torch.Tensor, "n"]
        Per-sample losses, keyed by label.
    n_diffusion_steps : int
        Number of diffusion steps of the schedule.
    title : str
        Figure title.
    n_bins : int, optional
        Number of bins. Default is ``20``.

    Returns
    -------
    matplotlib.figure.Figure
        The figure, with a logarithmic loss axis.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    edges = torch.linspace(0, n_diffusion_steps, n_bins + 1)
    bin_index = torch.bucketize(diffusion_step_index.float(), edges[1:-1], right=True)
    centres = 0.5 * (edges[1:] + edges[:-1])
    fig = Figure(figsize=(6, 3.6), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    for label, values in losses.items():
        binned = torch.stack(
            [
                values[bin_index == b].mean() if bool((bin_index == b).any()) else torch.tensor(torch.nan)
                for b in range(n_bins)
            ]
        )
        ax.plot(centres.numpy(), binned.numpy(), "o-", ms=3, label=f"{label} (mean {float(values.mean()):.3g})")
    ax.set_yscale("log")
    ax.set_xlabel("diffusion step $k$")
    ax.set_ylabel("noise-prediction MSE")
    ax.legend(fontsize=8)
    ax.set_title(title, fontsize=10)
    return fig
