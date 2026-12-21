"""Diagnostics for checking that the latent diffusion components work.

The functions here are shared by the tests in ``tests/models/test_diffusion.py``
and the explanatory notebook ``docs/latent_diffusion.ipynb``, so that what is
asserted in the tests is exactly what is shown in the documentation.

matplotlib is only imported inside the plotting functions, so importing this
module does not require it.
"""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from beartype import beartype
from jaxtyping import Float, Int, jaxtyped

from mlcast.models.diffusion.conditioner import ConditionerNet
from mlcast.models.diffusion.net import LatentDiffusionNet
from mlcast.models.diffusion.sampler import BaseDiffusionSampler, DDIMSampler
from mlcast.models.diffusion.scheduler import DiffusionScheduler, extract_schedule_value

if TYPE_CHECKING:
    from matplotlib.figure import Figure


class OracleDenoiser(nn.Module):
    """Denoiser that knows the clean target and returns the exact added noise.

    Given a noisy latent ``x_k`` at diffusion step ``k`` and the clean latent
    ``x_0`` it was made from, the noise follows from the forward process
    ``x_k = sqrt(alpha_bar_k) * x_0 + sqrt(1 - alpha_bar_k) * noise``. A
    sampler driven by this denoiser has no learning error, so any difference
    between its output and ``x_0`` comes from the schedule or sampler code.

    Parameters
    ----------
    clean_latent : Float[torch.Tensor, "batch latent_channels forecast_steps height width"]
        The clean latent the oracle denoises towards.
    scheduler : DiffusionScheduler
        The noise schedule, which must match the one used by the sampler.
    """

    def __init__(
        self,
        clean_latent: Float[torch.Tensor, "batch latent_channels forecast_steps height width"],
        scheduler: DiffusionScheduler,
    ) -> None:
        super().__init__()
        self.register_buffer("clean_latent", clean_latent.clone())
        for name, value in scheduler.buffers(device=clean_latent.device, dtype=clean_latent.dtype).items():
            self.register_buffer(name, value)

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        noisy: Float[torch.Tensor, "batch latent_channels forecast_steps height width"],
        diffusion_step_index: Int[torch.Tensor, " batch"],
        context: Float[torch.Tensor, "batch condition_channels input_steps height width"],
    ) -> Float[torch.Tensor, "batch latent_channels forecast_steps height width"]:
        """Return the exact noise in ``noisy`` (the context is ignored).

        Parameters
        ----------
        noisy : Float[torch.Tensor, "batch latent_channels forecast_steps height width"]
            Noisy latent at the given diffusion step.
        diffusion_step_index : Int[torch.Tensor, " batch"]
            Index into the diffusion schedule for each sample.
        context : Float[torch.Tensor, "batch condition_channels input_steps height width"]
            Conditioning context; unused, accepted for interface compatibility.

        Returns
        -------
        Float[torch.Tensor, "batch latent_channels forecast_steps height width"]
            The noise that turns the clean latent into ``noisy`` at this step.
        """
        sqrt_alpha = extract_schedule_value(self.sqrt_alphas_cumprod, diffusion_step_index, noisy.shape)
        sqrt_one_minus_alpha = extract_schedule_value(
            self.sqrt_one_minus_alphas_cumprod, diffusion_step_index, noisy.shape
        )
        return (noisy - sqrt_alpha * self.clean_latent) / sqrt_one_minus_alpha


def build_oracle_diffusion_net(
    clean_latent: Float[torch.Tensor, "batch latent_channels forecast_steps height width"],
    n_diffusion_steps: int,
) -> LatentDiffusionNet:
    """Build a ``LatentDiffusionNet`` whose denoiser is an ``OracleDenoiser``.

    The conditioner is a small untrained ``ConditionerNet``; its output is
    ignored by the oracle but still runs, so the full ``forward`` path is used.

    Parameters
    ----------
    clean_latent : Float[torch.Tensor, "batch latent_channels forecast_steps height width"]
        The clean latent the oracle denoises towards.
    n_diffusion_steps : int
        Number of diffusion steps in the noise schedule.

    Returns
    -------
    LatentDiffusionNet
        Diffusion network with an oracle denoiser.
    """
    scheduler = DiffusionScheduler(n_diffusion_steps=n_diffusion_steps)
    conditioner = ConditionerNet(latent_channels=clean_latent.shape[1], hidden_channels=4, num_blocks=1)
    return LatentDiffusionNet(
        conditioner=conditioner,
        denoiser=OracleDenoiser(clean_latent=clean_latent, scheduler=scheduler),
        scheduler=scheduler,
    )


class AnalyticGaussianDenoiser(nn.Module):
    """Optimal noise predictor for Gaussian data, in closed form.

    If every element of the clean latent is drawn independently from
    ``N(mean, std**2)``, the forward process
    ``x_k = sqrt(alpha_bar_k) * x_0 + sqrt(1 - alpha_bar_k) * noise`` makes
    ``x_k`` and the noise jointly Gaussian. The noise predictor that minimises
    the training loss (the MSE to the true noise) is then the conditional mean

    ``E[noise | x_k] = sqrt(1 - alpha_bar_k) * (x_k - sqrt(alpha_bar_k) * mean)
    / (alpha_bar_k * std**2 + 1 - alpha_bar_k)``,

    i.e. what a perfectly trained network would return. Unlike
    :class:`OracleDenoiser`, it does not know which clean latent a noisy latent
    came from, so a sampler driven by it has to produce the whole data
    distribution, which tests the stochastic part of sampling.

    Parameters
    ----------
    mean : float
        Mean of the Gaussian data distribution.
    std : float
        Standard deviation of the Gaussian data distribution.
    scheduler : DiffusionScheduler
        The noise schedule, which must match the one used by the sampler.
    """

    def __init__(self, mean: float, std: float, scheduler: DiffusionScheduler) -> None:
        super().__init__()
        if std <= 0:
            raise ValueError(f"std ({std}) must be positive.")
        self.mean = mean
        self.std = std
        for name, value in scheduler.buffers(device=torch.device("cpu")).items():
            self.register_buffer(name, value)

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        noisy: Float[torch.Tensor, "batch latent_channels forecast_steps height width"],
        diffusion_step_index: Int[torch.Tensor, " batch"],
        context: Float[torch.Tensor, "batch condition_channels input_steps height width"],
    ) -> Float[torch.Tensor, "batch latent_channels forecast_steps height width"]:
        """Return the optimal noise prediction (the context is ignored).

        Parameters
        ----------
        noisy : Float[torch.Tensor, "batch latent_channels forecast_steps height width"]
            Noisy latent at the given diffusion step.
        diffusion_step_index : Int[torch.Tensor, " batch"]
            Index into the diffusion schedule for each sample.
        context : Float[torch.Tensor, "batch condition_channels input_steps height width"]
            Conditioning context; unused, accepted for interface compatibility.

        Returns
        -------
        Float[torch.Tensor, "batch latent_channels forecast_steps height width"]
            Conditional mean of the noise given ``noisy``.
        """
        alpha_bar = extract_schedule_value(self.alphas_cumprod, diffusion_step_index, noisy.shape)
        return (
            torch.sqrt(1 - alpha_bar)
            * (noisy - torch.sqrt(alpha_bar) * self.mean)
            / (alpha_bar * self.std**2 + 1 - alpha_bar)
        )


def build_analytic_gaussian_diffusion_net(mean: float, std: float, n_diffusion_steps: int) -> LatentDiffusionNet:
    """Build a ``LatentDiffusionNet`` whose denoiser is an ``AnalyticGaussianDenoiser``.

    The conditioner is a small untrained single-channel ``ConditionerNet``; its
    output is ignored by the denoiser but still runs, so the full ``forward``
    path is used.

    Parameters
    ----------
    mean : float
        Mean of the Gaussian data distribution.
    std : float
        Standard deviation of the Gaussian data distribution.
    n_diffusion_steps : int
        Number of diffusion steps in the noise schedule.

    Returns
    -------
    LatentDiffusionNet
        Diffusion network with the analytic Gaussian denoiser.
    """
    scheduler = DiffusionScheduler(n_diffusion_steps=n_diffusion_steps)
    conditioner = ConditionerNet(latent_channels=1, hidden_channels=4, num_blocks=1)
    return LatentDiffusionNet(
        conditioner=conditioner,
        denoiser=AnalyticGaussianDenoiser(mean=mean, std=std, scheduler=scheduler),
        scheduler=scheduler,
    )


def predict_ddim_gaussian_sample_statistics(sampler: DDIMSampler, mean: float, std: float) -> tuple[float, float]:
    """Compute the exact mean and standard deviation of DDIM samples for Gaussian data.

    With the :class:`AnalyticGaussianDenoiser`, each DDIM step is an affine
    map of the current latent plus, for ``eta > 0``, independent Gaussian
    noise. Starting from ``N(0, 1)``, the samples therefore stay Gaussian, and
    their mean and variance follow from propagating the affine maps through
    the visited diffusion steps. This is independent of the sampler code, which
    it is meant to check. It is only exact for the analytic denoiser.

    Parameters
    ----------
    sampler : DDIMSampler
        Sampler whose diffusion steps, ``eta`` and noise schedule are used.
    mean : float
        Mean of the Gaussian data distribution.
    std : float
        Standard deviation of the Gaussian data distribution.

    Returns
    -------
    tuple of float
        Mean and standard deviation of the samples the sampler should produce.
    """
    alphas_cumprod = sampler.net.alphas_cumprod.double().cpu()
    steps = sampler.build_sampling_steps()
    sample_mean, sample_variance = 0.0, 1.0
    for position, step in enumerate(steps):
        alpha_bar = float(alphas_cumprod[step])
        # Optimal noise prediction: noise_hat = gain * (x - sqrt(alpha_bar) * mean).
        gain = math.sqrt(1 - alpha_bar) / (alpha_bar * std**2 + 1 - alpha_bar)
        # Predicted clean latent: x0_hat = (x - sqrt(1 - alpha_bar) * noise_hat) / sqrt(alpha_bar)
        #                                = x0_scale * x + x0_offset.
        x0_scale = (1 - math.sqrt(1 - alpha_bar) * gain) / math.sqrt(alpha_bar)
        x0_offset = math.sqrt(1 - alpha_bar) * gain * mean
        if position == len(steps) - 1:
            return x0_scale * sample_mean + x0_offset, math.sqrt(x0_scale**2 * sample_variance)
        alpha_bar_next = float(alphas_cumprod[steps[position + 1]])
        sigma = (
            sampler.eta * math.sqrt((1 - alpha_bar_next) / (1 - alpha_bar)) * math.sqrt(1 - alpha_bar / alpha_bar_next)
        )
        direction_scale = math.sqrt(max(1 - alpha_bar_next - sigma**2, 0.0))
        # x_next = sqrt(alpha_bar_next) * x0_hat + direction_scale * noise_hat + sigma * fresh_noise.
        scale = math.sqrt(alpha_bar_next) * x0_scale + direction_scale * gain
        offset = math.sqrt(alpha_bar_next) * x0_offset - direction_scale * gain * math.sqrt(alpha_bar) * mean
        sample_mean = scale * sample_mean + offset
        sample_variance = scale**2 * sample_variance + sigma**2
    raise ValueError("The sampler visits no diffusion steps.")


@dataclass
class ReverseChainStatistics:
    """Summary statistics of the noisy latent along one run of the reverse process.

    Unlike :class:`ReverseChain`, only the mean and standard deviation over all
    elements are kept at each step, so long chains on large latents fit in
    memory.

    Attributes
    ----------
    steps : list of int
        Diffusion step denoised at each record, from the last step down to 0.
    means : list of float
        Mean of the noisy latent at each recorded step.
    stds : list of float
        Standard deviation of the noisy latent at each recorded step.
    final_latent : torch.Tensor
        The sampler's output.
    """

    steps: list[int]
    means: list[float]
    stds: list[float]
    final_latent: torch.Tensor


def run_reverse_chain_statistics(
    sampler: BaseDiffusionSampler,
    input_latents: Float[torch.Tensor, "batch latent_channels input_steps height width"],
    output_shape: tuple[int, int, int, int, int],
) -> ReverseChainStatistics:
    """Run a sampler and record the mean and standard deviation of every reverse step.

    Parameters
    ----------
    sampler : BaseDiffusionSampler
        Sampler (with its diffusion network) to run.
    input_latents : Float[torch.Tensor, "batch latent_channels input_steps height width"]
        Encoded input-history latents.
    output_shape : tuple of int
        Shape of the forecast latent, ``(batch, channels, forecast_steps, height, width)``.

    Returns
    -------
    ReverseChainStatistics
        The recorded statistics and the final sample.
    """
    steps: list[int] = []
    means: list[float] = []
    stds: list[float] = []

    def record_step(step: int, noisy_latent: torch.Tensor, predicted_clean_latent: torch.Tensor) -> None:
        """Store the statistics of one reverse step.

        Parameters
        ----------
        step : int
            Diffusion step being denoised.
        noisy_latent : torch.Tensor
            Noisy latent at that step.
        predicted_clean_latent : torch.Tensor
            Clean latent predicted from it; unused.
        """
        del predicted_clean_latent
        steps.append(step)
        means.append(float(noisy_latent.mean()))
        stds.append(float(noisy_latent.std()))

    with torch.no_grad():
        final_latent = sampler.sample(input_latents, output_shape, step_callback=record_step)
    return ReverseChainStatistics(steps=steps, means=means, stds=stds, final_latent=final_latent)


def plot_gaussian_sampling_statistics(
    statistics: ReverseChainStatistics,
    alphas_cumprod: torch.Tensor,
    mean: float,
    std: float,
) -> "Figure":
    """Plot sampled Gaussian data against the target distribution and the forward-process marginals.

    Parameters
    ----------
    statistics : ReverseChainStatistics
        Recorded reverse-chain statistics, sampled with an
        :class:`AnalyticGaussianDenoiser`.
    alphas_cumprod : torch.Tensor
        Cumulative products of the noise schedule, ``alpha_bar_k`` for every
        diffusion step.
    mean : float
        Mean of the Gaussian data distribution.
    std : float
        Standard deviation of the Gaussian data distribution.

    Returns
    -------
    matplotlib.figure.Figure
        Left: histogram of the final samples with the target density. Right:
        mean and standard deviation of the noisy latent at each diffusion step,
        next to the forward-process values ``sqrt(alpha_bar_k) * mean`` and
        ``sqrt(alpha_bar_k * std**2 + 1 - alpha_bar_k)``.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    samples = statistics.final_latent.flatten().cpu().numpy()
    alpha_bar = alphas_cumprod.double().cpu()[statistics.steps]
    expected_means = (torch.sqrt(alpha_bar) * mean).tolist()
    expected_stds = torch.sqrt(alpha_bar * std**2 + 1 - alpha_bar).tolist()

    fig = Figure(figsize=(10, 3.5), layout="constrained")
    FigureCanvasAgg(fig)
    ax_hist, ax_chain = fig.subplots(1, 2)

    ax_hist.hist(samples, bins=100, density=True, alpha=0.6, label="samples")
    grid = torch.linspace(mean - 4 * std, mean + 4 * std, 200, dtype=torch.float64)
    density = torch.exp(-((grid - mean) ** 2) / (2 * std**2)) / (std * math.sqrt(2 * math.pi))
    ax_hist.plot(grid.numpy(), density.numpy(), color="black", label=f"target $N({mean}, {std}^2)$")
    ax_hist.set_xlabel("value")
    ax_hist.set_ylabel("density")
    ax_hist.set_title(f"samples: mean {samples.mean():.3f}, std {samples.std():.3f}")
    ax_hist.legend()

    ax_chain.plot(statistics.steps, statistics.means, color="C0", label="sample mean")
    ax_chain.plot(statistics.steps, expected_means, color="C0", linestyle="--", label="forward-process mean")
    ax_chain.plot(statistics.steps, statistics.stds, color="C1", label="sample std")
    ax_chain.plot(statistics.steps, expected_stds, color="C1", linestyle="--", label="forward-process std")
    ax_chain.set_xlim(max(statistics.steps), min(statistics.steps))
    ax_chain.set_xlabel("diffusion step $k$ (sampling runs left to right)")
    ax_chain.set_title("noisy latent $x_k$ along the reverse chain")
    ax_chain.legend()
    return fig


@dataclass
class ForwardProcessStatistics:
    """Statistics of ``LatentDiffusionNet.q_sample`` measured on unit-variance data.

    Attributes
    ----------
    steps : list of int
        Diffusion steps the statistics were measured at.
    signal_weights : list of float
        Regression coefficient of the noisy latent on the clean latent, which
        estimates ``sqrt(alpha_bar_k)``.
    noise_weights : list of float
        Standard deviation of what the clean latent does not explain, which
        estimates ``sqrt(1 - alpha_bar_k)``.
    variances : list of float
        Total variance of the noisy latent, which should be 1.
    """

    steps: list[int]
    signal_weights: list[float]
    noise_weights: list[float]
    variances: list[float]


def measure_forward_process_statistics(
    net: LatentDiffusionNet, steps: list[int], sample_shape: tuple[int, int, int, int] = (1, 4, 256, 256)
) -> ForwardProcessStatistics:
    """Measure how much signal and noise ``q_sample`` mixes at the given diffusion steps.

    Clean latents are drawn from ``N(0, 1)`` and noised with the noise drawn by
    ``q_sample`` itself. For unit-variance data the total variance is
    ``alpha_bar_k + (1 - alpha_bar_k) = 1`` whatever the schedule, so it cannot
    reveal a wrong schedule; the signal and noise weights are therefore
    measured separately.

    Parameters
    ----------
    net : LatentDiffusionNet
        Diffusion network whose ``q_sample`` is measured.
    steps : list of int
        Diffusion steps to measure.
    sample_shape : tuple of int, optional
        Shape ``(channels, time, height, width)`` of the latent drawn at each
        step. Default is ``(1, 4, 256, 256)``, i.e. 262144 samples.

    Returns
    -------
    ForwardProcessStatistics
        The measured statistics.
    """
    signal_weights: list[float] = []
    noise_weights: list[float] = []
    variances: list[float] = []
    for step in steps:
        clean = torch.randn(1, *sample_shape)
        noisy = net.q_sample(clean, torch.tensor([step]))
        clean_anomaly, noisy_anomaly = clean - clean.mean(), noisy - noisy.mean()
        signal_weight = (clean_anomaly * noisy_anomaly).mean() / (clean_anomaly**2).mean()
        signal_weights.append(float(signal_weight))
        noise_weights.append(float((noisy_anomaly - signal_weight * clean_anomaly).std()))
        variances.append(float(noisy.var()))
    return ForwardProcessStatistics(
        steps=steps, signal_weights=signal_weights, noise_weights=noise_weights, variances=variances
    )


def plot_forward_process_statistics(
    statistics: list[ForwardProcessStatistics], alphas_cumprod: list[torch.Tensor]
) -> "Figure":
    """Plot measured ``q_sample`` statistics against one or more noise schedules.

    Parameters
    ----------
    statistics : list of ForwardProcessStatistics
        Measured statistics, one entry per schedule.
    alphas_cumprod : list of torch.Tensor
        ``alpha_bar_k`` for every diffusion step, one tensor per schedule.

    Returns
    -------
    matplotlib.figure.Figure
        One panel per schedule, with the signal weight, noise weight and total
        variance: lines from the schedule, dots measured.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(5 * len(statistics), 3.5), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, len(statistics), sharey=True, squeeze=False)[0]
    for ax, measured, alpha_bar in zip(axes, statistics, alphas_cumprod, strict=True):
        alpha_bar = alpha_bar.double().cpu()
        curves = [
            (r"signal weight $\sqrt{\bar\alpha_k}$", torch.sqrt(alpha_bar), measured.signal_weights),
            (r"noise weight $\sqrt{1-\bar\alpha_k}$", torch.sqrt(1 - alpha_bar), measured.noise_weights),
            ("total variance", torch.ones_like(alpha_bar), measured.variances),
        ]
        for index, (label, expected, values) in enumerate(curves):
            ax.plot(range(len(alpha_bar)), expected.numpy(), color=f"C{index}", label=label)
            ax.plot(measured.steps, values, "o", color=f"C{index}", markersize=4)
        ax.set_xlabel("diffusion step $k$")
        ax.set_title(f"{len(alpha_bar)} diffusion steps: last signal weight {math.sqrt(float(alpha_bar[-1])):.3f}")
    axes[0].set_ylabel("lines: schedule, dots: measured")
    axes[0].legend(loc="center left")
    return fig


def plot_noised_fields(
    nets: list[LatentDiffusionNet],
    clean_latent: Float[torch.Tensor, "1 1 1 height width"],
    n_columns: int = 6,
) -> "Figure":
    """Plot one field noised at evenly spaced diffusion steps, one row per network.

    Parameters
    ----------
    nets : list of LatentDiffusionNet
        Diffusion networks whose schedules are compared. All use the same noise.
    clean_latent : Float[torch.Tensor, "1 1 1 height width"]
        The field to noise.
    n_columns : int, optional
        Number of diffusion steps shown, from the first to the last. Default is
        ``6``.

    Returns
    -------
    matplotlib.figure.Figure
        Strips of the noised field.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    noise = torch.randn_like(clean_latent)
    fig = Figure(figsize=(1.7 * n_columns, 2.0 * len(nets)), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(nets), n_columns, squeeze=False)
    for row, net in zip(axes, nets, strict=True):
        steps = torch.linspace(0, net.n_diffusion_steps - 1, n_columns).round().long().tolist()
        for ax, step in zip(row, steps, strict=True):
            noisy = net.q_sample(clean_latent, torch.tensor([step]), noise=noise)
            ax.imshow(noisy[0, 0, 0].cpu().numpy(), vmin=-3, vmax=3, cmap="RdBu_r")
            ax.set_title(f"k = {step}")
            ax.set_xticks([])
            ax.set_yticks([])
        row[0].set_ylabel(f"{net.n_diffusion_steps} steps")
    return fig


def build_moving_blob_latent(
    n_steps: int,
    height: int = 16,
    width: int = 16,
    velocity: tuple[float, float] = (0.0, 2.0),
    amplitude: float = 2.0,
    blob_width: float = 3.0,
) -> Float[torch.Tensor, "1 1 n_steps height width"]:
    """Build a synthetic latent with a Gaussian blob moving at constant velocity.

    Parameters
    ----------
    n_steps : int
        Number of time steps.
    height, width : int, optional
        Spatial size of the latent. Defaults are ``16``.
    velocity : tuple of float, optional
        Displacement per time step as ``(dy, dx)`` in pixels. Default is
        ``(0.0, 2.0)``.
    amplitude : float, optional
        Peak value of the blob. Default is ``2.0``.
    blob_width : float, optional
        Standard deviation of the blob in pixels. Default is ``3.0``.

    Returns
    -------
    Float[torch.Tensor, "1 1 n_steps height width"]
        The latent, with a batch and a channel dimension of size one.
    """
    yy, xx = torch.meshgrid(
        torch.arange(height, dtype=torch.float32), torch.arange(width, dtype=torch.float32), indexing="ij"
    )
    start_y = height / 2 - velocity[0] * (n_steps - 1) / 2
    start_x = width / 2 - velocity[1] * (n_steps - 1) / 2
    frames = []
    for step in range(n_steps):
        centre_y = start_y + velocity[0] * step
        centre_x = start_x + velocity[1] * step
        squared_distance = (yy - centre_y) ** 2 + (xx - centre_x) ** 2
        frames.append(amplitude * torch.exp(-squared_distance / (2 * blob_width**2)))
    return torch.stack(frames)[None, None]


@dataclass
class ReverseChain:
    """Recorded states of one run of the reverse (denoising) process.

    Attributes
    ----------
    steps : list of int
        Diffusion step denoised at each record, from the last step down to 0.
    noisy_latents : torch.Tensor
        Noisy latent at each recorded step, shape ``(n_steps, *latent_shape)``.
    predicted_clean_latents : torch.Tensor
        Clean latent predicted at each recorded step, same shape.
    final_latent : torch.Tensor
        The sampler's output, shape ``latent_shape``.
    """

    steps: list[int]
    noisy_latents: torch.Tensor
    predicted_clean_latents: torch.Tensor
    final_latent: torch.Tensor


def run_reverse_chain(
    sampler: BaseDiffusionSampler,
    input_latents: Float[torch.Tensor, "batch latent_channels input_steps height width"],
    output_shape: tuple[int, int, int, int, int],
) -> ReverseChain:
    """Run a sampler and record every step of the reverse chain.

    Parameters
    ----------
    sampler : BaseDiffusionSampler
        Sampler (with its diffusion network) to run.
    input_latents : Float[torch.Tensor, "batch latent_channels input_steps height width"]
        Encoded input-history latents.
    output_shape : tuple of int
        Shape of the forecast latent, ``(batch, channels, forecast_steps, height, width)``.

    Returns
    -------
    ReverseChain
        The recorded chain and the final sample.
    """
    steps: list[int] = []
    noisy_latents: list[torch.Tensor] = []
    predicted_clean_latents: list[torch.Tensor] = []

    def record_step(step: int, noisy_latent: torch.Tensor, predicted_clean_latent: torch.Tensor) -> None:
        """Store one reverse step.

        Parameters
        ----------
        step : int
            Diffusion step being denoised.
        noisy_latent : torch.Tensor
            Noisy latent at that step.
        predicted_clean_latent : torch.Tensor
            Clean latent predicted from it.
        """
        steps.append(step)
        noisy_latents.append(noisy_latent.detach().clone())
        predicted_clean_latents.append(predicted_clean_latent.detach().clone())

    with torch.no_grad():
        final_latent = sampler.sample(input_latents, output_shape, step_callback=record_step)
    return ReverseChain(
        steps=steps,
        noisy_latents=torch.stack(noisy_latents),
        predicted_clean_latents=torch.stack(predicted_clean_latents),
        final_latent=final_latent,
    )


def _compute_rmse(a: torch.Tensor, b: torch.Tensor) -> float:
    """Compute the root-mean-square difference between two tensors.

    Parameters
    ----------
    a, b : torch.Tensor
        Tensors of the same shape.

    Returns
    -------
    float
        Root-mean-square difference.
    """
    return float(torch.sqrt(torch.mean((a - b) ** 2)))


def plot_reverse_chain_errors(chain: ReverseChain, clean_latent: torch.Tensor) -> "Figure":
    """Plot the error of the noisy and predicted clean latents along the reverse chain.

    Parameters
    ----------
    chain : ReverseChain
        Recorded reverse chain.
    clean_latent : torch.Tensor
        The clean latent the chain should arrive at.

    Returns
    -------
    matplotlib.figure.Figure
        Figure with RMSE against the clean latent vs diffusion step.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    noisy_rmse = [_compute_rmse(latent, clean_latent) for latent in chain.noisy_latents]
    predicted_rmse = [_compute_rmse(latent, clean_latent) for latent in chain.predicted_clean_latents]

    fig = Figure(figsize=(6, 3.5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    # Exact zeros cannot be shown on a log axis, so clip at a floor well below float32 precision.
    error_floor = 1e-9
    ax.plot(chain.steps, [max(value, error_floor) for value in noisy_rmse], label="noisy latent $x_k$")
    ax.plot(
        chain.steps,
        [max(value, error_floor) for value in predicted_rmse],
        label=r"predicted clean latent $\hat{x}_0$",
    )
    ax.set_xlim(max(chain.steps), min(chain.steps))
    ax.set_yscale("log")
    ax.set_ylim(bottom=error_floor)
    ax.set_xlabel("diffusion step $k$ (sampling runs left to right)")
    ax.set_ylabel("RMSE vs clean latent")
    ax.legend()
    return fig


def save_reverse_chain_animation(
    chain: ReverseChain,
    clean_latent: torch.Tensor,
    path: Path,
    n_frames: int = 20,
    time_index: int = 0,
    fps: int = 8,
    dpi: int = 60,
) -> Path:
    """Save a GIF of the noisy latent being denoised, next to the clean target.

    Parameters
    ----------
    chain : ReverseChain
        Recorded reverse chain.
    clean_latent : torch.Tensor
        The clean latent, shape ``(batch, channels, time, height, width)``.
    path : Path
        Output GIF path.
    n_frames : int, optional
        Number of reverse steps to show, evenly spaced. Default is ``20``.
    time_index : int, optional
        Forecast time step to show. Default is ``0``.
    fps : int, optional
        Frames per second. Default is ``8``.
    dpi : int, optional
        Resolution; kept low so the GIF stays small enough to embed in a
        notebook. Default is ``60``.

    Returns
    -------
    Path
        The path the animation was written to.
    """
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    target = clean_latent[0, 0, time_index].cpu().numpy()
    frame_indices = torch.linspace(0, len(chain.steps) - 1, min(n_frames, len(chain.steps))).round().long().tolist()
    vmax = float(target.max())

    fig = Figure(figsize=(5, 2.6), layout="constrained")
    FigureCanvasAgg(fig)
    ax_noisy, ax_target = fig.subplots(1, 2)
    image = ax_noisy.imshow(
        chain.noisy_latents[0, 0, 0, time_index].cpu().numpy(), vmin=-vmax, vmax=vmax, cmap="RdBu_r"
    )
    ax_target.imshow(target, vmin=-vmax, vmax=vmax, cmap="RdBu_r")
    ax_target.set_title("clean latent $x_0$")
    for ax in (ax_noisy, ax_target):
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(image, ax=[ax_noisy, ax_target], shrink=0.8)

    def draw_frame(frame: int) -> list:
        """Draw one reverse step.

        Parameters
        ----------
        frame : int
            Index into the recorded chain.

        Returns
        -------
        list
            The updated artists.
        """
        image.set_data(chain.noisy_latents[frame, 0, 0, time_index].cpu().numpy())
        ax_noisy.set_title(f"noisy latent $x_k$, k = {chain.steps[frame]}")
        return [image]

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    FuncAnimation(fig, draw_frame, frames=frame_indices).save(path, writer=PillowWriter(fps=fps), dpi=dpi)
    return path
