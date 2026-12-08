"""Diagnostics for checking that the latent diffusion components work.

The functions here are shared by the tests in ``tests/models/test_diffusion.py``
and the explanatory notebook ``docs/latent_diffusion.ipynb``, so that what is
asserted in the tests is exactly what is shown in the documentation.

matplotlib is only imported inside the plotting functions, so importing this
module does not require it.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from beartype import beartype
from jaxtyping import Float, Int, jaxtyped

from mlcast.models.diffusion.conditioner import ConditionerNet
from mlcast.models.diffusion.denoiser import BaseDenoiser
from mlcast.models.diffusion.net import LatentDiffusionNet
from mlcast.models.diffusion.sampler import BaseDiffusionSampler, DDIMSampler
from mlcast.models.diffusion.scheduler import BetaSchedule, DiffusionScheduler, extract_schedule_value

if TYPE_CHECKING:
    from matplotlib.figure import Figure


class OracleDenoiser(BaseDenoiser):
    """Denoiser that knows the clean target and returns the exact added noise.

    A :class:`BaseDenoiser` that ignores the conditioning context.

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
    beta_schedule: BetaSchedule = "linear",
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
    beta_schedule : {"linear", "scaled_linear"}, optional
        Beta schedule type, see :class:`DiffusionScheduler`. Default is ``"linear"``.

    Returns
    -------
    LatentDiffusionNet
        Diffusion network with an oracle denoiser.
    """
    scheduler = DiffusionScheduler(n_diffusion_steps=n_diffusion_steps, beta_schedule=beta_schedule)
    conditioner = ConditionerNet(latent_channels=clean_latent.shape[1], hidden_channels=4, num_blocks=1)
    return LatentDiffusionNet(
        conditioner=conditioner,
        denoiser=OracleDenoiser(clean_latent=clean_latent, scheduler=scheduler),
        scheduler=scheduler,
    )


class GaussianOptimalDenoiser(BaseDenoiser):
    """Closed-form optimal noise predictor for data that is ``N(mu, sigma^2)`` per element.

    A :class:`BaseDenoiser` that ignores the conditioning context.

    If every element of the clean latent is independently ``N(mu, sigma^2)``,
    the noisy latent at diffusion step ``k``,
    ``x_k = a_k * x_0 + b_k * noise`` with ``a_k = sqrt(alpha_bar_k)`` and
    ``b_k = sqrt(1 - alpha_bar_k)``, is Gaussian too, and the noise prediction
    that minimises the training loss is the conditional mean

    ``E[noise | x_k] = b_k * (x_k - a_k * mu) / (a_k^2 * sigma^2 + b_k^2)``.

    A sampler driven by this denoiser has no learning error, so its samples
    should follow ``N(mu, sigma^2)`` up to the discretisation error of the
    sampler. Unlike :class:`OracleDenoiser`, it does not know any particular
    clean latent, so it checks that the sampler turns noise into the right
    *distribution*, including the fresh noise added at each step when
    ``eta > 0``.

    Parameters
    ----------
    mu : float
        Mean of the data distribution.
    sigma : float
        Standard deviation of the data distribution.
    scheduler : DiffusionScheduler
        The noise schedule, which must match the one used by the sampler.
    """

    def __init__(self, mu: float, sigma: float, scheduler: DiffusionScheduler) -> None:
        super().__init__()
        self.mu = mu
        self.sigma = sigma
        for name, value in scheduler.buffers(device=torch.device("cpu")).items():
            self.register_buffer(name, value)

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        noisy: Float[torch.Tensor, "batch latent_channels forecast_steps height width"],
        diffusion_step_index: Int[torch.Tensor, " batch"],
        context: Float[torch.Tensor, "batch condition_channels input_steps height width"],
    ) -> Float[torch.Tensor, "batch latent_channels forecast_steps height width"]:
        """Return the expected noise given the noisy latent (the context is ignored).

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
            The optimal (minimum mean-square error) noise prediction.
        """
        sqrt_alpha = extract_schedule_value(self.sqrt_alphas_cumprod, diffusion_step_index, noisy.shape)
        sqrt_one_minus_alpha = extract_schedule_value(
            self.sqrt_one_minus_alphas_cumprod, diffusion_step_index, noisy.shape
        )
        noisy_variance = sqrt_alpha**2 * self.sigma**2 + sqrt_one_minus_alpha**2
        return sqrt_one_minus_alpha * (noisy - sqrt_alpha * self.mu) / noisy_variance


def build_gaussian_optimal_diffusion_net(
    mu: float, sigma: float, n_diffusion_steps: int, latent_channels: int = 1
) -> LatentDiffusionNet:
    """Build a ``LatentDiffusionNet`` whose denoiser is a ``GaussianOptimalDenoiser``.

    As in :func:`build_oracle_diffusion_net`, the conditioner is a small
    untrained ``ConditionerNet`` whose output is ignored by the denoiser.

    Parameters
    ----------
    mu : float
        Mean of the data distribution.
    sigma : float
        Standard deviation of the data distribution.
    n_diffusion_steps : int
        Number of diffusion steps in the noise schedule.
    latent_channels : int, optional
        Number of latent channels. Default is ``1``.

    Returns
    -------
    LatentDiffusionNet
        Diffusion network with the closed-form optimal denoiser.
    """
    scheduler = DiffusionScheduler(n_diffusion_steps=n_diffusion_steps)
    conditioner = ConditionerNet(latent_channels=latent_channels, hidden_channels=4, num_blocks=1)
    return LatentDiffusionNet(
        conditioner=conditioner,
        denoiser=GaussianOptimalDenoiser(mu=mu, sigma=sigma, scheduler=scheduler),
        scheduler=scheduler,
    )


@dataclass
class ChainMoments:
    """Mean and variance over all elements of the states of a reverse chain.

    Attributes
    ----------
    steps : list of int
        Diffusion steps visited, from the last step down to 0.
    means, variances : torch.Tensor
        Mean and variance of the noisy latent ``x_k`` passed to the denoiser
        at each visited step, shape ``(n_steps,)``, in float64.
    final_mean, final_variance : float
        Mean and variance of the sampler's output.
    """

    steps: list[int]
    means: torch.Tensor
    variances: torch.Tensor
    final_mean: float
    final_variance: float


def record_chain_moments(
    sampler: BaseDiffusionSampler,
    input_latents: Float[torch.Tensor, "batch latent_channels input_steps height width"],
    output_shape: tuple[int, int, int, int, int],
) -> tuple[ChainMoments, torch.Tensor]:
    """Run a sampler and record the mean and variance over all elements at each reverse step.

    Unlike :func:`run_reverse_chain`, only two numbers are kept per step, so
    many independent draws (elements) can be followed through long chains.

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
    tuple of ChainMoments and torch.Tensor
        The moments along the chain and the final samples.
    """
    steps: list[int] = []
    means: list[float] = []
    variances: list[float] = []

    def record_step(step: int, noisy_latent: torch.Tensor, predicted_clean_latent: torch.Tensor) -> None:
        """Store the moments of one reverse step.

        Parameters
        ----------
        step : int
            Diffusion step being denoised.
        noisy_latent : torch.Tensor
            Noisy latent at that step.
        predicted_clean_latent : torch.Tensor
            Clean latent predicted from it (unused).
        """
        values = noisy_latent.double()
        steps.append(step)
        means.append(float(values.mean()))
        variances.append(float(values.var()))

    with torch.no_grad():
        samples = sampler.sample(input_latents, output_shape, step_callback=record_step)
    moments = ChainMoments(
        steps=steps,
        means=torch.tensor(means, dtype=torch.float64),
        variances=torch.tensor(variances, dtype=torch.float64),
        final_mean=float(samples.double().mean()),
        final_variance=float(samples.double().var()),
    )
    return moments, samples


def compute_gaussian_forward_moments(
    net: LatentDiffusionNet, steps: list[int], mu: float, sigma: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and variance of the forward-process marginal ``q(x_k)`` for ``N(mu, sigma^2)`` data.

    ``x_k = a_k * x_0 + b_k * noise`` has mean ``a_k * mu`` and variance
    ``a_k^2 * sigma^2 + b_k^2``. A perfect reverse process visits exactly these
    marginals.

    Parameters
    ----------
    net : LatentDiffusionNet
        Network holding the noise schedule.
    steps : list of int
        Diffusion steps to evaluate.
    mu : float
        Mean of the data distribution.
    sigma : float
        Standard deviation of the data distribution.

    Returns
    -------
    tuple of torch.Tensor
        Means and variances, each of shape ``(len(steps),)``, in float64.
    """
    alpha_bar = net.alphas_cumprod.double()[steps]
    return alpha_bar.sqrt() * mu, alpha_bar * sigma**2 + (1 - alpha_bar)


def compute_gaussian_ddim_chain_moments(sampler: DDIMSampler, mu: float, sigma: float) -> ChainMoments:
    """Exact mean and variance of each state of a DDIM chain driven by the Gaussian optimal denoiser.

    With :class:`GaussianOptimalDenoiser`, both the noise prediction and the
    predicted clean latent are linear in ``x_k``, so each DDIM step maps
    ``x_k`` to ``x_s = c * (x_k - a_k * mu) + a_s * mu + sigma_k * z`` with fresh
    noise ``z`` and a constant ``c``. Starting from ``x ~ N(0, 1)`` the mean and
    variance can therefore be propagated exactly through the *discrete* chain
    the sampler runs (same visited steps, same ``eta``). Comparing sample
    statistics with these values checks the sampler code to within sampling
    error; comparing these values with ``N(mu, sigma^2)`` gives the
    discretisation error of the sampler itself.

    Parameters
    ----------
    sampler : DDIMSampler
        Sampler whose net uses the noise schedule; its visited steps and
        ``eta`` are used.
    mu : float
        Mean of the data distribution.
    sigma : float
        Standard deviation of the data distribution.

    Returns
    -------
    ChainMoments
        Moments of the chain states and of the final sample.
    """
    alphas_cumprod = sampler.net.alphas_cumprod.double()
    steps = sampler.build_sampling_steps()
    mean, variance = 0.0, 1.0
    means: list[float] = []
    variances: list[float] = []
    for position, step in enumerate(steps):
        means.append(mean)
        variances.append(variance)
        alpha_bar = float(alphas_cumprod[step])
        sqrt_alpha, sqrt_one_minus_alpha = alpha_bar**0.5, (1 - alpha_bar) ** 0.5
        noisy_variance = alpha_bar * sigma**2 + (1 - alpha_bar)
        if position == len(steps) - 1:
            # The output is the predicted clean latent,
            # mu + sqrt_alpha * sigma^2 * (x - sqrt_alpha * mu) / noisy_variance.
            gain = sqrt_alpha * sigma**2 / noisy_variance
            mean, variance = mu + gain * (mean - sqrt_alpha * mu), gain**2 * variance
            break
        alpha_bar_next = float(alphas_cumprod[steps[position + 1]])
        step_sigma = (
            sampler.eta * ((1 - alpha_bar_next) / (1 - alpha_bar)) ** 0.5 * (1 - alpha_bar / alpha_bar_next) ** 0.5
        )
        direction_weight = max(1 - alpha_bar_next - step_sigma**2, 0.0) ** 0.5
        gain = (alpha_bar_next**0.5 * sqrt_alpha * sigma**2 + direction_weight * sqrt_one_minus_alpha) / noisy_variance
        mean = alpha_bar_next**0.5 * mu + gain * (mean - sqrt_alpha * mu)
        variance = gain**2 * variance + step_sigma**2
    return ChainMoments(
        steps=steps,
        means=torch.tensor(means, dtype=torch.float64),
        variances=torch.tensor(variances, dtype=torch.float64),
        final_mean=mean,
        final_variance=variance,
    )


def plot_gaussian_sampling(
    samples: torch.Tensor,
    empirical: ChainMoments,
    expected: ChainMoments,
    net: LatentDiffusionNet,
    mu: float,
    sigma: float,
    title: str,
) -> "Figure":
    """Plot samples from the Gaussian optimal denoiser against the target distribution.

    Left: histogram of the final samples with the target density
    ``N(mu, sigma^2)``. Middle and right: sample mean and variance of the
    chain state at each visited diffusion step, with the exact moments of the
    discrete DDIM chain and the forward-process marginals ``q(x_k)``.

    Parameters
    ----------
    samples : torch.Tensor
        Final samples; every element is treated as an independent draw.
    empirical : ChainMoments
        Sample moments along the chain, from :func:`record_chain_moments`.
    expected : ChainMoments
        Exact moments of the discrete chain, from :func:`compute_gaussian_ddim_chain_moments`.
    net : LatentDiffusionNet
        Network holding the noise schedule.
    mu : float
        Mean of the data distribution.
    sigma : float
        Standard deviation of the data distribution.
    title : str
        Figure title.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    samples = samples.flatten().double()
    forward_means, forward_variances = compute_gaussian_forward_moments(net, empirical.steps, mu, sigma)
    steps_with_output = [*empirical.steps, -1]

    fig = Figure(figsize=(13, 3.6), layout="constrained")
    FigureCanvasAgg(fig)
    ax_hist, ax_mean, ax_var = fig.subplots(1, 3)

    ax_hist.hist(samples.numpy(), bins=80, density=True, alpha=0.6, label="samples")
    grid = torch.linspace(mu - 4 * sigma, mu + 4 * sigma, 200, dtype=torch.float64)
    density = torch.exp(-0.5 * ((grid - mu) / sigma) ** 2) / (sigma * (2 * torch.pi) ** 0.5)
    ax_hist.plot(grid.numpy(), density.numpy(), color="k", label=rf"target $N({mu:g}, {sigma:g}^2)$")
    ax_hist.set_xlabel("sample value")
    ax_hist.set_ylabel("density")
    ax_hist.set_title(
        f"mean {float(samples.mean()):.4f} (target {mu:g})\nvariance {float(samples.var()):.4f} (target {sigma**2:g})",
        fontsize=9,
    )
    ax_hist.legend(fontsize=8)

    panels = (
        (ax_mean, empirical.means, empirical.final_mean, expected.means, expected.final_mean, forward_means, mu),
        (
            ax_var,
            empirical.variances,
            empirical.final_variance,
            expected.variances,
            expected.final_variance,
            forward_variances,
            sigma**2,
        ),
    )
    for ax, sampled, sampled_final, exact, exact_final, forward, target in panels:
        ax.plot(steps_with_output, [*sampled.tolist(), sampled_final], label="samples", lw=2.5, alpha=0.6)
        ax.plot(steps_with_output, [*exact.tolist(), exact_final], "--", label="exact discrete chain")
        ax.plot(steps_with_output, [*forward.tolist(), target], ":", color="k", label=r"forward marginal $q(x_k)$")
        ax.set_xlim(max(steps_with_output), min(steps_with_output))
        ax.set_xlabel("diffusion step $k$ (-1 = sampler output)")
    ax_mean.set_ylabel("mean")
    ax_var.set_ylabel("variance")
    ax_var.legend(fontsize=8)
    fig.suptitle(title)
    return fig


def plot_q_sample_statistics(
    net: LatentDiffusionNet,
    signal_variance: Float[torch.Tensor, " n_diffusion_steps"],
    noise_variance: Float[torch.Tensor, " n_diffusion_steps"],
    total_variance: Float[torch.Tensor, " n_diffusion_steps"],
) -> "Figure":
    """Plot the schedule weights and the empirical vs theoretical variance of ``q_sample``.

    Parameters
    ----------
    net : LatentDiffusionNet
        Network holding the noise schedule.
    signal_variance : Float[torch.Tensor, "n_diffusion_steps"]
        Empirical variance of the part of ``x_k`` explained by the clean
        latent, per diffusion step (theory: ``alpha_bar_k``).
    noise_variance : Float[torch.Tensor, "n_diffusion_steps"]
        Empirical variance of the rest of ``x_k`` (theory: ``1 - alpha_bar_k``).
    total_variance : Float[torch.Tensor, "n_diffusion_steps"]
        Empirical variance of ``x_k`` (theory: ``1`` for unit-variance input).

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    steps = torch.arange(net.n_diffusion_steps).numpy()
    alpha_bar = net.alphas_cumprod.double()

    fig = Figure(figsize=(10, 3.6), layout="constrained")
    FigureCanvasAgg(fig)
    ax_weights, ax_var = fig.subplots(1, 2)
    ax_weights.plot(steps, alpha_bar.sqrt().numpy(), label=r"signal weight $\sqrt{\bar\alpha_k}$")
    ax_weights.plot(steps, (1 - alpha_bar).sqrt().numpy(), label=r"noise weight $\sqrt{1-\bar\alpha_k}$")
    ax_weights.set_xlabel("diffusion step $k$")
    ax_weights.set_ylim(0, 1.05)
    ax_weights.set_title(
        f"{net.n_diffusion_steps} steps: last-step signal weight {float(alpha_bar[-1].sqrt()):.3g}", fontsize=10
    )
    ax_weights.legend(fontsize=8)

    for empirical, theory, label in (
        (total_variance, torch.ones_like(alpha_bar), "total"),
        (signal_variance, alpha_bar, "signal"),
        (noise_variance, 1 - alpha_bar, "noise"),
    ):
        (line,) = ax_var.plot(steps, empirical.numpy(), lw=2.5, alpha=0.5, label=f"{label}, empirical")
        ax_var.plot(steps, theory.numpy(), "--", color=line.get_color(), label=f"{label}, theory")
    ax_var.set_xlabel("diffusion step $k$")
    ax_var.set_ylabel(r"variance of $x_k$ (unit-variance input)")
    ax_var.legend(fontsize=8, ncols=3, loc="center", bbox_to_anchor=(0.5, 0.75))
    return fig


def plot_noised_field_strip(
    net: LatentDiffusionNet, field: Float[torch.Tensor, "height width"], steps: list[int], seed: int = 0
) -> "Figure":
    """Plot one field noised with ``q_sample`` to each of the given diffusion steps (one fixed noise).

    Parameters
    ----------
    net : LatentDiffusionNet
        Network whose ``q_sample`` and schedule are used.
    field : Float[torch.Tensor, "height width"]
        Clean field.
    steps : list of int
        Diffusion steps to show.
    seed : int, optional
        Seed for the noise. Default is ``0``.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    clean = field[None, None, None].expand(len(steps), 1, 1, *field.shape).contiguous()
    noise = torch.randn(field.shape, generator=torch.Generator().manual_seed(seed)).expand_as(clean).contiguous()
    noisy = net.q_sample(clean, torch.tensor(steps, dtype=torch.long), noise=noise)
    vmax = float(noisy.abs().max())

    fig = Figure(figsize=(1.8 * len(steps) + 0.8, 2.2), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, len(steps))
    for ax, step, image in zip(axes, steps, noisy[:, 0, 0], strict=True):
        mappable = ax.imshow(image.numpy(), vmin=-vmax, vmax=vmax, cmap="RdBu_r")
        ax.set_title(rf"$k$ = {step}, $\sqrt{{\bar\alpha_k}}$ = {float(net.sqrt_alphas_cumprod[step]):.2f}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(mappable, ax=list(axes), shrink=0.8)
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
