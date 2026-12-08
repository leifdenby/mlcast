from pathlib import Path
from typing import get_args

import pytest
import torch
from loguru import logger

from mlcast.models.diffusion import (
    ConditionerNet,
    DDIMSampler,
    DenoiserUNet,
    DiffusionScheduler,
    LatentDiffusionNet,
)
from mlcast.models.diffusion.diagnostics import (
    build_gaussian_optimal_diffusion_net,
    build_moving_blob_latent,
    build_oracle_diffusion_net,
    compute_gaussian_ddim_chain_moments,
    plot_gaussian_sampling,
    plot_noised_field_strip,
    plot_q_sample_statistics,
    plot_reverse_chain_errors,
    record_chain_moments,
    run_reverse_chain,
    save_reverse_chain_animation,
)
from mlcast.models.diffusion.scheduler import BetaSchedule, extract_schedule_value

# Tolerance, in standard errors, for comparing sample statistics with their expected values.
N_STANDARD_ERRORS = 5.0


BETA_SCHEDULES: tuple[BetaSchedule, ...] = get_args(BetaSchedule)


def _build_diffusion_net(
    latent_channels: int = 1,
    hidden_channels: int = 8,
    n_diffusion_steps: int = 4,
    beta_schedule: BetaSchedule = "linear",
) -> LatentDiffusionNet:
    conditioner = ConditionerNet(latent_channels=latent_channels, hidden_channels=hidden_channels, num_blocks=1)
    denoiser = DenoiserUNet(
        latent_channels=latent_channels,
        condition_channels=hidden_channels,
        hidden_channels=hidden_channels,
        num_blocks=1,
    )
    scheduler = DiffusionScheduler(n_diffusion_steps=n_diffusion_steps, beta_schedule=beta_schedule)
    return LatentDiffusionNet(conditioner=conditioner, denoiser=denoiser, scheduler=scheduler)


def test_linear_beta_schedule_is_linear_in_beta() -> None:
    """The default ``linear`` schedule must be linear in beta between ``beta_start`` and ``beta_end`` (DDPM)."""
    betas = DiffusionScheduler(n_diffusion_steps=1000).buffers(device=torch.device("cpu"), dtype=torch.float64)["betas"]

    torch.testing.assert_close(betas, torch.linspace(1e-4, 2e-2, 1000, dtype=torch.float64))


def test_scaled_linear_beta_schedule_matches_ldcast() -> None:
    """The ``scaled_linear`` schedule must be linear in sqrt(beta) and reproduce LDCast's schedule.

    The reference is LDCast's ``make_beta_schedule("linear", 1000, linear_start=1e-4, linear_end=2e-2)``
    (``ldcast/models/diffusion/utils.py``), written out here, with LDCast's default bounds.
    """
    buffers = DiffusionScheduler(n_diffusion_steps=1000, beta_schedule="scaled_linear").buffers(
        device=torch.device("cpu"), dtype=torch.float64
    )
    ldcast_betas = torch.linspace(1e-4**0.5, 2e-2**0.5, 1000, dtype=torch.float64) ** 2

    torch.testing.assert_close(buffers["betas"], ldcast_betas)
    torch.testing.assert_close(buffers["betas"][[0, -1]], torch.tensor([1e-4, 2e-2], dtype=torch.float64))
    sqrt_beta_increments = buffers["betas"].sqrt().diff()
    torch.testing.assert_close(sqrt_beta_increments, torch.full_like(sqrt_beta_increments, sqrt_beta_increments[0]))
    torch.testing.assert_close(buffers["alphas_cumprod"], torch.cumprod(1 - ldcast_betas, dim=0))


def test_diffusion_scheduler_rejects_unknown_beta_schedule() -> None:
    """An unknown schedule name must raise rather than silently fall back to a default."""
    with pytest.raises(ValueError, match="beta_schedule"):
        DiffusionScheduler(beta_schedule="cosine")  # type: ignore[arg-type]


def test_latent_diffusion_net_api() -> None:
    """LatentDiffusionNet should predict noise with the target latent shape."""
    input_steps = 2
    forecast_steps = 3
    latent_channels = 1
    height = 4
    width = 4
    diffusion_net = _build_diffusion_net(latent_channels=latent_channels, hidden_channels=4, n_diffusion_steps=2)
    noised_target = torch.randn(2, latent_channels, forecast_steps, height, width)
    input_latents = torch.randn(2, latent_channels, input_steps, height, width)
    diffusion_step_index = torch.zeros(2, dtype=torch.long)

    with torch.no_grad():
        predicted_noise = diffusion_net(noised_target, diffusion_step_index, input_latents)

    assert predicted_noise.shape == noised_target.shape


@pytest.mark.parametrize("beta_schedule", BETA_SCHEDULES)
@pytest.mark.parametrize("n_sampling_steps", [None, 20])
def test_oracle_denoiser_recovers_clean_latent(
    plot_dir: Path | None, n_sampling_steps: int | None, beta_schedule: BetaSchedule
) -> None:
    """Deterministic DDIM with a perfect denoiser must follow the forward process back to the clean latent (0.1.1).

    With the exact noise, the sampler's predicted clean latent is exact at every step, and each
    reverse step must land on the forward-process state of the next visited step,
    ``x_k = sqrt(alpha_bar_k) * x_0 + sqrt(1 - alpha_bar_k) * noise``, for one fixed noise. This
    holds both when visiting every diffusion step and when skipping steps. Only checking the final
    output would not be enough: the last step recovers ``x_0`` whatever the earlier steps did.
    Checking every step catches wrong schedule indices or reverse-step formulas.
    """
    torch.manual_seed(0)
    n_diffusion_steps = 200
    clean_latent = build_moving_blob_latent(n_steps=3, height=32, width=32)
    net = build_oracle_diffusion_net(clean_latent, n_diffusion_steps=n_diffusion_steps, beta_schedule=beta_schedule)
    input_latents = torch.randn(1, 1, 2, *clean_latent.shape[-2:])
    sampler = DDIMSampler(net, n_sampling_steps=n_sampling_steps, eta=0.0)

    chain = run_reverse_chain(sampler, input_latents, output_shape=tuple(clean_latent.shape))

    expected_n_steps = n_sampling_steps or n_diffusion_steps
    assert len(chain.steps) == expected_n_steps
    assert chain.steps[0] == n_diffusion_steps - 1 and chain.steps[-1] == 0
    assert chain.steps == sorted(chain.steps, reverse=True)
    torch.testing.assert_close(chain.final_latent, clean_latent, atol=1e-4, rtol=0)
    for predicted_clean_latent in chain.predicted_clean_latents:
        torch.testing.assert_close(predicted_clean_latent, clean_latent, atol=1e-4, rtol=0)

    # The noise implied by the starting latent stays fixed along the chain.
    first_step_index = torch.full((1,), chain.steps[0], dtype=torch.long)
    sqrt_alpha = extract_schedule_value(net.sqrt_alphas_cumprod, first_step_index, clean_latent.shape)
    sqrt_one_minus_alpha = extract_schedule_value(
        net.sqrt_one_minus_alphas_cumprod, first_step_index, clean_latent.shape
    )
    noise = (chain.noisy_latents[0] - sqrt_alpha * clean_latent) / sqrt_one_minus_alpha
    for step, noisy_latent in zip(chain.steps, chain.noisy_latents, strict=True):
        step_index = torch.full((1,), step, dtype=torch.long)
        expected = (
            extract_schedule_value(net.sqrt_alphas_cumprod, step_index, clean_latent.shape) * clean_latent
            + extract_schedule_value(net.sqrt_one_minus_alphas_cumprod, step_index, clean_latent.shape) * noise
        )
        torch.testing.assert_close(noisy_latent, expected, atol=1e-4, rtol=0)

    if plot_dir is not None:
        suffix = ("all_steps" if n_sampling_steps is None else f"{n_sampling_steps}_steps") + f"_{beta_schedule}"
        plot_reverse_chain_errors(chain, clean_latent).savefig(
            plot_dir / f"0.1.1_oracle_reverse_chain_errors_{suffix}.png"
        )
        save_reverse_chain_animation(chain, clean_latent, plot_dir / f"0.1.1_oracle_reverse_chain_{suffix}.gif")


@pytest.mark.parametrize("beta_schedule", BETA_SCHEDULES)
def test_oracle_denoiser_with_fresh_noise_recovers_clean_latent(beta_schedule: BetaSchedule) -> None:
    """Stochastic DDIM (eta = 1, ancestral DDPM) with a perfect denoiser must still end at the clean latent.

    With fresh noise each step the intermediate states no longer follow one fixed noise, but the
    predicted clean latent must stay exact and the chain must end at it.
    """
    torch.manual_seed(0)
    clean_latent = build_moving_blob_latent(n_steps=3, height=32, width=32)
    net = build_oracle_diffusion_net(clean_latent, n_diffusion_steps=200, beta_schedule=beta_schedule)
    input_latents = torch.randn(1, 1, 2, *clean_latent.shape[-2:])

    chain = run_reverse_chain(
        DDIMSampler(net, n_sampling_steps=50, eta=1.0), input_latents, output_shape=tuple(clean_latent.shape)
    )

    torch.testing.assert_close(chain.final_latent, clean_latent, atol=1e-4, rtol=0)
    for predicted_clean_latent in chain.predicted_clean_latents:
        torch.testing.assert_close(predicted_clean_latent, clean_latent, atol=1e-4, rtol=0)


@pytest.mark.parametrize("eta", [0.0, 1.0])
@pytest.mark.parametrize("n_sampling_steps", [None, 50])
def test_gaussian_optimal_denoiser_samples_target_distribution(
    plot_dir: Path | None, n_sampling_steps: int | None, eta: float
) -> None:
    """DDIM with the closed-form optimal denoiser for N(mu, sigma^2) data must sample that distribution (0.1.2).

    Each element of the latent is an independent draw. Two checks:

    - At every visited step, and for the output, the sample mean and variance must equal the
      exact mean and variance of the discrete DDIM chain (propagated analytically, since every
      step is linear for Gaussian data) within sampling error. This checks the sampler code,
      including the fresh noise added when ``eta > 0``, without any tolerance for
      discretisation error.
    - Visiting every diffusion step, the output must match ``N(mu, sigma^2)`` within sampling
      error, both for ``eta = 1`` (ancestral sampling) and for ``eta = 0`` (deterministic DDIM,
      a discretised probability-flow ODE mapping N(0, 1) noise to the data distribution).

    With skipped steps the discrete chain itself under-disperses (for this schedule and
    ``sigma = 0.5``, by about 11 % at ``eta = 0`` and 21 % at ``eta = 1`` with 50 of 1000 steps);
    there the output is checked against the exact discrete chain only, plus the mean against
    ``mu``.
    """
    torch.manual_seed(0)
    mu, sigma = 1.5, 0.5
    net = build_gaussian_optimal_diffusion_net(mu=mu, sigma=sigma, n_diffusion_steps=1000)
    sampler = DDIMSampler(net, n_sampling_steps=n_sampling_steps, eta=eta)
    # The draws are laid out along forecast time, so that the (ignored) conditioner, which runs on
    # the input latents at every step, only sees a tiny field and the test stays fast.
    n_draws = 6400 * 4 * 4
    output_shape = (1, 1, 6400, 4, 4)
    input_latents = torch.zeros(1, 1, 2, 4, 4)

    sampled, samples = record_chain_moments(sampler, input_latents, output_shape)
    expected = compute_gaussian_ddim_chain_moments(sampler, mu=mu, sigma=sigma)

    def assert_moments_close(
        mean: torch.Tensor, variance: torch.Tensor, expected_mean: torch.Tensor, expected_variance: torch.Tensor
    ) -> None:
        """Assert sample moments match expected ones within ``N_STANDARD_ERRORS`` standard errors.

        Parameters
        ----------
        mean, variance : torch.Tensor
            Sample mean and variance.
        expected_mean, expected_variance : torch.Tensor
            Expected mean and variance; the standard errors are computed from the expected variance.
        """
        mean_error = N_STANDARD_ERRORS * torch.sqrt(expected_variance / n_draws)
        variance_error = N_STANDARD_ERRORS * expected_variance * (2 / (n_draws - 1)) ** 0.5
        assert torch.all((mean - expected_mean).abs() <= mean_error), (mean, expected_mean)
        assert torch.all((variance - expected_variance).abs() <= variance_error), (variance, expected_variance)

    assert sampled.steps == expected.steps
    assert_moments_close(sampled.means, sampled.variances, expected.means, expected.variances)
    final_mean = torch.tensor(sampled.final_mean, dtype=torch.float64)
    final_variance = torch.tensor(sampled.final_variance, dtype=torch.float64)
    assert_moments_close(
        final_mean,
        final_variance,
        torch.tensor(expected.final_mean, dtype=torch.float64),
        torch.tensor(expected.final_variance, dtype=torch.float64),
    )
    target_variance = torch.tensor(sigma**2, dtype=torch.float64)
    if n_sampling_steps is None:
        assert_moments_close(final_mean, final_variance, torch.tensor(mu, dtype=torch.float64), target_variance)
    else:
        assert abs(sampled.final_mean - mu) <= N_STANDARD_ERRORS * sigma / n_draws**0.5 + 0.01

    if plot_dir is not None:
        suffix = f"{'all' if n_sampling_steps is None else n_sampling_steps}_steps_eta{eta:g}"
        title = (
            f"Gaussian optimal denoiser, DDIM eta={eta:g}, "
            f"{len(expected.steps)} of {net.n_diffusion_steps} steps, {n_draws} draws"
        )
        plot_gaussian_sampling(samples, sampled, expected, net, mu=mu, sigma=sigma, title=title).savefig(
            plot_dir / f"0.1.2_gaussian_sampling_{suffix}.png", dpi=150
        )


# The last diffusion step should leave at most this weight on the clean latent for it to be close to N(0, 1).
MAX_LAST_STEP_SIGNAL_WEIGHT = 0.02


@pytest.mark.parametrize("beta_schedule", BETA_SCHEDULES)
@pytest.mark.parametrize("n_diffusion_steps", [100, 1000])
def test_q_sample_variance_matches_schedule(
    plot_dir: Path | None, n_diffusion_steps: int, beta_schedule: BetaSchedule
) -> None:
    """For unit-variance input, ``q_sample`` at every step must have the variances the schedule implies (0.1.3).

    ``x_k = sqrt(alpha_bar_k) * x_0 + sqrt(1 - alpha_bar_k) * noise``, with the noise drawn by
    ``q_sample`` itself. For ``x_0 ~ N(0, 1)``, at each step: the total variance is 1, the
    regression slope of ``x_k`` on ``x_0`` (the signal weight) is ``sqrt(alpha_bar_k)``, and the
    variance of the remainder (the noise variance) is ``1 - alpha_bar_k``.
    """
    torch.manual_seed(0)
    net = _build_diffusion_net(n_diffusion_steps=n_diffusion_steps, beta_schedule=beta_schedule)
    n_draws = 128 * 128
    clean = torch.randn(n_diffusion_steps, 1, 1, 128, 128)
    noisy = net.q_sample(clean, torch.arange(n_diffusion_steps))

    flat_clean = clean.flatten(start_dim=1).double()
    flat_noisy = noisy.flatten(start_dim=1).double()
    centred_clean = flat_clean - flat_clean.mean(dim=1, keepdim=True)
    centred_noisy = flat_noisy - flat_noisy.mean(dim=1, keepdim=True)
    signal_weight = (centred_clean * centred_noisy).sum(dim=1) / (centred_clean**2).sum(dim=1)
    noise_variance = (flat_noisy - signal_weight[:, None] * flat_clean).var(dim=1)
    total_variance = flat_noisy.var(dim=1)

    alpha_bar = net.alphas_cumprod.double()
    relative_error = N_STANDARD_ERRORS * (2 / (n_draws - 1)) ** 0.5
    torch.testing.assert_close(total_variance, torch.ones_like(alpha_bar), atol=relative_error, rtol=0)
    assert torch.all(
        (signal_weight - alpha_bar.sqrt()).abs() <= N_STANDARD_ERRORS * ((1 - alpha_bar) / n_draws).sqrt() + 1e-6
    )
    assert torch.all((noise_variance - (1 - alpha_bar)).abs() <= relative_error * (1 - alpha_bar) + 1e-6)

    if plot_dir is not None:
        plot_q_sample_statistics(net, signal_weight**2, noise_variance, total_variance).savefig(
            plot_dir / f"0.1.3_q_sample_statistics_{n_diffusion_steps}_steps_{beta_schedule}.png", dpi=150
        )
        strip_steps = [round(fraction * (n_diffusion_steps - 1)) for fraction in (0, 0.1, 0.25, 0.5, 0.75, 1)]
        field = build_moving_blob_latent(n_steps=1, height=32, width=32)[0, 0, 0]
        plot_noised_field_strip(net, field, strip_steps).savefig(
            plot_dir / f"0.1.3_noised_field_strip_{n_diffusion_steps}_steps_{beta_schedule}.png", dpi=150
        )


@pytest.mark.parametrize(
    ("n_diffusion_steps", "beta_schedule"),
    [
        pytest.param(
            100,
            "linear",
            marks=pytest.mark.xfail(
                strict=True,
                reason=(
                    "With the default beta range (1e-4 to 2e-2) and only 100 steps, alpha_bar at the last step "
                    "is 0.36, so the last step keeps a signal weight of 0.60 and is not close to N(0, 1). The "
                    "experiment config uses 1000 steps."
                ),
            ),
        ),
        pytest.param(
            100,
            "scaled_linear",
            marks=pytest.mark.xfail(
                strict=True,
                reason=(
                    "With the default beta range (1e-4 to 2e-2) and only 100 steps, alpha_bar at the last step "
                    "is 0.48, so the last step keeps a signal weight of 0.70 and is not close to N(0, 1)."
                ),
            ),
        ),
        (1000, "linear"),
        pytest.param(
            1000,
            "scaled_linear",
            marks=pytest.mark.xfail(
                strict=True,
                reason=(
                    "LDCast's schedule (linear in sqrt(beta), 1e-4 to 2e-2, 1000 steps) leaves alpha_bar = 7.3e-4 "
                    "at the last step, a signal weight of 0.027, above MAX_LAST_STEP_SIGNAL_WEIGHT (0.02). This is "
                    "a property of the reference schedule (as in Stable Diffusion, see Lin et al. 2024, 'Common "
                    "diffusion noise schedules and sample steps are flawed'), kept to match LDCast."
                ),
            ),
        ),
    ],
)
def test_q_sample_last_step_is_close_to_standard_normal(n_diffusion_steps: int, beta_schedule: BetaSchedule) -> None:
    """At the last diffusion step ``q_sample`` must leave (almost) pure N(0, 1) noise (0.1.3).

    For unit-variance input ``x_T`` is N(0, 1) whatever the schedule, so the check is that it is
    nearly independent of the input: its correlation with ``x_0`` (the signal weight
    ``sqrt(alpha_bar_T)``) must be below ``MAX_LAST_STEP_SIGNAL_WEIGHT``. Only then does the
    sampler, which starts from N(0, 1), start from the right distribution for any data.
    """
    torch.manual_seed(0)
    net = _build_diffusion_net(n_diffusion_steps=n_diffusion_steps, beta_schedule=beta_schedule)
    n_draws = 1000 * 1000
    clean = torch.randn(1, 1, 1, 1000, 1000)
    noisy = net.q_sample(clean, torch.full((1,), n_diffusion_steps - 1, dtype=torch.long)).double()

    assert abs(float(noisy.mean())) <= N_STANDARD_ERRORS / n_draws**0.5
    assert abs(float(noisy.var()) - 1) <= N_STANDARD_ERRORS * (2 / (n_draws - 1)) ** 0.5
    correlation = torch.corrcoef(torch.stack([clean.flatten().double(), noisy.flatten()]))[0, 1]
    assert abs(float(correlation)) < MAX_LAST_STEP_SIGNAL_WEIGHT


@pytest.mark.parametrize("n_sampling_steps", [0, 201])
def test_ddim_sampler_rejects_invalid_number_of_steps(n_sampling_steps: int) -> None:
    """DDIMSampler should reject step counts outside 1..n_diffusion_steps."""
    net = build_oracle_diffusion_net(build_moving_blob_latent(n_steps=1), n_diffusion_steps=200)
    with pytest.raises(ValueError, match="n_sampling_steps"):
        DDIMSampler(net, n_sampling_steps=n_sampling_steps)


def test_denoiser_warns_once_when_context_time_differs() -> None:
    """DenoiserUNet should warn (once) when it resizes a context with a different time length."""
    denoiser = DenoiserUNet(latent_channels=1, condition_channels=4, hidden_channels=4, num_blocks=1)
    noisy = torch.randn(1, 1, 3, 4, 4)
    context = torch.randn(1, 4, 2, 4, 4)
    diffusion_step_index = torch.zeros(1, dtype=torch.long)

    messages: list[str] = []
    handler_id = logger.add(messages.append, level="WARNING", format="{message}")
    try:
        with torch.no_grad():
            denoiser(noisy, diffusion_step_index, context)
            denoiser(noisy, diffusion_step_index, context)
    finally:
        logger.remove(handler_id)

    resize_warnings = [m for m in messages if "conditioning context has 2 time steps" in m]
    assert len(resize_warnings) == 1


def test_diffusion_model_improves_loss_on_generated_latents() -> None:
    """Diffusion model should reduce noise-prediction loss on generated latents."""
    torch.manual_seed(7)
    batch_size = 8
    latent_channels = 1
    input_steps = 2
    forecast_steps = 3
    height = 4
    width = 4
    diffusion_net = _build_diffusion_net(latent_channels=latent_channels, hidden_channels=8, n_diffusion_steps=1)
    optimizer = torch.optim.Adam(diffusion_net.parameters(), lr=5e-3)

    input_latents = torch.randn(batch_size, latent_channels, input_steps, height, width)
    target_base = input_latents.mean(dim=2, keepdim=True)
    target_latents = target_base.repeat(1, 1, forecast_steps, 1, 1)
    target_latents = target_latents + 0.05 * torch.randn_like(target_latents)

    def compute_loss() -> torch.Tensor:
        diffusion_step_index = torch.randint(
            0, diffusion_net.n_diffusion_steps, (target_latents.shape[0],), device=target_latents.device
        )
        noise = torch.randn_like(target_latents)
        noised_target = diffusion_net.q_sample(target_latents, diffusion_step_index=diffusion_step_index, noise=noise)
        predicted_noise = diffusion_net(noised_target, diffusion_step_index, input_latents)
        return torch.nn.functional.mse_loss(predicted_noise, noise)

    torch.manual_seed(42)
    with torch.no_grad():
        initial_loss = compute_loss().item()

    for _ in range(80):
        optimizer.zero_grad(set_to_none=True)
        loss = compute_loss()
        loss.backward()
        optimizer.step()

    torch.manual_seed(42)
    with torch.no_grad():
        final_loss = compute_loss().item()

    assert final_loss < initial_loss
