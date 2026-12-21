import math
from collections.abc import Iterator
from pathlib import Path

import fiddle as fdl
import pytest
import torch
from loguru import logger

from mlcast.config import latent_diffusion_experiment
from mlcast.models.diffusion import (
    ConditionerNet,
    DDIMSampler,
    DenoiserUNet,
    DiffusionScheduler,
    LatentDiffusionNet,
)
from mlcast.models.diffusion.diagnostics import (
    build_analytic_gaussian_diffusion_net,
    build_moving_blob_latent,
    build_oracle_diffusion_net,
    measure_forward_process_statistics,
    plot_forward_process_statistics,
    plot_gaussian_sampling_statistics,
    plot_noised_fields,
    plot_reverse_chain_errors,
    predict_ddim_gaussian_sample_statistics,
    run_reverse_chain,
    run_reverse_chain_statistics,
    save_reverse_chain_animation,
)
from mlcast.models.diffusion.scheduler import extract_schedule_value


def _build_diffusion_net(
    latent_channels: int = 1, hidden_channels: int = 8, n_diffusion_steps: int = 4
) -> LatentDiffusionNet:
    conditioner = ConditionerNet(latent_channels=latent_channels, hidden_channels=hidden_channels, num_blocks=1)
    denoiser = DenoiserUNet(
        latent_channels=latent_channels,
        condition_channels=hidden_channels,
        hidden_channels=hidden_channels,
        num_blocks=1,
    )
    scheduler = DiffusionScheduler(n_diffusion_steps=n_diffusion_steps)
    return LatentDiffusionNet(conditioner=conditioner, denoiser=denoiser, scheduler=scheduler)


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


@pytest.mark.parametrize("n_sampling_steps", [None, 20])
def test_oracle_denoiser_recovers_clean_latent(plot_dir: Path | None, n_sampling_steps: int | None) -> None:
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
    net = build_oracle_diffusion_net(clean_latent, n_diffusion_steps=n_diffusion_steps)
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
        suffix = "all_steps" if n_sampling_steps is None else f"{n_sampling_steps}_steps"
        plot_reverse_chain_errors(chain, clean_latent).savefig(
            plot_dir / f"0.1.1_oracle_reverse_chain_errors_{suffix}.png"
        )
        save_reverse_chain_animation(chain, clean_latent, plot_dir / f"0.1.1_oracle_reverse_chain_{suffix}.gif")


def test_oracle_denoiser_with_fresh_noise_recovers_clean_latent() -> None:
    """Stochastic DDIM (eta = 1, ancestral DDPM) with a perfect denoiser must still end at the clean latent.

    With fresh noise each step the intermediate states no longer follow one fixed noise, but the
    predicted clean latent must stay exact and the chain must end at it.
    """
    torch.manual_seed(0)
    clean_latent = build_moving_blob_latent(n_steps=3, height=32, width=32)
    net = build_oracle_diffusion_net(clean_latent, n_diffusion_steps=200)
    input_latents = torch.randn(1, 1, 2, *clean_latent.shape[-2:])

    chain = run_reverse_chain(
        DDIMSampler(net, n_sampling_steps=50, eta=1.0), input_latents, output_shape=tuple(clean_latent.shape)
    )

    torch.testing.assert_close(chain.final_latent, clean_latent, atol=1e-4, rtol=0)
    for predicted_clean_latent in chain.predicted_clean_latents:
        torch.testing.assert_close(predicted_clean_latent, clean_latent, atol=1e-4, rtol=0)


# Gaussian data distribution for the analytic-denoiser tests (0.1.2). The std differs from 1 so that
# returning the starting noise unchanged cannot pass.
GAUSSIAN_MEAN = 0.5
GAUSSIAN_STD = 0.3
# 16 * 64 * 64 = 65536 independent samples: the standard error is about 0.001 for the mean and 0.001 for the std.
GAUSSIAN_SAMPLE_SHAPE = (16, 1, 1, 64, 64)


@pytest.fixture
def limited_torch_threads() -> Iterator[None]:
    """Limit PyTorch to at most 8 CPU threads for the duration of a test.

    The analytic-denoiser tests run up to 1000 small sampler steps. On machines with many cores, PyTorch's default
    thread count makes each step slower through thread overhead (about 40 times slower with 48 threads).
    """
    n_threads = torch.get_num_threads()
    torch.set_num_threads(min(n_threads, 8))
    yield
    torch.set_num_threads(n_threads)


@pytest.mark.parametrize("eta", [1.0, 0.0])
@pytest.mark.usefixtures("limited_torch_threads")
def test_analytic_gaussian_denoiser_samples_data_distribution(plot_dir: Path | None, eta: float) -> None:
    """With the optimal noise predictor for Gaussian data, sampling must reproduce that distribution (0.1.2).

    The data are i.i.d. ``N(mean, std**2)``, for which the noise predictor a perfectly trained network would learn
    is known in closed form (``AnalyticGaussianDenoiser``). It does not know which clean latent a noisy latent came
    from, so unlike the oracle test this checks that the sampler produces the right spread, both for ancestral
    sampling (``eta = 1``) and deterministic DDIM (``eta = 0``). With ``eta = 1`` and every diffusion step visited,
    the noisy latent along the chain must also follow the forward-process marginals
    ``N(sqrt(alpha_bar_k) * mean, alpha_bar_k * std**2 + 1 - alpha_bar_k)``.
    """
    torch.manual_seed(0)
    net = build_analytic_gaussian_diffusion_net(mean=GAUSSIAN_MEAN, std=GAUSSIAN_STD, n_diffusion_steps=1000)
    sampler = DDIMSampler(net, n_sampling_steps=None, eta=eta)

    statistics = run_reverse_chain_statistics(
        sampler, torch.zeros(GAUSSIAN_SAMPLE_SHAPE), output_shape=GAUSSIAN_SAMPLE_SHAPE
    )

    assert abs(float(statistics.final_latent.mean()) - GAUSSIAN_MEAN) < 0.01
    assert abs(float(statistics.final_latent.std()) - GAUSSIAN_STD) < 0.01
    if eta == 1.0:
        alpha_bar = net.alphas_cumprod.double()[statistics.steps]
        expected_means = torch.sqrt(alpha_bar) * GAUSSIAN_MEAN
        expected_stds = torch.sqrt(alpha_bar * GAUSSIAN_STD**2 + 1 - alpha_bar)
        torch.testing.assert_close(
            torch.tensor(statistics.means, dtype=torch.float64), expected_means, atol=0.01, rtol=0
        )
        torch.testing.assert_close(torch.tensor(statistics.stds, dtype=torch.float64), expected_stds, atol=0.01, rtol=0)

    if plot_dir is not None:
        plot_gaussian_sampling_statistics(statistics, net.alphas_cumprod, GAUSSIAN_MEAN, GAUSSIAN_STD).savefig(
            plot_dir / f"0.1.2_analytic_gaussian_sampling_eta_{eta:g}.png"
        )


@pytest.mark.parametrize(
    ("n_diffusion_steps", "n_sampling_steps", "eta"),
    [(1000, 50, 0.0), (1000, 50, 1.0), (1000, 10, 1.0), (200, None, 0.0), (100, None, 0.0)],
)
@pytest.mark.usefixtures("limited_torch_threads")
def test_ddim_gaussian_sample_statistics_match_exact_prediction(
    n_diffusion_steps: int, n_sampling_steps: int | None, eta: float
) -> None:
    """DDIM samples of Gaussian data must have the mean and std predicted exactly by the DDIM equations (0.1.2).

    With the analytic denoiser every DDIM step is an affine map plus Gaussian noise, so the sample mean and std
    follow in closed form (``predict_ddim_gaussian_sample_statistics``) for any schedule, number of sampling steps
    and ``eta``. Two effects of the algorithm itself, not of the implementation, are covered here: skipping
    diffusion steps shrinks the spread (std 0.27 instead of 0.3 for 50 of 1000 steps with ``eta = 0``), and short
    schedules, whose last step is not pure noise, bias the samples (mean 0.39 instead of 0.5 for 100 steps with
    ``eta = 0``; see 0.1.3).
    """
    torch.manual_seed(0)
    net = build_analytic_gaussian_diffusion_net(
        mean=GAUSSIAN_MEAN, std=GAUSSIAN_STD, n_diffusion_steps=n_diffusion_steps
    )
    sampler = DDIMSampler(net, n_sampling_steps=n_sampling_steps, eta=eta)

    with torch.no_grad():
        samples = sampler.sample(torch.zeros(GAUSSIAN_SAMPLE_SHAPE), GAUSSIAN_SAMPLE_SHAPE)
    expected_mean, expected_std = predict_ddim_gaussian_sample_statistics(sampler, GAUSSIAN_MEAN, GAUSSIAN_STD)

    assert abs(float(samples.mean()) - expected_mean) < 0.01
    assert abs(float(samples.std()) - expected_std) < 0.01


def _compute_expected_alphas_cumprod(n_diffusion_steps: int) -> torch.Tensor:
    """Compute alpha_bar for the default linear schedule in plain Python, independently of DiffusionScheduler."""
    beta_start, beta_end = 1e-4, 2e-2
    alpha_bar = 1.0
    values: list[float] = []
    for step in range(n_diffusion_steps):
        alpha_bar *= 1 - (beta_start + (beta_end - beta_start) * step / (n_diffusion_steps - 1))
        values.append(alpha_bar)
    return torch.tensor(values, dtype=torch.float64)


@pytest.mark.parametrize("n_diffusion_steps", [100, 1000])
def test_q_sample_applies_schedule_weights_at_every_step(n_diffusion_steps: int) -> None:
    """q_sample must weight signal and noise by sqrt(alpha_bar_k) and sqrt(1 - alpha_bar_k) at every step (0.1.3).

    Noising a latent of ones with zero noise returns the signal weight, and noising zeros with unit noise returns the
    noise weight. Each batch item uses a different step, so this also checks the per-sample schedule lookup, and
    catches an index shifted by one, which is too small to see in the random statistics below.
    """
    net = _build_diffusion_net(n_diffusion_steps=n_diffusion_steps)
    alpha_bar = _compute_expected_alphas_cumprod(n_diffusion_steps)
    step_index = torch.randperm(n_diffusion_steps)
    ones, zeros = torch.ones(n_diffusion_steps, 1, 1, 1, 1), torch.zeros(n_diffusion_steps, 1, 1, 1, 1)

    signal_weights = net.q_sample(ones, step_index, noise=zeros).flatten().double()
    noise_weights = net.q_sample(zeros, step_index, noise=ones).flatten().double()

    torch.testing.assert_close(signal_weights, torch.sqrt(alpha_bar)[step_index], atol=1e-5, rtol=0)
    torch.testing.assert_close(noise_weights, torch.sqrt(1 - alpha_bar)[step_index], atol=1e-5, rtol=0)


@pytest.mark.usefixtures("limited_torch_threads")
def test_q_sample_statistics_match_schedule(plot_dir: Path | None) -> None:
    """With its own random noise, q_sample must mix signal and noise in the scheduled proportions (0.1.3).

    For unit-variance data the total variance is 1 at every step whatever the schedule, so the signal and noise
    weights are measured separately. The total variance is only right if the noise that q_sample draws has unit
    variance and is independent of the data.
    """
    torch.manual_seed(0)
    nets = [_build_diffusion_net(n_diffusion_steps=n_diffusion_steps) for n_diffusion_steps in (100, 1000)]
    all_statistics = []
    for net in nets:
        steps = torch.linspace(0, net.n_diffusion_steps - 1, 21).round().long().tolist()
        statistics = measure_forward_process_statistics(net, steps)
        all_statistics.append(statistics)
        alpha_bar = _compute_expected_alphas_cumprod(net.n_diffusion_steps)[steps]
        # The standard errors for 262144 samples are at most 0.002 for the weights and 0.003 for the variance.
        assert statistics.signal_weights == pytest.approx(torch.sqrt(alpha_bar).tolist(), abs=0.01)
        assert statistics.noise_weights == pytest.approx(torch.sqrt(1 - alpha_bar).tolist(), abs=0.01)
        assert statistics.variances == pytest.approx([1.0] * len(steps), abs=0.015)

    if plot_dir is not None:
        plot_forward_process_statistics(all_statistics, [net.alphas_cumprod for net in nets]).savefig(
            plot_dir / "0.1.3_q_sample_statistics.png"
        )
        blob = build_moving_blob_latent(n_steps=1, height=32, width=32)
        plot_noised_fields(nets, (blob - blob.mean()) / blob.std()).savefig(plot_dir / "0.1.3_noised_fields.png")


def test_latent_diffusion_config_schedule_ends_in_pure_noise() -> None:
    """The configured schedule must leave almost no signal at the last step, where sampling starts from N(0, 1) (0.1.3).

    The DiffusionScheduler default of 100 steps does not satisfy this: its last step still has a signal weight of
    0.6, which biases the samples.
    """
    config = latent_diffusion_experiment.as_buildable()
    scheduler = fdl.build(config.stage2.pl_module.diffusion_net.scheduler)
    last_alpha_bar = float(scheduler.buffers(device=torch.device("cpu"))["alphas_cumprod"][-1])

    assert math.sqrt(last_alpha_bar) < 0.01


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
