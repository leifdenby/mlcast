"""Tests for the helpers in ``examples/scripts/verify_mmh.py``."""

import importlib.util
import math
from pathlib import Path

import numpy as np
import torch

from mlcast.data.normalization import DEFAULT_SCALING

_SCRIPTS = Path(__file__).parents[1] / "examples" / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


vm = _load("verify_mmh")


def test_dbz_to_mmh_marshall_palmer_floor_and_zeroing() -> None:
    s = DEFAULT_SCALING
    # 1 mm/h is 10 log10(a) dBZ for Z = a R^b
    one = 10.0 * math.log10(s.a)
    x = torch.tensor([s.dbz_floor, 0.0, one, one + 10.0 * s.b])
    rate = vm.dbz_to_mmh(x, s)
    assert rate[0] == 0.0  # at the floor
    assert rate[1] == 0.0  # 0 dBZ is about 0.037 mm/h, below 0.04
    torch.testing.assert_close(rate[2:], torch.tensor([1.0, 10.0]))


def test_pixel_stats_wet_fractions_and_dry_intensity() -> None:
    # one case, 2 lead times, 2 members, 1 x 4 pixels; the last pixel is masked out
    obs = torch.tensor([[[[0.0, 0.0, 1.0, 5.0]], [[0.0, 2.0, 0.0, 5.0]]]])
    fc = torch.zeros(1, 2, 2, 1, 4)
    fc[0, 0, :, 0, 0] = torch.tensor([0.0, 0.4])  # ensemble mean 0.2 on an obs-dry pixel
    fc[0, 0, :, 0, 2] = torch.tensor([1.0, 1.0])
    fc[0, 1, :, 0, :] = 3.0  # rains everywhere at the second lead time
    pers = obs[:, :1, None].expand(1, 2, 1, 1, 4)  # the frame at t0 (here the first obs frame)
    mask = torch.tensor([[[True, True, True, False]]])

    sums = vm.pixel_stats(fc, obs, pers, mask)
    np.testing.assert_array_equal(sums["n"], [3, 3])
    np.testing.assert_array_equal(sums["obs_wet"], [1, 1])
    np.testing.assert_array_equal(sums["fc_wet"], [2, 3])
    np.testing.assert_array_equal(sums["pers_wet"], [1, 1])
    np.testing.assert_array_equal(sums["n_obs_dry"], [2, 2])
    np.testing.assert_allclose(sums["fc_on_obs_dry"], [0.2, 6.0])

    stats = vm.finish_stats(sums)
    np.testing.assert_allclose(stats["wet_freq_fc_ensmean"], [2 / 3, 1.0])
    np.testing.assert_allclose(stats["dry_freq_obs"], [2 / 3, 2 / 3])
    np.testing.assert_allclose(stats["fc_ensmean_on_obs_dry_mm_h"], [0.1, 3.0])


def test_parse_args_defaults() -> None:
    args = vm.parse_args(["--config", "c.yaml", "--checkpoint", "m.ckpt", "--name", "m", "--out-dir", "o"])
    assert (args.ensemble_size, args.precision, args.seed, args.max_cases) == (10, "bf16", 0, None)
