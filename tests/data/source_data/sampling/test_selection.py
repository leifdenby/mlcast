"""Unit tests for the candidate-selection schemes and the selector registry."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
import pytest
from loguru import logger

from mlcast.data.source_data.sampling import ImportanceSelector, SamplingParameters, UniformSelector, get_selector
from mlcast.data.source_data.sampling.selection import SELECTOR_REGISTRY


def _dry_heavy_pool(n_dry: int = 900, n_wet: int = 100) -> pd.DataFrame:
    """Mostly-dry pool with a wet tail (mean 0.01 vs 20.0)."""
    mean = np.concatenate([np.full(n_dry, 0.01), np.full(n_wet, 20.0)])
    return pd.DataFrame({"t": np.arange(len(mean)), "x": 0, "y": 0, "mean": mean})


def test_importance_selection_reshapes_toward_extremes_and_is_reproducible() -> None:
    pool = _dry_heavy_pool()
    selector = ImportanceSelector()
    kept = selector.select(pool, np.random.default_rng(0))

    # a subset, each row at most once
    assert kept.ndim == 1 and len(kept) <= len(pool)
    assert len(np.unique(kept)) == len(kept)
    # wet rows are only 10% of the pool but dominate the kept set
    wet_frac_pool = (pool["mean"].to_numpy() > 1.0).mean()
    wet_frac_kept = (pool["mean"].to_numpy()[kept] > 1.0).mean()
    assert wet_frac_pool == pytest.approx(0.1)
    assert wet_frac_kept > 0.5
    # reproducible given the rng
    again = selector.select(pool, np.random.default_rng(0))
    assert np.array_equal(kept, again)


def test_importance_tuning_changes_how_much_is_kept() -> None:
    pool = _dry_heavy_pool()
    # a higher floor (q_min) keeps more of the dry majority
    low = ImportanceSelector(q_min=1e-4).select(pool, np.random.default_rng(1))
    high = ImportanceSelector(q_min=0.05).select(pool, np.random.default_rng(1))
    assert len(high) > len(low)


def test_importance_selector_requires_mean_column() -> None:
    pool = pd.DataFrame({"t": [0, 1], "x": [0, 0], "y": [0, 0]})
    with pytest.raises(ValueError, match="mean"):
        ImportanceSelector().select(pool, np.random.default_rng(0))


def test_importance_selector_can_weight_on_a_different_column() -> None:
    # 'mean' is flat (would keep ~all); we instead weight on 'sum', whose high
    # tail should dominate the kept set
    pool = pd.DataFrame(
        {
            "t": np.arange(1000),
            "x": 0,
            "y": 0,
            "mean": 0.0,
            "sum": np.concatenate([np.full(900, 1.0), np.full(100, 1000.0)]),
        }
    )
    kept = ImportanceSelector(column="sum", scale=1000.0).select(pool, np.random.default_rng(0))
    assert (pool["sum"].to_numpy()[kept] > 100).mean() > 0.5


def test_importance_selector_missing_chosen_column_raises() -> None:
    pool = pd.DataFrame({"t": [0, 1], "x": 0, "y": 0, "mean": [0.1, 0.2]})
    with pytest.raises(ValueError, match="frac_wet"):
        ImportanceSelector(column="frac_wet").select(pool, np.random.default_rng(0))


def test_uniform_selector_keep_fraction() -> None:
    pool = pd.DataFrame({"t": np.arange(1000), "x": 0, "y": 0})  # no mean column needed
    assert len(UniformSelector(keep_fraction=1.0).select(pool, np.random.default_rng(0))) == 1000
    half = UniformSelector(keep_fraction=0.5).select(pool, np.random.default_rng(0))
    assert 400 < len(half) < 600


def test_uniform_selector_rejects_bad_fraction() -> None:
    with pytest.raises(ValueError, match="keep_fraction"):
        UniformSelector(keep_fraction=1.5)


def test_registry_lookup_and_unknown() -> None:
    assert {"importance", "uniform"} <= set(SELECTOR_REGISTRY)
    selector = get_selector("importance", scale=2.0)
    assert isinstance(selector, ImportanceSelector) and selector.scale == 2.0
    assert isinstance(get_selector("uniform"), UniformSelector)
    with pytest.raises(ValueError, match="Unknown selector"):
        get_selector("does-not-exist")


# --- check_index: warn on reflectivity statistics in dBZ ---------------------------


def _params(**overrides: object) -> SamplingParameters:
    params = {
        "zarr_path": "dbz.zarr",
        "data_var": "dbz",
        "time_var": "time",
        "start_date": "2024-01-01",
        "end_date": "2024-12-31",
        "time_step_minutes": 10,
        "time_depth": 24,
        "width": 256,
        "height": 256,
        "step_t": 3,
        "step_x": 16,
        "step_y": 16,
        "max_nan": 10000,
        "wet_threshold": 7.0,
        "data_kind": "reflectivity",
        "units": "dBZ",
    }
    params.update(overrides)
    return SamplingParameters.model_validate(params)


@pytest.fixture
def warnings_logged() -> Iterator[list[str]]:
    """Messages loguru logs at WARNING or above while the test runs."""
    messages: list[str] = []
    sink_id = logger.add(lambda m: messages.append(m.record["message"]), level="WARNING")
    yield messages
    logger.remove(sink_id)


def test_importance_selector_warns_on_dbz_statistics(warnings_logged: list[str]) -> None:
    """A reflectivity index with native (dBZ) statistics, e.g. one built before schema v2."""
    ImportanceSelector().check_index(_params(schema_version=1))
    assert len(warnings_logged) == 1
    assert "dBZ" in warnings_logged[0] and "'mean'" in warnings_logged[0]


@pytest.mark.parametrize(
    "selector,params",
    [
        # rain-rate statistics of reflectivity data: what the selector is built for
        (
            ImportanceSelector(),
            _params(stat_units="mm/h", wet_threshold=0.1, zr_a=200.0, zr_b=1.6, zr_dbz_floor=0.0),
        ),
        # rain-rate data
        (ImportanceSelector(), _params(data_kind="rainrate", units="mm/h", wet_threshold=0.1)),
        # frac_wet is a fraction in [0, 1] whatever the units of the threshold
        (ImportanceSelector(column="frac_wet"), _params()),
        # no metadata (legacy CSV index)
        (ImportanceSelector(), None),
        # the uniform selector ignores the statistics
        (UniformSelector(keep_fraction=0.1), _params()),
    ],
)
def test_no_warning_when_statistics_suit_the_selector(
    warnings_logged: list[str], selector: ImportanceSelector | UniformSelector, params: SamplingParameters | None
) -> None:
    selector.check_index(params)
    assert warnings_logged == []


def test_importance_selector_without_saturation_uses_the_column_as_is() -> None:
    """`saturate=False`: w = q_min + mean_weight * s, kept with probability w / w.max."""
    s = np.linspace(0.0, 0.8, 2000)
    pool = pd.DataFrame({"t": np.arange(len(s)), "x": 0, "y": 0, "mean_saturated_rr_1": s})
    selector = ImportanceSelector(column="mean_saturated_rr_1", saturate=False, q_min=1e-4, mean_weight=0.1)
    kept = selector.select(pool, np.random.default_rng(3))
    w = 1e-4 + 0.1 * s
    expected = np.flatnonzero(np.random.default_rng(3).random(len(s)) < w / w.max())
    np.testing.assert_array_equal(kept, expected)
    # the default saturates again: a different draw for the same column
    again = ImportanceSelector(column="mean_saturated_rr_1").select(pool, np.random.default_rng(3))
    assert not np.array_equal(kept, again)
    # `scale` has no effect without saturation
    other_scale = ImportanceSelector(column="mean_saturated_rr_1", saturate=False, scale=7.0)
    np.testing.assert_array_equal(other_scale.select(pool, np.random.default_rng(3)), kept)
