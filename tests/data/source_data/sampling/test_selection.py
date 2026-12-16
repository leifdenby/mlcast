"""Unit tests for the candidate-selection schemes and the selector registry."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mlcast.data.source_data.sampling import ImportanceSelector, StridedSelector, UniformSelector, get_selector
from mlcast.data.source_data.sampling.selection import SELECTOR_REGISTRY, strided_positions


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
    assert {"importance", "uniform", "strided"} <= set(SELECTOR_REGISTRY)
    selector = get_selector("importance", scale=2.0)
    assert isinstance(selector, ImportanceSelector) and selector.scale == 2.0
    assert isinstance(get_selector("uniform"), UniformSelector)
    with pytest.raises(ValueError, match="Unknown selector"):
        get_selector("does-not-exist")


@pytest.mark.parametrize("n_total, n_windows", [(10, 3), (100, 100), (5, 20), (1, 1), (0, 4), (17521, 2000)])
def test_strided_positions_span_whole_range(n_total: int, n_windows: int) -> None:
    pos = strided_positions(n_total, n_windows)
    assert len(pos) == min(n_total, n_windows)
    assert np.all(np.diff(pos) > 0)
    if n_total:
        assert pos[0] == 0 and pos[-1] == n_total - 1


def test_strided_selector_spreads_over_the_pool_and_needs_no_randomness() -> None:
    pool = pd.DataFrame({"t": np.arange(1000), "x": 0, "y": 0})
    kept = StridedSelector(n_windows=10).select(pool, np.random.default_rng(0))
    assert np.array_equal(kept, strided_positions(1000, 10))
    # deterministic: a different rng picks the same windows
    assert np.array_equal(kept, StridedSelector(n_windows=10).select(pool, np.random.default_rng(1)))


def test_strided_selector_strides_the_base_selection() -> None:
    """With a base selector, the result is the base's kept rows, strided: the same windows
    as striding the base selection afterwards (what `val_diagnostics.py` does)."""
    pool = pd.DataFrame({"t": np.arange(5000), "x": 0, "y": 0})
    base_kept = UniformSelector(keep_fraction=0.1).select(pool, np.random.default_rng(42))
    kept = StridedSelector(n_windows=50, base=UniformSelector(keep_fraction=0.1)).select(
        pool, np.random.default_rng(42)
    )
    assert np.array_equal(kept, base_kept[strided_positions(len(base_kept), 50)])
    assert set(kept) <= set(base_kept)


def test_strided_selector_rejects_bad_n_windows() -> None:
    with pytest.raises(ValueError, match="n_windows"):
        StridedSelector(n_windows=0)
