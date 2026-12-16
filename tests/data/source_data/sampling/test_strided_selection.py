"""Unit tests for StridedSelector, the fixed, time-spread evaluation subset."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mlcast.data.source_data.sampling import StridedSelector, UniformSelector, get_selector
from mlcast.data.source_data.sampling.selection import strided_positions


def test_strided_selector_is_registered() -> None:
    selector = get_selector("strided", n_windows=5)
    assert isinstance(selector, StridedSelector) and selector.n_windows == 5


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
