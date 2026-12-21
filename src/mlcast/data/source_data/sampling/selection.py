"""Pluggable candidate selectors for the sampling-index dataset.

A :class:`CandidateSelector` is a keep/discard rule over the candidate pool
(the rows of a sampling index). It is applied **once, at dataset init**, and
the kept subset is reused for the whole training: candidates are not re-drawn
every epoch, so the dataset length is fixed and the val/test sets are stable.

Add a scheme by subclassing :class:`CandidateSelector`, decorating it with
``@register_selector("name")``, and implementing
:meth:`CandidateSelector.select`; it is then available via
:func:`get_selector` (e.g. from a config).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from loguru import logger

from .sampling_index_spec import SamplingParameters


class CandidateSelector(ABC):
    """Selects a subset of candidate rows via a per-row keep/discard decision."""

    @abstractmethod
    def select(self, candidates: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
        """Return the positions of the kept rows (each selected at most once)."""

    @property
    def columns(self) -> tuple[str, ...]:
        """Sampling-index statistic columns :meth:`select` reads (besides ``t, x, y``)."""
        return ()

    def check_index(self, params: SamplingParameters | None) -> None:
        """Check that this selector suits an index with these sampling parameters.

        Called by the dataset before :meth:`select`, with the index's metadata
        (``None`` for an index without any, e.g. a legacy CSV). The default
        accepts everything; subclasses log a warning for a mismatch.
        """
        return None


SELECTOR_REGISTRY: dict[str, type[CandidateSelector]] = {}


def register_selector(name: str):
    """Class decorator registering a :class:`CandidateSelector` subclass under ``name``."""

    def decorator(cls: type[CandidateSelector]) -> type[CandidateSelector]:
        SELECTOR_REGISTRY[name] = cls
        cls.selector_name = name
        return cls

    return decorator


@register_selector("uniform")
class UniformSelector(CandidateSelector):
    """Keep each candidate with a fixed probability, independent of its stats.

    Parameters
    ----------
    keep_fraction : float
        Per-row keep probability in ``[0, 1]``. ``1.0`` (default) keeps the
        whole pool; smaller values take a random uniform subsample.
    """

    def __init__(self, keep_fraction: float = 1.0) -> None:
        if not 0.0 <= keep_fraction <= 1.0:
            raise ValueError(f"keep_fraction must be in [0, 1], got {keep_fraction}")
        self.keep_fraction = keep_fraction

    def select(self, candidates: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
        if self.keep_fraction >= 1.0:
            return np.arange(len(candidates))
        return np.flatnonzero(rng.random(len(candidates)) < self.keep_fraction)


@register_selector("importance")
class ImportanceSelector(CandidateSelector):
    """Keep each candidate with probability ``w / w.max()``, where the weight
    ``w = q_min + mean_weight * (1 - exp(-s / scale))`` rises with a per-row
    statistic ``s`` (the ``column``). High-statistic datacubes are kept
    preferentially and common ones thinned out, without duplication. Needs the
    chosen ``column`` (a legacy CSV index has none).

    With ``saturate=False`` the column is used as it is, ``w = q_min +
    mean_weight * s``, for a statistic that is already saturated per pixel.
    ``ImportanceSelector(column="mean_saturated_rr_1", saturate=False,
    q_min=1e-4, mean_weight=0.1)`` gives the weights of IRENE's released
    sampler, ``q_min + m * nanmean(1 - exp(-RR / 1 mm/h))`` (the
    ``mean_saturated_rr_1`` column of ``build-sampling-index``), while the
    default saturates the cube's mean rain rate instead, as IRENE's paper
    describes it. IRENE keeps a cube with probability ``min(1, w)``; this
    selector divides by the largest weight instead, which with these settings
    is at most ``q_min + mean_weight`` (about 0.1), so it keeps about 10x more
    windows than IRENE's sampler, with the same relative mix.

    Parameters
    ----------
    column : str
        The sampling-index column to weight on, e.g. ``"mean"`` (default),
        ``"sum"``, or ``"frac_wet"``.
    q_min : float
        Floor weight on every candidate, keeping some low-statistic windows.
    scale : float
        Saturation scale of ``1 - exp(-s / scale)``; set it on the order of the
        column's typical magnitude (``mean``/``frac_wet`` ~ O(1); ``sum`` large).
    mean_weight : float
        Weight given to the statistic; relative to ``q_min`` it sets how hard
        low-statistic windows are thinned versus high ones.
    saturate : bool
        If ``True`` (default), weight on ``1 - exp(-s / scale)``; if ``False``,
        on the column as it is (``scale`` is then unused), e.g. a column that is
        saturated per pixel such as ``mean_saturated_rr_1``.
    """

    def __init__(
        self,
        column: str = "mean",
        q_min: float = 1e-4,
        scale: float = 1.0,
        mean_weight: float = 0.1,
        saturate: bool = True,
    ) -> None:
        if scale <= 0:
            raise ValueError(f"scale must be positive, got {scale}")
        if q_min < 0 or mean_weight < 0:
            raise ValueError(f"q_min and mean_weight must be non-negative, got {q_min}, {mean_weight}")
        self.column = column
        self.q_min = q_min
        self.scale = scale
        self.mean_weight = mean_weight
        self.saturate = saturate

    @property
    def columns(self) -> tuple[str, ...]:
        """The weighted column, which the dataset loads from the index."""
        return (self.column,)

    def check_index(self, params: SamplingParameters | None) -> None:
        """Warn if the weighted column averages reflectivity in dBZ.

        The weight assumes a statistic that is 0 for no rain (mm/h). A ``mean``
        or ``sum`` in dBZ is negative for dry and light-rain windows (no echo is
        often stored far below 0, e.g. -32 dBZ at DMI), so those windows get
        weights at or below ``q_min`` and are almost never kept. An index
        without a ``stat_units`` entry (schema v1) counts as dBZ.
        """
        if params is None or not params.has_reflectivity_stats or self.column not in ("mean", "sum"):
            return
        logger.warning(
            f"ImportanceSelector weights on {self.column!r}, but this index holds reflectivity "
            f"statistics in {params.stat_units_label} (stat_units={params.stat_units!r}, schema "
            f"v{params.schema_version}). The weight assumes 0 means no rain, so windows with a "
            f"negative {self.column!r} (dry and light rain) are kept with probability about "
            f"q_min / w.max. Rebuild the index with `mlcast build-sampling-index` "
            f"(statistics in mm/h by default for reflectivity)."
        )

    def select(self, candidates: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
        if self.column not in candidates.columns:
            raise ValueError(
                f"ImportanceSelector needs the {self.column!r} statistic column, absent from this "
                f"index (columns: {list(candidates.columns)}); a legacy CSV index carries only "
                f"(t, x, y), so use it without a selector (selector=None)."
            )
        # floor weight + a (saturating) response to the statistic; NaNs floored to q_min
        stat = np.nan_to_num(candidates[self.column].to_numpy(dtype=float), nan=0.0)
        response = 1.0 - np.exp(-stat / self.scale) if self.saturate else stat
        weights = self.q_min + self.mean_weight * response
        w_max = weights.max(initial=0.0)
        probs = weights / w_max if w_max > 0 else np.zeros_like(weights)
        return np.flatnonzero(rng.random(len(candidates)) < probs)


def get_selector(name: str, **kwargs) -> CandidateSelector:
    """Construct a registered selector by name, e.g. ``get_selector("importance", scale=2.0)``."""
    try:
        cls = SELECTOR_REGISTRY[name]
    except KeyError:
        raise ValueError(f"Unknown selector {name!r}; available: {sorted(SELECTOR_REGISTRY)}") from None
    return cls(**kwargs)
