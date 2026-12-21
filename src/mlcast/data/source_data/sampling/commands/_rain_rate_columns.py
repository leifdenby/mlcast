"""Optional rain-rate columns of a sampling index, shared by the CPU and GPU passes.

These columns are defined on the rain rate (mm/h), whatever units the other
statistics are in:

- the **wet fraction per rain-rate threshold**, ``frac_wet_<threshold>``: the
  share of the window's pixels with a rain rate at or above the threshold
  (out of all its pixels, NaN included, as ``frac_wet``);
- **IRENE's sampling statistic**, ``mean_saturated_rr_<scale>``: the window mean,
  over its valid (non-NaN) pixels of all frames, of ``1 - exp(-RR / scale)``, as
  IRENE's released sampler computes it (``nanmean`` of the per-pixel saturated
  rain rate).

For reflectivity data the chunk holds either rain rate (``--stat-units mm/h``,
converted on read) or dBZ (``--stat-units native``). A threshold is compared on
the chunk's own values: in dBZ the test ``R >= R0`` is ``dBZ >= 10 log10(a R0^b)``
(the Z-R relation is monotonic), so no conversion is needed for the wet
fractions; only the saturated mean of a dBZ chunk converts it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from mlcast.data.normalization import ReflectivityScaling

from ..sampling_index_spec import saturated_rr_column, wet_fraction_column


@dataclass(frozen=True)
class ThresholdTest:
    """``value >= threshold`` (or ``>`` if `strict`) on the chunk's own values, naming its column."""

    column: str
    threshold: float
    strict: bool = False


@dataclass(frozen=True)
class RainRateColumns:
    """Which rain-rate columns to compute, and how to read them off a chunk.

    Parameters
    ----------
    wet_fraction_thresholds : tuple of float
        Rain-rate thresholds (mm/h, > 0), one ``frac_wet_<threshold>`` column each.
    saturated_rr_scale : float or None
        Scale ``s`` (mm/h, > 0) of the ``mean_saturated_rr_<s>`` column; ``None`` for no column.
    dbz_zr : ReflectivityScaling or None
        Set when the chunk holds reflectivity in dBZ: the Z-R relation that maps
        the thresholds to dBZ and the chunk to rain rate for the saturated mean.
        ``None`` when the chunk already holds rain rate (mm/h).
    """

    wet_fraction_thresholds: tuple[float, ...] = ()
    saturated_rr_scale: float | None = None
    dbz_zr: ReflectivityScaling | None = None
    threshold_tests: tuple[ThresholdTest, ...] = field(init=False)

    def __post_init__(self) -> None:
        if self.saturated_rr_scale is not None and self.saturated_rr_scale <= 0:
            raise ValueError(f"the saturated rain-rate scale must be positive, got {self.saturated_rr_scale}")
        tests = []
        for thr in self.wet_fraction_thresholds:
            if thr <= 0:
                raise ValueError(f"wet-fraction thresholds must be positive rain rates, got {thr}")
            name = wet_fraction_column(thr)
            if self.dbz_zr is None:
                tests.append(ThresholdTest(name, float(thr)))
                continue
            zr = self.dbz_zr
            thr_dbz = 10 * math.log10(zr.a) + 10 * zr.b * math.log10(thr)
            # At or below the floor every value converts to 0 mm/h, so R >= thr > 0
            # needs dBZ > floor; above it, R >= thr is dBZ >= thr_dbz.
            if thr_dbz <= zr.dbz_floor:
                tests.append(ThresholdTest(name, zr.dbz_floor, strict=True))
            else:
                tests.append(ThresholdTest(name, thr_dbz))
        # Bypass the frozen dataclass's __setattr__ for a field derived in __post_init__.
        object.__setattr__(self, "threshold_tests", tuple(tests))

    @property
    def saturated_column(self) -> str | None:
        """Name of the saturated-mean column, or ``None``."""
        return None if self.saturated_rr_scale is None else saturated_rr_column(self.saturated_rr_scale)

    @property
    def columns(self) -> tuple[str, ...]:
        """Output column names, in the order of ``SamplingParameters.extra_columns``."""
        sat = self.saturated_column
        return tuple(t.column for t in self.threshold_tests) + ((sat,) if sat is not None else ())

    def saturated(self, chunk: np.ndarray, nan_mask: np.ndarray) -> np.ndarray:
        """Per-pixel ``1 - exp(-RR / s)`` of a zero-filled numpy `chunk`, 0 at `nan_mask`."""
        rr = chunk if self.dbz_zr is None else self.dbz_zr.reflectivity_to_rainfall_rate(chunk.copy())
        sat = -np.expm1(-rr / np.float32(self.saturated_rr_scale))
        sat[nan_mask] = 0.0
        return sat
