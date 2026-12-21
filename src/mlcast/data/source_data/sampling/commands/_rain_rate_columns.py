"""Optional rain-rate columns of a sampling index, shared by the CPU and GPU passes.

These columns are defined on the rain rate (mm/h), whatever units the other
statistics are in:

- the **wet fraction per rain-rate threshold**, ``frac_wet_<threshold>``: the
  share of the window's pixels with a rain rate at or above the threshold
  (out of all its pixels, NaN included, as ``frac_wet``).

For reflectivity data the chunk holds either rain rate (``--stat-units mm/h``,
converted on read) or dBZ (``--stat-units native``). A threshold is compared on
the chunk's own values: in dBZ the test ``R >= R0`` is ``dBZ >= 10 log10(a R0^b)``
(the Z-R relation is monotonic), so no conversion is needed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from mlcast.data.normalization import ReflectivityScaling

from ..sampling_index_spec import wet_fraction_column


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
    dbz_zr : ReflectivityScaling or None
        Set when the chunk holds reflectivity in dBZ: the Z-R relation that maps
        the thresholds to dBZ. ``None`` when the chunk already holds rain rate
        (mm/h).
    """

    wet_fraction_thresholds: tuple[float, ...] = ()
    dbz_zr: ReflectivityScaling | None = None
    threshold_tests: tuple[ThresholdTest, ...] = field(init=False)

    def __post_init__(self) -> None:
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
    def columns(self) -> tuple[str, ...]:
        """Output column names, in the order of ``SamplingParameters.extra_columns``."""
        return tuple(t.column for t in self.threshold_tests)
