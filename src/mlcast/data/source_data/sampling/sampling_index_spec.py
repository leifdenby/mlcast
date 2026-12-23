"""Canonical contract for a sampling index.

A "sampling index" is the parquet file written by ``mlcast build-sampling-index``:
one row per surviving datacube candidate (its corner ``t, x, y`` plus its
*sample stats*), and schema-level JSON metadata carrying the *sampling
parameters*. Both halves of that contract live here:

- ``SAMPLING_INDEX_SCHEMA`` — the column layout, which the selector writes from.
- ``SamplingParameters`` — a pydantic model of the sampling parameters, with
  field- and cross-field validation. Consumers read it via
  :func:`read_sampling_parameters` instead of re-parsing a filename.

:func:`validate_sampling_index` checks an arbitrary file against both.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import (
    BaseModel,
    ConfigDict,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    model_validator,
)

# v2 added `stat_units` and the Z-R constants (`zr_a`, `zr_b`, `zr_dbz_floor`);
# a v1 index has none of them and its statistics are in the data's own units
# (dBZ for reflectivity, mm/h for rain rate).
# v3 added `wet_fraction_thresholds` and `saturated_rr_scale`, which name the
# optional `frac_wet_<threshold>` and `mean_saturated_rr_<scale>` columns; an
# index before v3 has neither.
# v4 added `zr_dbz_ceiling`; the statistics of an index before v4 are not clipped.
SCHEMA_VERSION = 4
# On-disk key of the sampling parameters in the parquet schema metadata. The
# value predates the "sampling index" naming and is kept so that indexes built
# before the rename stay readable.
SAMPLING_PARAMETERS_KEY = b"mlcast.stats"

#: Single source of truth for the column layout of a sampling index.
SAMPLING_INDEX_SCHEMA: pa.Schema = pa.schema(
    [
        ("t", pa.int32()),
        ("x", pa.int32()),
        ("y", pa.int32()),
        ("nan_count", pa.int32()),
        ("sum", pa.float32()),
        ("mean", pa.float32()),
        ("frac_wet", pa.float32()),
    ]
)

#: Column names in canonical order, derived from SAMPLING_INDEX_SCHEMA.
SAMPLING_INDEX_COLUMNS: tuple[str, ...] = tuple(SAMPLING_INDEX_SCHEMA.names)


def _number_label(value: float) -> str:
    """Spell a positive number for a column name without dots: 0.1 -> ``0p1``, 30 -> ``30``."""
    return f"{value:g}".replace(".", "p")


def wet_fraction_column(threshold: float) -> str:
    """Column name of the wet fraction at a rain-rate threshold (mm/h).

    Examples
    --------
    >>> wet_fraction_column(0.1), wet_fraction_column(30.0)
    ('frac_wet_0p1', 'frac_wet_30')
    """
    return f"frac_wet_{_number_label(threshold)}"


def saturated_rr_column(scale: float) -> str:
    """Column name of the window mean of ``1 - exp(-RR / scale)`` (scale in mm/h).

    Examples
    --------
    >>> saturated_rr_column(1.0), saturated_rr_column(0.5)
    ('mean_saturated_rr_1', 'mean_saturated_rr_0p5')
    """
    return f"mean_saturated_rr_{_number_label(scale)}"


class SamplingParameters(BaseModel):
    """Sampling parameters carried in a sampling index's schema metadata.

    Field names match the JSON keys stored under ``mlcast.stats``. Build from
    a raw dict with ``SamplingParameters.model_validate(payload)`` (unknown keys are
    ignored); serialise with ``model_dump(mode="json")``. Constraints are
    declared on the field types; the only imperative rules are cross-field.
    """

    model_config = ConfigDict(frozen=True)

    zarr_path: str
    data_var: str
    time_var: str
    start_date: datetime
    end_date: datetime
    time_step_minutes: PositiveInt
    time_depth: PositiveInt
    width: PositiveInt
    height: PositiveInt
    step_t: PositiveInt
    step_x: PositiveInt
    step_y: PositiveInt
    max_nan: NonNegativeInt
    wet_threshold: NonNegativeFloat
    data_kind: Literal["rainrate", "reflectivity"]
    units: str | None = None
    # Units the `sum`, `mean` and `frac_wet` statistics were taken in (and so of
    # `wet_threshold`). For reflectivity data, "mm/h" means it was converted to
    # rain rate with the Marshall-Palmer constants below first. If the key is
    # absent (an index written before schema v2), `_fill_stat_units` sets it to
    # the data's own units, so the default here is never used as is.
    stat_units: Literal["mm/h", "dBZ"] = "mm/h"
    zr_a: PositiveFloat | None = None
    zr_b: PositiveFloat | None = None
    zr_dbz_floor: float | None = None
    # Reflectivity above this was clipped to it before every statistic, in either
    # `stat_units`; None if nothing was clipped (rain-rate data, or an index before v4).
    zr_dbz_ceiling: float | None = None
    # Wet fraction per rain-rate threshold: one `frac_wet_<threshold>` column per
    # entry, the share of the window's pixels with a rain rate at or above the
    # threshold (mm/h; for reflectivity data via the Z-R constants above).
    wet_fraction_thresholds: tuple[PositiveFloat, ...] = ()
    # IRENE's sampling statistic: the `mean_saturated_rr_<scale>` column holds the
    # window mean of 1 - exp(-RR / scale) over its valid pixels (scale in mm/h);
    # None if the index has no such column.
    saturated_rr_scale: PositiveFloat | None = None
    schema_version: int = SCHEMA_VERSION

    @property
    def total_px(self) -> int:
        """Number of pixels in one datacube (time_depth * width * height)."""
        return self.time_depth * self.width * self.height

    @property
    def extra_columns(self) -> tuple[str, ...]:
        """Names of the optional float32 columns this index carries, in on-disk order."""
        names = tuple(wet_fraction_column(thr) for thr in self.wet_fraction_thresholds)
        if self.saturated_rr_scale is not None:
            names += (saturated_rr_column(self.saturated_rr_scale),)
        return names

    @property
    def has_reflectivity_stats(self) -> bool:
        """True if ``sum``/``mean`` average reflectivity (dBZ), where no rain is not 0."""
        return self.stat_units == "dBZ"

    @model_validator(mode="before")
    @classmethod
    def _fill_stat_units(cls, data: Any) -> Any:
        """Without `stat_units` (schema v1), the statistics are in the data's own units."""
        if isinstance(data, dict) and "stat_units" not in data:
            return {**data, "stat_units": "dBZ" if data.get("data_kind") == "reflectivity" else "mm/h"}
        return data

    @model_validator(mode="after")
    def _check_cross_field(self) -> SamplingParameters:
        if self.max_nan > self.total_px:
            raise ValueError(f"max_nan ({self.max_nan}) exceeds datacube size ({self.total_px})")
        if self.start_date > self.end_date:
            raise ValueError(f"start_date ({self.start_date}) is after end_date ({self.end_date})")
        zr = (self.zr_a, self.zr_b, self.zr_dbz_floor)
        if self.stat_units == "mm/h" and self.data_kind == "reflectivity" and None in zr:
            raise ValueError("stat_units 'mm/h' on reflectivity data needs the Z-R constants zr_a, zr_b, zr_dbz_floor")
        if self.data_kind == "rainrate" and self.stat_units != "mm/h":
            raise ValueError(f"rain-rate data has statistics in mm/h, not {self.stat_units!r}")
        if self.data_kind == "rainrate" and zr != (None, None, None):
            raise ValueError("the Z-R constants zr_a, zr_b, zr_dbz_floor are only for reflectivity data")
        if self.data_kind == "rainrate" and self.zr_dbz_ceiling is not None:
            raise ValueError("zr_dbz_ceiling is only for reflectivity data")
        rain_rate_columns = bool(self.wet_fraction_thresholds) or self.saturated_rr_scale is not None
        if rain_rate_columns and self.data_kind == "reflectivity" and None in zr:
            raise ValueError(
                "rain-rate columns (wet_fraction_thresholds, saturated_rr_scale) on reflectivity data need "
                "the Z-R constants zr_a, zr_b, zr_dbz_floor"
            )
        names = [wet_fraction_column(thr) for thr in self.wet_fraction_thresholds]
        if len(set(names)) != len(names):
            raise ValueError(f"wet_fraction_thresholds give duplicate column names: {names}")
        return self


def build_schema(metadata: SamplingParameters) -> pa.Schema:
    """Return SAMPLING_INDEX_SCHEMA, plus this file's optional columns, with its metadata attached.

    The optional float32 columns (``metadata.extra_columns``: the wet fraction per
    rain-rate threshold and the saturated rain-rate mean) follow the canonical
    ones. This is what ``build-sampling-index`` hands to its ``ParquetWriter``
    so the column layout and the metadata payload come from one place.
    """
    payload = metadata.model_dump(mode="json")
    encoded = {SAMPLING_PARAMETERS_KEY: json.dumps(payload, sort_keys=True).encode()}
    schema = SAMPLING_INDEX_SCHEMA
    for name in metadata.extra_columns:
        schema = schema.append(pa.field(name, pa.float32()))
    return schema.with_metadata(encoded)


def read_sampling_parameters(path: str) -> SamplingParameters:
    """Load and validate the ``mlcast.stats`` metadata from a parquet file.

    Raises
    ------
    KeyError
        If the file carries no ``mlcast.stats`` metadata key.
    pydantic.ValidationError
        If the payload is malformed or violates a constraint.
    """
    schema = pq.read_schema(path)
    if schema.metadata is None or SAMPLING_PARAMETERS_KEY not in schema.metadata:
        raise KeyError(
            f"{path}: no 'mlcast.stats' metadata found in parquet schema. "
            f"Not a sampling index built by `mlcast build-sampling-index`?"
        )
    payload = json.loads(schema.metadata[SAMPLING_PARAMETERS_KEY].decode())
    return SamplingParameters.model_validate(payload)


class ValidationReport(BaseModel):
    """Result of validating a sampling index."""

    path: str
    errors: list[str] = []
    warnings: list[str] = []

    @property
    def ok(self) -> bool:
        return not self.errors


def validate_sampling_index(path: str, *, check_data: bool = True) -> ValidationReport:
    """Validate a sampling index against the canonical contract.

    Always checks the column schema (names + Arrow dtypes) and the metadata
    payload. When ``check_data`` is true, additionally reads the columns and
    asserts per-row value invariants. Returns a :class:`ValidationReport`;
    never raises for contract violations (only for unreadable files).
    """
    report = ValidationReport(path=path)

    # --- Metadata (ValidationError is a ValueError subclass) ------------------
    meta: SamplingParameters | None = None
    try:
        meta = read_sampling_parameters(path)
    except KeyError as e:
        report.errors.append(str(e))
    except ValueError as e:
        report.errors.append(f"metadata: {e}")

    if meta is not None and meta.schema_version != SCHEMA_VERSION:
        report.warnings.append(f"schema_version {meta.schema_version} != current {SCHEMA_VERSION}")

    # --- Column schema --------------------------------------------------------
    schema = pq.read_schema(path)
    actual = dict(zip(schema.names, schema.types, strict=True))
    missing = [c for c in SAMPLING_INDEX_SCHEMA.names if c not in actual]
    if missing:
        report.errors.append(f"missing columns: {missing}")
    for name in SAMPLING_INDEX_SCHEMA.names:
        expected = SAMPLING_INDEX_SCHEMA.field(name).type
        if name in actual and actual[name] != expected:
            report.errors.append(f"column {name!r} has dtype {actual[name]}, expected {expected}")

    extra = list(meta.extra_columns) if meta is not None else []
    missing_extra = [c for c in extra if c not in actual]
    if missing_extra:
        report.errors.append(f"missing columns named in the metadata: {missing_extra}")
    for name in extra:
        if name in actual and actual[name] != pa.float32():
            report.errors.append(f"column {name!r} has dtype {actual[name]}, expected float")

    if not check_data or missing:
        return report

    # --- Per-row value sanity (full read) ------------------------------------
    table = pq.read_table(path, columns=list(SAMPLING_INDEX_SCHEMA.names))
    if table.num_rows == 0:
        report.warnings.append("file has zero rows")
        return report
    cols = {name: table.column(name).to_numpy() for name in SAMPLING_INDEX_SCHEMA.names}

    for name in ("t", "x", "y", "nan_count"):
        if (cols[name] < 0).any():
            report.errors.append(f"column {name!r} has negative values")

    nan_count = cols["nan_count"]
    if meta is not None:
        if (nan_count > meta.total_px).any():
            report.errors.append(f"nan_count exceeds datacube size {meta.total_px} for some rows")
        if (nan_count > meta.max_nan).any():
            report.errors.append(
                f"nan_count exceeds metadata max_nan ({meta.max_nan}) for some rows "
                f"(build-sampling-index applies this as a hard filter)"
            )

    frac_wet = cols["frac_wet"]
    if (~((frac_wet >= 0.0) & (frac_wet <= 1.0))).any():
        report.errors.append("frac_wet has values outside [0, 1]")
    for name in ("sum", "mean", "frac_wet"):
        if np.isinf(cols[name]).any():
            report.errors.append(f"column {name!r} contains +/-inf")

    # Wet fractions and the saturated mean are shares in [0, 1] (a window without
    # any valid pixel has a NaN saturated mean, as it has a NaN `mean`).
    present_extra = [c for c in extra if c in actual]
    if present_extra:
        extra_table = pq.read_table(path, columns=present_extra)
        for name in present_extra:
            values = extra_table.column(name).to_numpy()
            if (~((values >= 0.0) & (values <= 1.0)) & ~np.isnan(values)).any():
                report.errors.append(f"column {name!r} has values outside [0, 1]")

    return report
