"""Tests for the sampling-index contract: schema, metadata, validation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError

from mlcast.data.source_data.sampling.sampling_index_spec import (
    SAMPLING_INDEX_SCHEMA,
    SAMPLING_PARAMETERS_KEY,
    SCHEMA_VERSION,
    SamplingParameters,
    build_schema,
    read_sampling_parameters,
    saturated_rr_column,
    validate_sampling_index,
    wet_fraction_column,
)


def _good_params(**overrides):
    params = {
        "zarr_path": "/data/it-dpc.zarr",
        "data_var": "RR",
        "time_var": "time",
        "start_date": "2020-01-01T00:00:00",
        "end_date": "2020-12-31T00:00:00",
        "time_step_minutes": 5,
        "time_depth": 24,
        "width": 256,
        "height": 256,
        "step_t": 3,
        "step_x": 16,
        "step_y": 16,
        "max_nan": 10000,
        "wet_threshold": 0.1,
        "data_kind": "rainrate",
        "units": "mm/h",
    }
    params.update(overrides)
    return params


def _write_parquet(path, metadata: SamplingParameters, rows: dict):
    schema = build_schema(metadata)
    batch = pa.record_batch([pa.array(rows[c]) for c in schema.names], schema=schema)
    with pq.ParquetWriter(path, schema, compression="zstd") as w:
        w.write_batch(batch)


def _good_rows(meta: SamplingParameters, n: int = 5):
    total = meta.total_px
    # All nan_count <= max_nan (the hard filter) and < total_px, so every
    # window has valid pixels and a finite mean — what build-sampling-index emits.
    nan_count = np.array([0, 1, 100, meta.max_nan // 2, meta.max_nan], dtype=np.int32)[:n]
    valid = total - nan_count
    mean = np.where(valid > 0, 0.5, np.nan).astype(np.float32)
    return {
        "t": (np.arange(n, dtype=np.int32) * meta.step_t),
        "x": (np.arange(n, dtype=np.int32) * meta.step_x),
        "y": (np.arange(n, dtype=np.int32) * meta.step_y),
        "nan_count": nan_count,
        "sum": (mean * valid).astype(np.float32),
        "mean": mean,
        "frac_wet": np.full(n, 0.3, dtype=np.float32),
    }


# --- SamplingParameters model ------------------------------------------------------


def test_metadata_roundtrip():
    meta = SamplingParameters.model_validate(_good_params())
    assert meta.total_px == 24 * 256 * 256
    assert meta.schema_version == SCHEMA_VERSION
    again = SamplingParameters.model_validate(meta.model_dump(mode="json"))
    assert again == meta


def test_metadata_ignores_unknown_keys():
    meta = SamplingParameters.model_validate(_good_params(some_future_field=123))
    assert not hasattr(meta, "some_future_field")


@pytest.mark.parametrize(
    "override",
    [
        {"time_depth": 0},
        {"width": -1},
        {"max_nan": -5},
        {"data_kind": "snowfall"},
        {"wet_threshold": -0.1},
        {"start_date": "2021-01-01T00:00:00", "end_date": "2020-01-01T00:00:00"},
        {"max_nan": 24 * 256 * 256 + 1},
    ],
)
def test_metadata_rejects_bad_values(override):
    with pytest.raises(ValidationError):
        SamplingParameters.model_validate(_good_params(**override))


def test_metadata_missing_required_key():
    params = _good_params()
    del params["data_kind"]
    with pytest.raises(ValidationError):
        SamplingParameters.model_validate(params)


@pytest.mark.parametrize(
    "data_kind,units,expected",
    [("reflectivity", "dBZ", "dBZ"), ("rainrate", "kg m-2 h-1", "mm/h")],
)
def test_metadata_without_stat_units_uses_the_datas_own(data_kind: str, units: str, expected: str) -> None:
    """A schema-v1 index (no `stat_units`) holds statistics in the data's own units."""
    meta = SamplingParameters.model_validate(_good_params(data_kind=data_kind, units=units, schema_version=1))
    assert meta.stat_units == expected
    assert meta.has_reflectivity_stats == (expected == "dBZ")


def test_metadata_rain_rate_stats_roundtrip_with_zr_constants() -> None:
    meta = SamplingParameters.model_validate(
        _good_params(data_kind="reflectivity", units="dBZ", stat_units="mm/h", zr_a=200.0, zr_b=1.6, zr_dbz_floor=0.0)
    )
    assert not meta.has_reflectivity_stats
    assert meta.stat_units == "mm/h"
    assert SamplingParameters.model_validate(meta.model_dump(mode="json")) == meta


@pytest.mark.parametrize(
    "override",
    [
        # mm/h statistics of reflectivity need the Z-R constants they were computed with
        {"data_kind": "reflectivity", "stat_units": "mm/h"},
        {"data_kind": "reflectivity", "stat_units": "mm/h", "zr_a": 200.0, "zr_b": 1.6},
        # rain-rate data is never converted
        {"data_kind": "rainrate", "stat_units": "mm/h", "zr_a": 200.0, "zr_b": 1.6, "zr_dbz_floor": 0.0},
        {"data_kind": "rainrate", "stat_units": "mm/h", "zr_dbz_ceiling": 60.0},
        {"data_kind": "rainrate", "stat_units": "dBZ"},
        {"stat_units": "native"},
        {"data_kind": "reflectivity", "stat_units": "mm/h", "zr_a": -1.0, "zr_b": 1.6, "zr_dbz_floor": 0.0},
    ],
)
def test_metadata_rejects_inconsistent_stat_units(override: dict) -> None:
    with pytest.raises(ValidationError):
        SamplingParameters.model_validate(_good_params(**override))


def _reflectivity_params(**overrides) -> dict:
    """Parameters of a DMI-like reflectivity index with mm/h statistics."""
    params = dict(data_kind="reflectivity", units="dBZ", stat_units="mm/h", zr_a=200.0, zr_b=1.6, zr_dbz_floor=0.0)
    params.update(overrides)
    return _good_params(**params)


def test_column_names_spell_numbers_without_dots() -> None:
    assert [wet_fraction_column(x) for x in (0.1, 0.3, 1, 3.0, 10, 30)] == [
        "frac_wet_0p1",
        "frac_wet_0p3",
        "frac_wet_1",
        "frac_wet_3",
        "frac_wet_10",
        "frac_wet_30",
    ]
    assert saturated_rr_column(1.0) == "mean_saturated_rr_1"
    assert saturated_rr_column(0.25) == "mean_saturated_rr_0p25"


def test_metadata_rain_rate_columns_roundtrip_and_schema() -> None:
    """Thresholds and saturation scale are recorded and name float32 columns after the canonical ones."""
    meta = SamplingParameters.model_validate(
        _reflectivity_params(wet_fraction_thresholds=[0.1, 1.0, 30.0], saturated_rr_scale=1.0)
    )
    assert meta.schema_version == SCHEMA_VERSION == 4
    assert meta.wet_fraction_thresholds == (0.1, 1.0, 30.0)
    assert meta.extra_columns == ("frac_wet_0p1", "frac_wet_1", "frac_wet_30", "mean_saturated_rr_1")
    assert SamplingParameters.model_validate(meta.model_dump(mode="json")) == meta
    schema = build_schema(meta)
    assert schema.names == [*SAMPLING_INDEX_SCHEMA.names, *meta.extra_columns]
    assert all(schema.field(c).type == pa.float32() for c in meta.extra_columns)


def test_metadata_before_v3_has_no_rain_rate_columns() -> None:
    """A v2 index (index-rainrate) has no thresholds and no saturation scale."""
    meta = SamplingParameters.model_validate(_reflectivity_params(schema_version=2))
    assert meta.wet_fraction_thresholds == () and meta.saturated_rr_scale is None
    assert meta.extra_columns == ()
    assert build_schema(meta).names == list(SAMPLING_INDEX_SCHEMA.names)


@pytest.mark.parametrize(
    "override",
    [
        {"wet_fraction_thresholds": [0.0]},
        {"wet_fraction_thresholds": [0.1, 0.1]},
        {"saturated_rr_scale": 0.0},
        # statistics in dBZ: the rain-rate columns still need the Z-R constants
        {"stat_units": "dBZ", "zr_a": None, "zr_b": None, "zr_dbz_floor": None, "saturated_rr_scale": 1.0},
    ],
)
def test_metadata_rejects_bad_rain_rate_columns(override: dict) -> None:
    with pytest.raises(ValidationError):
        SamplingParameters.model_validate(_reflectivity_params(**override))


# --- File validation ----------------------------------------------------------


def test_validate_clean_file(tmp_path):
    meta = SamplingParameters.model_validate(_good_params())
    path = str(tmp_path / "stats.parquet")
    _write_parquet(path, meta, _good_rows(meta))

    report = validate_sampling_index(path)
    assert report.ok, report.errors
    assert read_sampling_parameters(path) == meta


def test_validate_detects_bad_frac_wet(tmp_path):
    meta = SamplingParameters.model_validate(_good_params())
    rows = _good_rows(meta)
    rows["frac_wet"] = rows["frac_wet"].copy()
    rows["frac_wet"][0] = 1.5
    path = str(tmp_path / "stats.parquet")
    _write_parquet(path, meta, rows)

    report = validate_sampling_index(path)
    assert not report.ok
    assert any("frac_wet" in e for e in report.errors)


def test_validate_detects_nan_count_over_max(tmp_path):
    meta = SamplingParameters.model_validate(_good_params())
    rows = _good_rows(meta)
    rows["nan_count"] = rows["nan_count"].copy()
    rows["nan_count"][0] = meta.max_nan + 1
    path = str(tmp_path / "stats.parquet")
    _write_parquet(path, meta, rows)

    report = validate_sampling_index(path)
    assert not report.ok
    assert any("max_nan" in e for e in report.errors)


def test_validate_detects_wrong_dtype(tmp_path):
    meta = SamplingParameters.model_validate(_good_params())
    # Build a schema where 't' is int64 instead of int32.
    bad_schema = pa.schema(
        [("t", pa.int64())] + [(n, SAMPLING_INDEX_SCHEMA.field(n).type) for n in SAMPLING_INDEX_SCHEMA.names[1:]]
    ).with_metadata(build_schema(meta).metadata)
    rows = _good_rows(meta)
    path = str(tmp_path / "stats.parquet")
    batch = pa.record_batch(
        [pa.array(rows[c], type=bad_schema.field(c).type) for c in SAMPLING_INDEX_SCHEMA.names],
        schema=bad_schema,
    )
    with pq.ParquetWriter(path, bad_schema) as w:
        w.write_batch(batch)

    report = validate_sampling_index(path)
    assert not report.ok
    assert any("dtype" in e and "t'" in e for e in report.errors)


def test_validate_missing_metadata_key(tmp_path):
    # A parquet with correct columns but no mlcast.stats metadata.
    meta = SamplingParameters.model_validate(_good_params())
    rows = _good_rows(meta)
    path = str(tmp_path / "plain.parquet")
    batch = pa.record_batch([pa.array(rows[c]) for c in SAMPLING_INDEX_SCHEMA.names], schema=SAMPLING_INDEX_SCHEMA)
    with pq.ParquetWriter(path, SAMPLING_INDEX_SCHEMA) as w:
        w.write_batch(batch)

    report = validate_sampling_index(path)
    assert not report.ok
    assert any("mlcast.stats" in e for e in report.errors)


def test_validate_corrupt_metadata_payload(tmp_path):
    meta = SamplingParameters.model_validate(_good_params())
    rows = _good_rows(meta)
    bad_meta = {SAMPLING_PARAMETERS_KEY: json.dumps({"time_depth": -1}).encode()}
    schema = SAMPLING_INDEX_SCHEMA.with_metadata(bad_meta)
    path = str(tmp_path / "corrupt.parquet")
    batch = pa.record_batch([pa.array(rows[c]) for c in SAMPLING_INDEX_SCHEMA.names], schema=schema)
    with pq.ParquetWriter(path, schema) as w:
        w.write_batch(batch)

    report = validate_sampling_index(path)
    assert not report.ok
    assert any("metadata" in e for e in report.errors)


def _rows_with_extra_columns(meta: SamplingParameters) -> dict:
    rows = _good_rows(meta)
    n = len(rows["t"])
    for name in meta.extra_columns:
        rows[name] = np.full(n, 0.2, dtype=np.float32)
    return rows


def test_validate_file_with_rain_rate_columns(tmp_path: Path) -> None:
    meta = SamplingParameters.model_validate(
        _reflectivity_params(wet_fraction_thresholds=[0.1, 1.0], saturated_rr_scale=1.0)
    )
    path = str(tmp_path / "stats.parquet")
    _write_parquet(path, meta, _rows_with_extra_columns(meta))
    report = validate_sampling_index(path)
    assert report.ok, report.errors


def test_validate_detects_bad_or_missing_rain_rate_columns(tmp_path: Path) -> None:
    meta = SamplingParameters.model_validate(
        _reflectivity_params(wet_fraction_thresholds=[0.1, 1.0], saturated_rr_scale=1.0)
    )
    rows = _rows_with_extra_columns(meta)
    rows["mean_saturated_rr_1"][0] = 1.5
    bad = str(tmp_path / "bad.parquet")
    _write_parquet(bad, meta, rows)
    report = validate_sampling_index(bad)
    assert any("mean_saturated_rr_1" in e for e in report.errors)

    # The metadata names a column the file lacks.
    missing = str(tmp_path / "missing.parquet")
    schema = pa.schema([build_schema(meta).field(c) for c in build_schema(meta).names[:-1]]).with_metadata(
        build_schema(meta).metadata
    )
    rows = _rows_with_extra_columns(meta)
    with pq.ParquetWriter(missing, schema) as w:
        w.write_batch(pa.record_batch([pa.array(rows[c]) for c in schema.names], schema=schema))
    report = validate_sampling_index(missing)
    assert any("missing columns named in the metadata" in e for e in report.errors)
