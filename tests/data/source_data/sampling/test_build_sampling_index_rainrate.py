"""Sampling-index statistics in rain rate (mm/h) for reflectivity data.

`build-sampling-index` converts reflectivity (dBZ) to mm/h with
`ReflectivityScaling` before `sum`, `mean` and `frac_wet` by default, so no rain
is 0; `--stat-units native` keeps the statistics in dBZ. Tested on a small
synthetic dBZ Zarr with DMI's -32 dBZ "no echo" value.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import torch
import xarray as xr

from mlcast.data.normalization import ReflectivityScaling
from mlcast.data.source_data.sampling.commands.build_sampling_index import (
    _process_chunk,
    add_arguments,
    run,
)
from mlcast.data.source_data.sampling.sampling_index_spec import (
    SAMPLING_INDEX_COLUMNS,
    SCHEMA_VERSION,
    read_sampling_parameters,
    validate_sampling_index,
    wet_fraction_column,
)
from mlcast.data.source_data.sampling.units import DEFAULT_WET_FRACTION_THRESHOLDS

NO_ECHO_DBZ = -32.0
T_TOTAL, NY, NX = 12, 32, 32
DT, H, W = 4, 16, 16
STEP_T, STEP_Y, STEP_X = 2, 8, 8


def _synthetic_dbz(seed: int = 0) -> np.ndarray:
    """(T, y, x) dBZ field: no echo everywhere, a shower in the lower-right corner,
    weak echo (below 0 dBZ and between 0 and 7 dBZ) in the upper-right, and a
    few NaNs (outside radar coverage) in the lower-left."""
    rng = np.random.default_rng(seed)
    data = np.full((T_TOTAL, NY, NX), NO_ECHO_DBZ, dtype=np.float32)
    data[:, 16:, 16:] = rng.uniform(10.0, 50.0, size=(T_TOTAL, 16, 16))
    data[:, :16, 16:] = rng.choice([-20.0, -5.0, 0.0, 3.0, 6.5], size=(T_TOTAL, 16, 16))
    data[:, 20:22, 0:3] = np.nan
    return data


@pytest.fixture
def fp_dbz_zarr(tmp_path: Path) -> Path:
    """Path to a small, gap-free, 10-minute reflectivity Zarr (DMI-like attrs)."""
    path = tmp_path / "dbz.zarr"
    times = pd.date_range("2024-06-01", periods=T_TOTAL, freq="10min")
    ds = xr.Dataset(
        {"dbz": (("time", "y", "x"), _synthetic_dbz())},
        coords={"time": times, "y": np.arange(NY), "x": np.arange(NX)},
    )
    ds["dbz"].attrs = {"standard_name": "equivalent_reflectivity_factor", "units": "dBZ"}
    ds.to_zarr(path, mode="w")
    return path


def _build(fp_zarr: Path, out: Path, *extra: str, data_var: str = "dbz") -> int:
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    args = parser.parse_args(
        [
            str(fp_zarr),
            "-o",
            str(out),
            "--data-var",
            data_var,
            "--time-step-minutes",
            "10",
            "--workers",
            "1",
            "--time-depth",
            str(DT),
            "--width",
            str(W),
            "--height",
            str(H),
            "--step-t",
            str(STEP_T),
            "--step-x",
            str(STEP_X),
            "--step-y",
            str(STEP_Y),
            "--max-nan",
            "10",
            *extra,
        ]
    )
    return run(args)


def _expected_stats(field: np.ndarray, rows: pd.DataFrame, wet_threshold: float) -> pd.DataFrame:
    """Brute-force sum, mean and frac_wet of each indexed window of `field`."""
    sums, means, fracs = [], [], []
    for t, y, x in rows[["t", "y", "x"]].itertuples(index=False):
        cube = field[t : t + DT, y : y + H, x : x + W]
        valid = ~np.isnan(cube)
        sums.append(np.nansum(cube))
        means.append(np.nansum(cube) / valid.sum())
        fracs.append((np.nan_to_num(cube, nan=0.0) > wet_threshold).sum() / cube.size)
    return pd.DataFrame({"sum": sums, "mean": means, "frac_wet": fracs})


def _assert_stats_match(index: pd.DataFrame, field: np.ndarray, wet_threshold: float) -> None:
    expected = _expected_stats(field, index, wet_threshold)
    np.testing.assert_allclose(index["sum"], expected["sum"], rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(index["mean"], expected["mean"], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(index["frac_wet"], expected["frac_wet"], atol=1e-7)


def test_reflectivity_stats_default_to_rain_rate(fp_dbz_zarr: Path, tmp_path: Path) -> None:
    """Default for dBZ data: statistics of the mm/h field, 0 for no echo, wet > 0.1 mm/h,
    and the units and Z-R constants recorded in the metadata."""
    out = tmp_path / "index.parquet"
    assert _build(fp_dbz_zarr, out, "--device", "cpu") == 0

    params = read_sampling_parameters(str(out))
    scaling = ReflectivityScaling()
    assert params.schema_version == SCHEMA_VERSION == 3
    assert params.stat_units == "mm/h"
    assert (params.zr_a, params.zr_b, params.zr_dbz_floor) == (scaling.a, scaling.b, scaling.dbz_floor)
    assert params.wet_threshold == pytest.approx(0.1)
    assert not params.has_reflectivity_stats

    index = pq.read_table(out).to_pandas()
    rain_rate = scaling.reflectivity_to_rainfall_rate(_synthetic_dbz())
    _assert_stats_match(index, rain_rate, wet_threshold=0.1)

    # The all-no-echo window (upper-left) has mean 0 mm/h, not -32; every mean is >= 0.
    dry = index[(index["y"] == 0) & (index["x"] == 0)]
    assert len(dry) > 0 and (dry["mean"] == 0.0).all() and (dry["frac_wet"] == 0.0).all()
    assert (index["mean"] >= 0).all()


def test_stat_units_native_keeps_dbz(fp_dbz_zarr: Path, tmp_path: Path) -> None:
    """`--stat-units native` gives the old dBZ statistics and the 7 dBZ wet threshold
    (without rain-rate columns, no Z-R constants are recorded)."""
    out = tmp_path / "index.parquet"
    assert _build(fp_dbz_zarr, out, "--device", "cpu", "--stat-units", "native", "--wet-fraction-thresholds") == 0

    params = read_sampling_parameters(str(out))
    assert params.stat_units == "native"
    assert params.zr_a is None and params.zr_b is None and params.zr_dbz_floor is None
    assert params.wet_threshold == pytest.approx(7.0)
    assert params.has_reflectivity_stats and params.stat_units_label == "dBZ"

    index = pq.read_table(out).to_pandas()
    _assert_stats_match(index, _synthetic_dbz(), wet_threshold=7.0)
    dry = index[(index["y"] == 0) & (index["x"] == 0)]
    assert (dry["mean"] == NO_ECHO_DBZ).all()


def test_rain_rate_and_native_indexes_have_the_same_rows(fp_dbz_zarr: Path, tmp_path: Path) -> None:
    """The conversion changes the statistics only: candidates and nan_count are identical."""
    mmh, native = tmp_path / "mmh.parquet", tmp_path / "native.parquet"
    assert _build(fp_dbz_zarr, mmh, "--device", "cpu") == 0
    assert _build(fp_dbz_zarr, native, "--device", "cpu", "--stat-units", "native") == 0
    cols = ["t", "x", "y", "nan_count"]
    pd.testing.assert_frame_equal(pq.read_table(mmh).to_pandas()[cols], pq.read_table(native).to_pandas()[cols])


def test_stat_units_mmh_rejected_for_rain_rate_data(tmp_path: Path) -> None:
    """Rain-rate data is already in mm/h; asking to convert it is an error."""
    path = tmp_path / "rr.zarr"
    times = pd.date_range("2024-06-01", periods=T_TOTAL, freq="10min")
    ds = xr.Dataset(
        {"RR": (("time", "y", "x"), np.zeros((T_TOTAL, NY, NX), dtype=np.float32))},
        coords={"time": times, "y": np.arange(NY), "x": np.arange(NX)},
    )
    ds["RR"].attrs = {"standard_name": "rainfall_flux", "units": "mm/h"}
    ds.to_zarr(path, mode="w")
    out = tmp_path / "index.parquet"
    assert _build(path, out, "--device", "cpu", "--stat-units", "mm/h", data_var="RR") == 1
    assert _build(path, out, "--device", "cpu", data_var="RR") == 0
    assert read_sampling_parameters(str(out)).stat_units == "native"


def test_rain_rate_mean_separates_shower_from_near_dry() -> None:
    """The motivating case: 10% of pixels at 40 dBZ (rest no echo) and uniform weak
    echo have the same dBZ mean (-24.8), but only the shower has rain in mm/h."""
    shower = np.full((DT, H, W), NO_ECHO_DBZ, dtype=np.float32)
    shower.reshape(-1)[: shower.size // 10] = 40.0
    near_dry = np.full((DT, H, W), np.float32(shower.mean()), dtype=np.float32)
    data = np.concatenate([shower, near_dry], axis=2)  # two windows side by side
    common = dict(
        t_start_idx=0,
        data=data,
        max_nan=0,
        deltas=(DT, H, W),
        steps=(1, H, W),
        valid_start_mask=np.ones(DT, dtype=bool),
    )
    dbz = _process_chunk((0, DT), wet_threshold=7.0, **common)
    assert dbz["mean"][0] == pytest.approx(dbz["mean"][1], abs=1e-4)
    assert dbz["mean"][0] == pytest.approx(-24.8, abs=0.1)

    mmh = _process_chunk((0, DT), wet_threshold=0.1, scaling=ReflectivityScaling(), **common)
    rain_at_40 = ReflectivityScaling().reflectivity_to_rainfall_rate(np.array([40.0], dtype=np.float32))[0]
    assert mmh["mean"][1] == 0.0
    assert mmh["mean"][0] == pytest.approx(rain_at_40 * (shower.size // 10) / shower.size, rel=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA GPU available")
@pytest.mark.parametrize("stat_units", ["mm/h", "native"])
def test_gpu_build_matches_cpu(fp_dbz_zarr: Path, tmp_path: Path, stat_units: str) -> None:
    """The GPU path applies the same conversion as the CPU path."""
    cpu, gpu = tmp_path / "cpu.parquet", tmp_path / "gpu.parquet"
    assert _build(fp_dbz_zarr, cpu, "--device", "cpu", "--stat-units", stat_units) == 0
    assert _build(fp_dbz_zarr, gpu, "--device", "cuda", "--stat-units", stat_units) == 0
    a = pq.read_table(cpu).to_pandas().sort_values(["t", "y", "x"]).reset_index(drop=True)
    b = pq.read_table(gpu).to_pandas().sort_values(["t", "y", "x"]).reset_index(drop=True)
    exact = ["t", "x", "y", "nan_count", "frac_wet", *read_sampling_parameters(str(cpu)).extra_columns]
    assert len(exact) > 5
    pd.testing.assert_frame_equal(a[exact], b[exact])
    np.testing.assert_allclose(a["mean"], b["mean"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(a["sum"], b["sum"], rtol=1e-5, atol=1e-3)
    assert read_sampling_parameters(str(gpu)) == read_sampling_parameters(str(cpu))


# --- Wet fraction per rain-rate threshold ---------------------------------------


def _expected_wet_fractions(rain_rate: np.ndarray, rows: pd.DataFrame, thresholds: tuple[float, ...]) -> pd.DataFrame:
    """Brute-force share of each window's pixels (NaN included in the count) with rain rate >= threshold."""
    out: dict[str, list[float]] = {wet_fraction_column(thr): [] for thr in thresholds}
    for t, y, x in rows[["t", "y", "x"]].itertuples(index=False):
        cube = rain_rate[t : t + DT, y : y + H, x : x + W]
        for thr in thresholds:
            out[wet_fraction_column(thr)].append((np.nan_to_num(cube, nan=-1.0) >= thr).sum() / cube.size)
    return pd.DataFrame(out)


def test_wet_fraction_per_threshold_default_columns(fp_dbz_zarr: Path, tmp_path: Path) -> None:
    """By default, one `frac_wet_<threshold>` column per default threshold, recorded in the
    metadata, each the share of pixels at or above the threshold in mm/h; the 0.1 mm/h column
    equals `frac_wet`."""
    out = tmp_path / "index.parquet"
    assert _build(fp_dbz_zarr, out, "--device", "cpu") == 0

    params = read_sampling_parameters(str(out))
    assert params.wet_fraction_thresholds == DEFAULT_WET_FRACTION_THRESHOLDS == (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
    names = ["frac_wet_0p1", "frac_wet_0p3", "frac_wet_1", "frac_wet_3", "frac_wet_10", "frac_wet_30"]
    assert pq.read_schema(out).names[-len(names) :] == names
    assert validate_sampling_index(str(out)).ok

    index = pq.read_table(out).to_pandas()
    rain_rate = ReflectivityScaling().reflectivity_to_rainfall_rate(_synthetic_dbz())
    expected = _expected_wet_fractions(rain_rate, index, DEFAULT_WET_FRACTION_THRESHOLDS)
    for name in names:
        np.testing.assert_array_equal(index[name].to_numpy(), expected[name].to_numpy(np.float32), err_msg=name)
    np.testing.assert_array_equal(index["frac_wet_0p1"], index["frac_wet"])
    # The shower corner has rain in the higher bins, the weak-echo corner only below 0.3 mm/h.
    assert index["frac_wet_10"].max() > 0
    weak = index[(index["y"] == 0) & (index["x"] == 16)]
    assert len(weak) > 0 and (weak["frac_wet_0p3"] == 0).all()


def test_wet_fraction_per_threshold_same_in_dbz(fp_dbz_zarr: Path, tmp_path: Path) -> None:
    """With dBZ statistics the thresholds are compared in dBZ and give the same columns."""
    mmh, native = tmp_path / "mmh.parquet", tmp_path / "native.parquet"
    assert _build(fp_dbz_zarr, mmh, "--device", "cpu") == 0
    assert _build(fp_dbz_zarr, native, "--device", "cpu", "--stat-units", "native") == 0
    params = read_sampling_parameters(str(native))
    assert params.stat_units == "native" and params.zr_a == ReflectivityScaling().a
    a, b = pq.read_table(mmh).to_pandas(), pq.read_table(native).to_pandas()
    cols = list(params.extra_columns)
    assert len(cols) == 6
    pd.testing.assert_frame_equal(a[cols], b[cols])


def test_wet_fraction_thresholds_configurable(fp_dbz_zarr: Path, tmp_path: Path) -> None:
    """`--wet-fraction-thresholds` sets the columns; without values there are none."""
    out = tmp_path / "index.parquet"
    assert _build(fp_dbz_zarr, out, "--device", "cpu", "--wet-fraction-thresholds", "0.5", "2") == 0
    assert read_sampling_parameters(str(out)).wet_fraction_thresholds == (0.5, 2.0)
    assert pq.read_schema(out).names[-2:] == ["frac_wet_0p5", "frac_wet_2"]

    none = tmp_path / "none.parquet"
    assert _build(fp_dbz_zarr, none, "--device", "cpu", "--wet-fraction-thresholds") == 0
    assert read_sampling_parameters(str(none)).wet_fraction_thresholds == ()
    assert pq.read_schema(none).names == list(SAMPLING_INDEX_COLUMNS)

    assert _build(fp_dbz_zarr, tmp_path / "bad.parquet", "--device", "cpu", "--wet-fraction-thresholds", "0") == 1
