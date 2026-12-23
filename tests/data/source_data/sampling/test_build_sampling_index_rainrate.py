"""Sampling-index statistics in rain rate (mm/h) for reflectivity data.

`build-sampling-index` converts reflectivity (dBZ) to mm/h with
`ReflectivityScaling` before `sum`, `mean` and `frac_wet` by default, so no rain
is 0; `--stat-units dBZ` keeps the statistics in dBZ. Tested on a small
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
import zarr

from mlcast.data.normalization import ReflectivityScaling
from mlcast.data.source_data.sampling import ImportanceSelector
from mlcast.data.source_data.sampling.commands import _sample_stats_gpu
from mlcast.data.source_data.sampling.commands._rain_rate_columns import RainRateColumns
from mlcast.data.source_data.sampling.commands.build_sampling_index import (
    _process_chunk,
    add_arguments,
    run,
)
from mlcast.data.source_data.sampling.commands.validate_sampling_index import _summary_grid
from mlcast.data.source_data.sampling.console import console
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
    assert params.schema_version == SCHEMA_VERSION == 4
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


def test_stat_units_dbz_keeps_dbz(fp_dbz_zarr: Path, tmp_path: Path) -> None:
    """`--stat-units dBZ` gives the old dBZ statistics and the 7 dBZ wet threshold
    (without rain-rate columns, no Z-R constants are recorded)."""
    out = tmp_path / "index.parquet"
    assert (
        _build(
            fp_dbz_zarr,
            out,
            "--device",
            "cpu",
            "--stat-units",
            "dBZ",
            "--wet-fraction-thresholds",
            "--saturated-rr-scale",
            "none",
        )
        == 0
    )

    params = read_sampling_parameters(str(out))
    assert params.stat_units == "dBZ"
    assert params.zr_a is None and params.zr_b is None and params.zr_dbz_floor is None
    assert params.wet_threshold == pytest.approx(7.0)
    assert params.has_reflectivity_stats

    index = pq.read_table(out).to_pandas()
    _assert_stats_match(index, _synthetic_dbz(), wet_threshold=7.0)
    dry = index[(index["y"] == 0) & (index["x"] == 0)]
    assert (dry["mean"] == NO_ECHO_DBZ).all()


def test_mmh_and_dbz_indexes_have_the_same_rows(fp_dbz_zarr: Path, tmp_path: Path) -> None:
    """The conversion changes the statistics only: candidates and nan_count are identical."""
    mmh, dbz = tmp_path / "mmh.parquet", tmp_path / "dbz.parquet"
    assert _build(fp_dbz_zarr, mmh, "--device", "cpu") == 0
    assert _build(fp_dbz_zarr, dbz, "--device", "cpu", "--stat-units", "dBZ") == 0
    cols = ["t", "x", "y", "nan_count"]
    pd.testing.assert_frame_equal(pq.read_table(mmh).to_pandas()[cols], pq.read_table(dbz).to_pandas()[cols])


def _write_rain_rate_zarr(path: Path, units: str) -> Path:
    """A small rain-rate Zarr with 2 mm/h (in the given units attribute) everywhere."""
    times = pd.date_range("2024-06-01", periods=T_TOTAL, freq="10min")
    ds = xr.Dataset(
        {"RR": (("time", "y", "x"), np.full((T_TOTAL, NY, NX), 2.0, dtype=np.float32))},
        coords={"time": times, "y": np.arange(NY), "x": np.arange(NX)},
    )
    ds["RR"].attrs = {"standard_name": "rainfall_flux", "units": units}
    ds.to_zarr(path, mode="w")
    return path


@pytest.mark.parametrize("extra", [(), ("--stat-units", "mm/h")])
def test_rain_rate_data_is_taken_as_is_in_mmh(tmp_path: Path, extra: tuple[str, ...]) -> None:
    """Rain-rate data gets statistics in mm/h, by default and on request, with no conversion."""
    path = _write_rain_rate_zarr(tmp_path / "rr.zarr", units="kg m-2 h-1")
    out = tmp_path / "index.parquet"
    assert _build(path, out, "--device", "cpu", *extra, data_var="RR") == 0

    params = read_sampling_parameters(str(out))
    assert params.stat_units == "mm/h"
    assert params.wet_threshold == pytest.approx(0.1)
    assert params.zr_a is None and params.zr_b is None and params.zr_dbz_floor is None
    assert params.zr_dbz_ceiling is None
    index = pq.read_table(out).to_pandas()
    assert len(index) > 0
    np.testing.assert_allclose(index["mean"], 2.0)


def test_stat_units_dbz_rejected_for_rain_rate_data(tmp_path: Path) -> None:
    path = _write_rain_rate_zarr(tmp_path / "rr.zarr", units="mm/h")
    out = tmp_path / "index.parquet"
    assert _build(path, out, "--device", "cpu", "--stat-units", "dBZ", data_var="RR") == 1
    assert not out.exists()


def test_rain_rate_data_not_in_mmh_is_rejected(tmp_path: Path) -> None:
    """A rainfall_flux in kg m-2 s-1 would be labelled mm/h; `--data-kind rainrate` overrides."""
    path = _write_rain_rate_zarr(tmp_path / "rr.zarr", units="kg m-2 s-1")
    out = tmp_path / "index.parquet"
    assert _build(path, out, "--device", "cpu", data_var="RR") == 1
    assert not out.exists()
    assert _build(path, out, "--device", "cpu", "--data-kind", "rainrate", data_var="RR") == 0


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


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("stat_units,wet_threshold", [("mm/h", 0.1), ("dBZ", 7.0)])
def test_reflectivity_is_clipped_at_the_ceiling(
    fp_dbz_zarr: Path, tmp_path: Path, stat_units: str, wet_threshold: float, device: str
) -> None:
    """Non-physical 95 dBZ pixels count as 60 dBZ in every statistic; the ceiling is in the metadata."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA GPU available")
    raw = _synthetic_dbz()
    raw[:, 4:6, 4:6] = 95.0  # in the no-echo corner
    zarr.open(str(fp_dbz_zarr), mode="r+")["dbz"][:] = raw
    out = tmp_path / "index.parquet"
    assert _build(fp_dbz_zarr, out, "--device", device, "--stat-units", stat_units) == 0
    assert read_sampling_parameters(str(out)).zr_dbz_ceiling == 60.0
    with console.capture() as capture:
        console.print(_summary_grid(str(out)))
    assert "clipped at 60 dBZ (205 mm/h)" in capture.get()

    index = pq.read_table(out).to_pandas()
    clipped = np.where(raw > 60.0, np.float32(60.0), raw)
    rain_rate = ReflectivityScaling().reflectivity_to_rainfall_rate(clipped.copy())
    _assert_stats_match(index, rain_rate if stat_units == "mm/h" else clipped, wet_threshold)
    expected = _expected_saturated_mean(rain_rate, index, 1.0)
    np.testing.assert_allclose(index["mean_saturated_rr_1"], expected, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA GPU available")
@pytest.mark.parametrize("stat_units", ["mm/h", "dBZ"])
def test_gpu_build_matches_cpu(fp_dbz_zarr: Path, tmp_path: Path, stat_units: str) -> None:
    """The GPU path applies the same conversion as the CPU path."""
    cpu, gpu = tmp_path / "cpu.parquet", tmp_path / "gpu.parquet"
    # --max-nan 100 keeps windows with NaNs, so the NaN handling of every column is compared
    common = ("--stat-units", stat_units, "--max-nan", "100")
    assert _build(fp_dbz_zarr, cpu, "--device", "cpu", *common) == 0
    assert _build(fp_dbz_zarr, gpu, "--device", "cuda", *common) == 0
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
    assert pq.read_schema(out).names[len(SAMPLING_INDEX_COLUMNS) :][: len(names)] == names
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
    mmh, dbz = tmp_path / "mmh.parquet", tmp_path / "dbz.parquet"
    assert _build(fp_dbz_zarr, mmh, "--device", "cpu") == 0
    assert _build(fp_dbz_zarr, dbz, "--device", "cpu", "--stat-units", "dBZ") == 0
    params = read_sampling_parameters(str(dbz))
    assert params.stat_units == "dBZ" and params.zr_a == ReflectivityScaling().a
    a, b = pq.read_table(mmh).to_pandas(), pq.read_table(dbz).to_pandas()
    cols = [c for c in params.extra_columns if c.startswith("frac_wet_")]
    assert len(cols) == 6
    pd.testing.assert_frame_equal(a[cols], b[cols])


def test_wet_fraction_thresholds_configurable(fp_dbz_zarr: Path, tmp_path: Path) -> None:
    """`--wet-fraction-thresholds` sets the columns; without values there are none."""
    out = tmp_path / "index.parquet"
    assert _build(fp_dbz_zarr, out, "--device", "cpu", "--wet-fraction-thresholds", "0.5", "2") == 0
    assert read_sampling_parameters(str(out)).wet_fraction_thresholds == (0.5, 2.0)
    assert pq.read_schema(out).names[len(SAMPLING_INDEX_COLUMNS) :] == [
        "frac_wet_0p5",
        "frac_wet_2",
        "mean_saturated_rr_1",
    ]

    none = tmp_path / "none.parquet"
    args = ("--device", "cpu", "--wet-fraction-thresholds", "--saturated-rr-scale", "none")
    assert _build(fp_dbz_zarr, none, *args) == 0
    assert read_sampling_parameters(str(none)).wet_fraction_thresholds == ()
    assert pq.read_schema(none).names == list(SAMPLING_INDEX_COLUMNS)

    assert _build(fp_dbz_zarr, tmp_path / "bad.parquet", "--device", "cpu", "--wet-fraction-thresholds", "0") == 1


# --- IRENE's sampling statistic: mean of the per-pixel saturated rain rate -------------


def _expected_saturated_mean(rain_rate: np.ndarray, rows: pd.DataFrame, scale: float) -> np.ndarray:
    """Brute force, as IRENE's sampler: nanmean over the window of 1 - exp(-RR / scale)."""
    out = []
    for t, y, x in rows[["t", "y", "x"]].itertuples(index=False):
        cube = rain_rate[t : t + DT, y : y + H, x : x + W].astype(np.float64)
        out.append(np.nanmean(1.0 - np.exp(-cube / scale)))
    return np.asarray(out)


@pytest.mark.parametrize("stat_units", ["mm/h", "dBZ"])
def test_saturated_rain_rate_mean(fp_dbz_zarr: Path, tmp_path: Path, stat_units: str) -> None:
    """`mean_saturated_rr_1` is the window nanmean of 1 - exp(-RR / 1 mm/h), with the scale in the
    metadata, also when the other statistics stay in dBZ."""
    out = tmp_path / "index.parquet"
    # --max-nan 100 keeps the windows over the NaN patch (24 NaNs each)
    assert _build(fp_dbz_zarr, out, "--device", "cpu", "--stat-units", stat_units, "--max-nan", "100") == 0
    params = read_sampling_parameters(str(out))
    assert params.saturated_rr_scale == 1.0
    assert params.extra_columns[-1] == "mean_saturated_rr_1"
    assert validate_sampling_index(str(out)).ok

    index = pq.read_table(out).to_pandas()
    rain_rate = ReflectivityScaling().reflectivity_to_rainfall_rate(_synthetic_dbz())
    expected = _expected_saturated_mean(rain_rate, index, 1.0)
    np.testing.assert_allclose(index["mean_saturated_rr_1"], expected, rtol=1e-5, atol=1e-6)
    # No rain -> 0; the windows with NaNs (lower-left) average over their valid pixels only.
    dry = index[(index["y"] == 0) & (index["x"] == 0)]
    assert (dry["mean_saturated_rr_1"] == 0.0).all()
    assert (index["nan_count"] > 0).any()


def test_saturated_rain_rate_scale_configurable(fp_dbz_zarr: Path, tmp_path: Path) -> None:
    out = tmp_path / "index.parquet"
    assert _build(fp_dbz_zarr, out, "--device", "cpu", "--saturated-rr-scale", "0.5") == 0
    assert read_sampling_parameters(str(out)).saturated_rr_scale == 0.5
    index = pq.read_table(out).to_pandas()
    rain_rate = ReflectivityScaling().reflectivity_to_rainfall_rate(_synthetic_dbz())
    expected = _expected_saturated_mean(rain_rate, index, 0.5)
    np.testing.assert_allclose(index["mean_saturated_rr_0p5"], expected, rtol=1e-5, atol=1e-6)
    with pytest.raises(SystemExit):
        _build(fp_dbz_zarr, tmp_path / "bad.parquet", "--device", "cpu", "--saturated-rr-scale", "0")


def test_saturated_mean_separates_shower_from_widespread_light_rain() -> None:
    """The case where IRENE's statistic and the saturated cube mean disagree: a window that is
    10% at 40 dBZ (12 mm/h) scores high on the cube mean, low on the per-pixel saturated mean."""
    zr = ReflectivityScaling()
    shower = np.full((DT, H, W), NO_ECHO_DBZ, dtype=np.float32)
    shower.reshape(-1)[: shower.size // 10] = 40.0
    light = np.full((DT, H, W), 23.0, dtype=np.float32)  # about 1 mm/h everywhere
    data = np.concatenate([shower, light], axis=2)
    out = _process_chunk(
        (0, DT),
        t_start_idx=0,
        data=data,
        max_nan=0,
        wet_threshold=0.1,
        deltas=(DT, H, W),
        steps=(1, H, W),
        valid_start_mask=np.ones(DT, dtype=bool),
        scaling=zr,
        rain_rate_columns=RainRateColumns(saturated_rr_scale=1.0),
    )
    cube_mean_saturated = 1 - np.exp(-out["mean"])
    assert cube_mean_saturated[0] > cube_mean_saturated[1]
    assert out["mean_saturated_rr_1"][0] == pytest.approx(0.1, abs=0.002)
    assert out["mean_saturated_rr_1"][1] == pytest.approx(1 - np.exp(-out["mean"][1]), rel=1e-5)
    assert out["mean_saturated_rr_1"][0] < out["mean_saturated_rr_1"][1]


def test_importance_selector_reproduces_irene_weights(fp_dbz_zarr: Path, tmp_path: Path) -> None:
    """On an index of the synthetic dBZ Zarr, ImportanceSelector(column="mean_saturated_rr_1",
    saturate=False, q_min=1e-4, mean_weight=0.1) keeps windows with probabilities proportional to
    IRENE's acceptance probability min(1, q_min + m * nanmean(1 - exp(-RR / 1 mm/h)))."""
    out = tmp_path / "index.parquet"
    assert _build(fp_dbz_zarr, out, "--device", "cpu", "--max-nan", "100") == 0
    index = pq.read_table(out).to_pandas()
    rain_rate = ReflectivityScaling().reflectivity_to_rainfall_rate(_synthetic_dbz())
    irene = np.minimum(1.0, 1e-4 + 0.1 * _expected_saturated_mean(rain_rate, index, 1.0))

    selector = ImportanceSelector(column="mean_saturated_rr_1", saturate=False, q_min=1e-4, mean_weight=0.1)
    draws = np.random.default_rng(0).random(len(index))
    kept = selector.select(index, np.random.default_rng(0))
    # The selector's keep probability is IRENE's divided by its largest value (none is capped here).
    assert irene.max() < 0.11
    probs = irene / irene.max()
    np.testing.assert_array_equal(kept, np.flatnonzero(draws < probs))
    assert 0 < len(kept) < len(index) and probs.min() < 0.5


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_saturated_mean_stays_in_unit_interval_after_rain(device: str) -> None:
    """Prefix-sum round-off must not push the saturated mean of a dry window that follows heavy
    rain in the same chunk below 0 (validate-sampling-index requires [0, 1]); it stays near 0."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA GPU available")
    rng = np.random.default_rng(1)
    data = np.full((4 * DT, H, 2 * W), NO_ECHO_DBZ, dtype=np.float32)
    data[:DT] = rng.uniform(30.0, 55.0, size=(DT, H, 2 * W))  # rain first, then dry
    common = dict(
        t_start_idx=0,
        max_nan=0,
        wet_threshold=0.1,
        deltas=(DT, H, W),
        steps=(1, H, W),
        valid_start_mask=np.ones(4 * DT, dtype=bool),
    )
    cols = RainRateColumns(saturated_rr_scale=1.0)
    rr = ReflectivityScaling().reflectivity_to_rainfall_rate(data)
    if device == "cpu":
        out = _process_chunk((0, 4 * DT), data=data, scaling=ReflectivityScaling(), rain_rate_columns=cols, **common)
    else:
        out = _sample_stats_gpu.process_chunk(
            (0, 4 * DT),
            0,
            rr,
            common["max_nan"],
            common["wet_threshold"],
            common["deltas"],
            common["steps"],
            common["valid_start_mask"],
            torch.device("cuda"),
            cols,
        )
    sat = out["mean_saturated_rr_1"]
    assert ((sat >= 0) & (sat <= 1)).all()
    dry = out["t"] >= DT
    assert dry.any() and (sat[dry] < 1e-6).all()
