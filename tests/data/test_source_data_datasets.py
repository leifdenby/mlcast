from pathlib import Path
from typing import Any
from unittest.mock import patch

import fiddle as fdl
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import xarray as xr

from mlcast.config import training_experiment
from mlcast.data.source_data.sampling import ImportanceSelector, UniformSelector
from mlcast.data.source_data.sampling.sampling_index_spec import (
    SamplingParameters,
    build_schema,
    read_sampling_parameters,
)
from mlcast.data.source_data_datasets import (
    SourceDataIndexedDataset,
    SourceDataRandomSamplingDataset,
)


@pytest.fixture
def mock_csv(tmp_path: Path) -> str:
    """Create a temporary CSV file with coordinates."""
    df = pd.DataFrame(
        {
            "t": [0, 5, 10],
            "x": [10, 20, 30],
            "y": [10, 20, 30],
        }
    )
    csv_path = tmp_path / "coords.csv"
    df.to_csv(csv_path, index=False)
    return str(csv_path)


@pytest.fixture
def mock_parquet(tmp_path: Path) -> str:
    """Create a temporary sampling index (build-sampling-index output) with a mean column."""
    meta = SamplingParameters(
        zarr_path="dummy.zarr",
        data_var="RR",
        time_var="time",
        start_date="2016-01-01",
        end_date="2016-12-31",
        time_step_minutes=5,
        time_depth=2,
        width=16,
        height=16,
        step_t=1,
        step_x=1,
        step_y=1,
        max_nan=0,
        wet_threshold=0.1,
        data_kind="rainrate",
        units="mm/h",
    )
    table = pa.table(
        {
            "t": pa.array([0, 5, 10], pa.int32()),
            "x": pa.array([10, 20, 30], pa.int32()),
            "y": pa.array([10, 20, 30], pa.int32()),
            "nan_count": pa.array([0, 0, 0], pa.int32()),
            "sum": pa.array([1.0, 2.0, 3.0], pa.float32()),
            "mean": pa.array([0.05, 2.0, 10.0], pa.float32()),
            "frac_wet": pa.array([0.0, 0.1, 0.5], pa.float32()),
        },
        schema=build_schema(meta),
    )
    parquet_path = tmp_path / "stats.parquet"
    pq.write_table(table, parquet_path)
    return str(parquet_path)


def test_indexed_sampling_dataset_parquet(fp_test_dataset: Path, mock_parquet: str) -> None:
    """Reads a sampling index; with no selector the full pool is used."""
    ds = SourceDataIndexedDataset(
        zarr_path=str(fp_test_dataset),
        index_path=mock_parquet,
        standard_names=["rainfall_flux"],
        input_steps=2,
        forecast_steps=1,
        width=16,
        height=16,
        return_mask=True,
    )

    assert len(ds) == 3  # all candidates, as-is
    sample = ds[0]
    assert sample["input"].shape == (2, 1, 16, 16)
    assert sample["target"].shape == (1, 1, 16, 16)


def test_indexed_importance_selection_is_fixed_and_keeps_extremes(fp_test_dataset: Path, mock_parquet: str) -> None:
    """ImportanceSelector selects a fixed, reproducible subset that keeps extremes."""
    kwargs = dict(
        zarr_path=str(fp_test_dataset),
        index_path=mock_parquet,
        standard_names=["rainfall_flux"],
        input_steps=2,
        forecast_steps=1,
        width=16,
        height=16,
        selector=ImportanceSelector(),
        selection_seed=0,
    )
    ds = SourceDataIndexedDataset(**kwargs)

    # a subset of the 3 candidates, with the wettest (t=10) always kept
    assert 1 <= len(ds) <= 3
    assert 10 in ds.candidates["t"].to_numpy()
    # reproducible: same seed -> identical kept set
    ds2 = SourceDataIndexedDataset(**kwargs)
    assert np.array_equal(ds.candidates["t"].to_numpy(), ds2.candidates["t"].to_numpy())


def test_indexed_dataset_passes_index_metadata_to_selector(fp_test_dataset: Path, mock_parquet: str) -> None:
    """The selector sees the index's sampling parameters before it selects."""
    with patch.object(ImportanceSelector, "check_index") as check_index:
        SourceDataIndexedDataset(
            zarr_path=str(fp_test_dataset),
            index_path=mock_parquet,
            standard_names=["rainfall_flux"],
            input_steps=2,
            forecast_steps=1,
            width=16,
            height=16,
            selector=ImportanceSelector(),
        )
    check_index.assert_called_once_with(read_sampling_parameters(mock_parquet))


def test_indexed_dataset_loads_the_selector_column(fp_test_dataset: Path, tmp_path: Path) -> None:
    """A selector weighting on another column than `mean` (here IRENE's `mean_saturated_rr_1`,
    unsaturated) gets that column from the index: only the window where it is non-zero is kept."""
    meta = SamplingParameters(
        zarr_path="dummy.zarr",
        data_var="RR",
        time_var="time",
        start_date="2016-01-01",
        end_date="2016-12-31",
        time_step_minutes=5,
        time_depth=2,
        width=16,
        height=16,
        step_t=1,
        step_x=1,
        step_y=1,
        max_nan=0,
        wet_threshold=0.1,
        data_kind="rainrate",
        units="mm/h",
        saturated_rr_scale=1.0,
    )
    table = pa.table(
        {
            "t": pa.array([0, 5, 10], pa.int32()),
            "x": pa.array([10, 20, 30], pa.int32()),
            "y": pa.array([10, 20, 30], pa.int32()),
            "nan_count": pa.array([0, 0, 0], pa.int32()),
            "sum": pa.array([5.0, 5.0, 5.0], pa.float32()),
            "mean": pa.array([5.0, 5.0, 5.0], pa.float32()),
            "frac_wet": pa.array([0.5, 0.5, 0.5], pa.float32()),
            "mean_saturated_rr_1": pa.array([0.0, 0.0, 0.6], pa.float32()),
        },
        schema=build_schema(meta),
    )
    path = tmp_path / "irene.parquet"
    pq.write_table(table, path)
    ds = SourceDataIndexedDataset(
        zarr_path=str(fp_test_dataset),
        index_path=str(path),
        standard_names=["rainfall_flux"],
        input_steps=2,
        forecast_steps=1,
        width=16,
        height=16,
        selector=ImportanceSelector(column="mean_saturated_rr_1", saturate=False, q_min=0.0, mean_weight=0.1),
    )
    assert ds.candidates["t"].tolist() == [10]
    assert "mean_saturated_rr_1" in ds.candidates.columns


def test_indexed_importance_selector_requires_mean_column(fp_test_dataset: Path, mock_csv: str) -> None:
    """ImportanceSelector rejects a CSV index that has no mean column."""
    with pytest.raises(ValueError, match="mean"):
        SourceDataIndexedDataset(
            zarr_path=str(fp_test_dataset),
            index_path=mock_csv,
            standard_names=["rainfall_flux"],
            input_steps=2,
            forecast_steps=1,
            width=16,
            height=16,
            selector=ImportanceSelector(),
        )


def test_indexed_uniform_selector_works_on_csv(fp_test_dataset: Path, mock_csv: str) -> None:
    """A non-importance selector (uniform) needs no mean column, so works on a CSV."""
    ds = SourceDataIndexedDataset(
        zarr_path=str(fp_test_dataset),
        index_path=mock_csv,
        standard_names=["rainfall_flux"],
        input_steps=2,
        forecast_steps=1,
        width=16,
        height=16,
        selector=UniformSelector(keep_fraction=1.0),
    )
    assert len(ds) == 3  # keep_fraction=1.0 -> the whole (3-row) index


def test_indexed_sampling_dataset(fp_test_dataset: Path, mock_csv: str) -> None:
    """Test that SourceDataIndexedDataset outputs the correct shape."""
    input_steps = 2
    forecast_steps = 1
    ds = SourceDataIndexedDataset(
        zarr_path=str(fp_test_dataset),
        index_path=mock_csv,
        standard_names=["rainfall_flux"],
        input_steps=input_steps,
        forecast_steps=forecast_steps,
        width=16,
        height=16,
        return_mask=True,
    )

    assert len(ds) == 3
    sample = ds[0]

    assert "input" in sample
    assert "target" in sample
    assert "target_mask" in sample

    input_t = sample["input"]
    target_t = sample["target"]
    target_mask_t = sample["target_mask"]

    assert input_t.shape == (input_steps, 1, 16, 16)
    assert target_t.shape == (forecast_steps, 1, 16, 16)
    assert target_mask_t.shape == (1, 1, 16, 16)  # collapsed over the sequence
    assert isinstance(input_t, torch.Tensor)
    assert isinstance(target_t, torch.Tensor)
    assert isinstance(target_mask_t, torch.Tensor)


def test_indexed_sampling_dataset_time_subset(fp_test_dataset: Path, mock_csv: str) -> None:
    """Subset keeps only index rows whose full window fits the subset, and
    rebases their absolute ``t`` onto the sliced (0-based) store."""
    zarr_ds = xr.open_zarr(str(fp_test_dataset))
    time_index = zarr_ds.indexes["time"]
    # mock_csv has t = [0, 5, 10]; subset [3, 21) with time_depth 3 drops t=0
    # (before the start) and keeps t=5, 10, rebased onto the slice to [2, 7].
    ds = SourceDataIndexedDataset(
        zarr_path=str(fp_test_dataset),
        index_path=mock_csv,
        standard_names=["rainfall_flux"],
        input_steps=2,
        forecast_steps=1,
        time_depth=3,
        subset={"time": (str(time_index[3]), str(time_index[20]))},
    )
    assert len(ds) == 2
    assert sorted(ds.candidates["t"].tolist()) == [2, 7]


def test_indexed_sampling_dataset_forecast_steps_guard(fp_test_dataset: Path, mock_csv: str) -> None:
    """Test that instantiation with input_steps=0 raises ValueError."""
    with pytest.raises(ValueError, match="input_steps"):
        SourceDataIndexedDataset(
            zarr_path=str(fp_test_dataset),
            index_path=mock_csv,
            standard_names=["rainfall_flux"],
            input_steps=0,
            forecast_steps=3,
        )


def test_random_sampling_dataset(fp_test_dataset: Path) -> None:
    """Test that SourceDataRandomSamplingDataset outputs the correct shape."""
    input_steps = 3
    forecast_steps = 2
    ds = SourceDataRandomSamplingDataset(
        zarr_path=str(fp_test_dataset),
        standard_names=["rainfall_flux"],
        input_steps=input_steps,
        forecast_steps=forecast_steps,
        width=32,
        height=32,
        epoch_size=10,
        return_mask=True,
    )

    assert len(ds) == 10
    sample = ds[0]

    assert "input" in sample
    assert "target" in sample
    assert "target_mask" in sample

    input_t = sample["input"]
    target_t = sample["target"]
    target_mask_t = sample["target_mask"]

    assert input_t.shape == (input_steps, 1, 32, 32)
    assert target_t.shape == (forecast_steps, 1, 32, 32)
    assert target_mask_t.shape == (1, 1, 32, 32)  # collapsed over the sequence
    assert input_t.dtype == torch.float32
    assert target_t.dtype == torch.float32
    assert target_mask_t.dtype == torch.float32


def test_target_mask_collapses_over_sequence(fp_test_dataset: Path) -> None:
    """A cell that is NaN at *any* step (input or target) must be masked across
    every forecast step — a temporal discontinuity makes the trajectory there
    ill-defined, so the cell is not scored anywhere in the sequence."""
    input_steps, forecast_steps = 3, 2
    ds = SourceDataRandomSamplingDataset(
        zarr_path=str(fp_test_dataset),
        standard_names=["rainfall_flux"],
        input_steps=input_steps,
        forecast_steps=forecast_steps,
        width=8,
        height=8,
        return_mask=True,
    )
    steps = input_steps + forecast_steps
    data = np.zeros((steps, 1, 8, 8), dtype=np.float32)
    data[1, 0, 2, 3] = np.nan  # NaN at one input step
    data[steps - 1, 0, 5, 5] = np.nan  # NaN at the last forecast step
    mask = ds._build_sample(data)["target_mask"].numpy()

    assert mask.shape == (1, 1, 8, 8)  # collapsed over the sequence
    assert mask[0, 0, 2, 3] == 0  # NaN at an input step masks the cell
    assert mask[0, 0, 5, 5] == 0  # NaN at a forecast step masks the cell
    assert mask[0, 0, 0, 0] == 1  # a cell valid at every step stays valid


def test_random_sampling_dataset_time_subset(fp_test_dataset: Path) -> None:
    """Test that subset correctly slices the Zarr store."""
    zarr_ds = xr.open_zarr(str(fp_test_dataset))
    time_index = zarr_ds.indexes["time"]
    ds = SourceDataRandomSamplingDataset(
        zarr_path=str(fp_test_dataset),
        standard_names=["rainfall_flux"],
        input_steps=3,
        forecast_steps=2,
        subset={"time": (str(time_index[0]), str(time_index[49]))},
        epoch_size=10,
    )

    assert ds.max_t == 50
    assert len(ds) == 10


def test_random_sampling_dataset_forecast_steps_guard(fp_test_dataset: Path) -> None:
    """Test that instantiation with input_steps=0 raises ValueError."""
    with pytest.raises(ValueError, match="input_steps"):
        SourceDataRandomSamplingDataset(
            zarr_path=str(fp_test_dataset),
            standard_names=["rainfall_flux"],
            input_steps=0,
            forecast_steps=5,
        )


class _RecordDraws:
    """Stand-in for the dataset's rng that records each window-offset draw."""

    def __init__(self) -> None:
        self.drawn: list[tuple[int, int]] = []
        self._rng = np.random.default_rng(0)

    def __getattr__(self, name: str) -> Any:
        # other draws (e.g. augmentation on the train split) go to a real generator
        return getattr(self._rng, name)

    def integers(self, low: int, high: int) -> int:
        self.drawn.append((int(low), int(high)))
        return int(low) + 1


class _NoDraws:
    """Stand-in for the dataset's rng that fails on any window-offset draw."""

    def integers(self, *args: object, **kwargs: object) -> None:
        raise AssertionError("no window offset should be drawn here")


def _short_sample_kwargs(fp_test_dataset: Path, mock_csv: str) -> dict[str, Any]:
    """A 3-step sample (2 input + 1 forecast) at the three indexed corners of ``mock_csv``."""
    return dict(
        zarr_path=str(fp_test_dataset),
        index_path=mock_csv,
        standard_names=["rainfall_flux"],
        input_steps=2,
        forecast_steps=1,
        width=16,
        height=16,
    )


def test_indexed_dataset_window_start_defaults_to_a_random_offset(fp_test_dataset: Path, mock_csv: str) -> None:
    """Without `window_start`, a sample shorter than `time_depth` starts at a random offset
    in its window, drawn on every access, as before the option existed."""
    ds = SourceDataIndexedDataset(**_short_sample_kwargs(fp_test_dataset, mock_csv), time_depth=8)
    assert ds.window_start == "random"
    ds.rng = _RecordDraws()
    ds[0]
    ds[0]
    assert ds.rng.drawn == [(0, 0 + 8 - 3 + 1)] * 2


def test_indexed_dataset_window_start_first_starts_at_window_start(fp_test_dataset: Path, mock_csv: str) -> None:
    """With `window_start="first"`, a sample shorter than `time_depth` starts at the
    indexed `t` on every access, without drawing from the dataset's rng."""
    kwargs = _short_sample_kwargs(fp_test_dataset, mock_csv)
    fixed = SourceDataIndexedDataset(**kwargs, time_depth=8, window_start="first")
    exact = SourceDataIndexedDataset(**kwargs, time_depth=3)  # steps == time_depth: starts at `t`
    fixed.rng = _NoDraws()
    for i in range(len(fixed)):
        for key in ("input", "target"):
            assert torch.equal(fixed[i][key], exact[i][key])


@pytest.mark.parametrize("window_start", ["random", "first"])
def test_indexed_dataset_window_start_no_offset_when_sample_fills_window(
    fp_test_dataset: Path, mock_csv: str, window_start: str
) -> None:
    """A sample exactly `time_depth` long starts at its window's first step whatever the value."""
    ds = SourceDataIndexedDataset(
        **_short_sample_kwargs(fp_test_dataset, mock_csv), time_depth=3, window_start=window_start
    )
    ds.rng = _NoDraws()
    ds[0]


def test_indexed_dataset_sample_longer_than_window_still_only_warns(
    fp_test_dataset: Path, mock_csv: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """A sample longer than `time_depth` prints the same warning as before and doesn't raise."""
    SourceDataIndexedDataset(**_short_sample_kwargs(fp_test_dataset, mock_csv), time_depth=2)
    assert "Warning: requested steps (3) > sampled time window (2)" in capsys.readouterr().out


def test_indexed_dataset_rejects_unknown_window_start(mock_csv: str) -> None:
    with pytest.raises(ValueError, match="window_start must be one of"):
        SourceDataIndexedDataset(
            zarr_path="does-not-exist.zarr",
            index_path=mock_csv,
            standard_names=["rainfall_flux"],
            input_steps=2,
            forecast_steps=1,
            time_depth=8,
            window_start="last",
        )


def test_config_without_window_start_builds_datasets_as_before(fp_test_dataset: Path, tmp_path: Path) -> None:
    """The default experiment config doesn't set `window_start`: its data module passes
    nothing to the factory, and every split's samples start at a random offset in their
    window, drawn on every access, as before the option existed."""
    index_path = tmp_path / "index.csv"
    pd.DataFrame({"t": np.arange(0, 89, 4), "x": 600, "y": 600}).to_csv(index_path, index=False)

    cfg = training_experiment.as_buildable()
    assert "window_start" not in cfg.data.__arguments__
    factory = cfg.data.dataset_factory
    factory.zarr_path = str(fp_test_dataset.absolute())
    factory.index_path = str(index_path)
    factory.standard_names = ["rainfall_flux"]
    factory.input_steps, factory.forecast_steps, factory.time_depth = 2, 2, 8
    factory.width = factory.height = 16
    cfg.data.splits = {
        "time": {
            "train": ("2010-01-01T00:00", "2010-01-01T11:59"),
            "val": ("2010-01-01T12:00", "2010-01-01T17:59"),
            "test": ("2010-01-01T18:00", "2010-01-02T00:45"),
        }
    }
    # the base selectors need index statistics that this csv index doesn't have
    cfg.data.train_selector = None
    cfg.data.eval_selector = None

    dm = fdl.build(cfg.data)
    dm.setup()
    for ds in (dm.train_dataset, dm.val_dataset, dm.test_dataset):
        assert len(ds) > 0
        assert ds.window_start == "random"
        ds.rng = _RecordDraws()
        ds[0]
        t0 = int(ds.candidates["t"].iloc[0])
        assert ds.rng.drawn == [(t0, t0 + 8 - 4 + 1)]
