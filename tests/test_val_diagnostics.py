"""Tests for the pure helpers in ``examples/scripts/val_diagnostics.py``."""

import copy
import importlib.util
from pathlib import Path

import fiddle as fdl
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import pytorch_lightning as pl
import torch

from mlcast.config import training_experiment
from mlcast.data.source_data.sampling import StridedSelector, UniformSelector, wet_fraction_column
from mlcast.data.source_data.sampling.sampling_index_spec import SamplingParameters, build_schema

_SCRIPT = Path(__file__).parents[1] / "examples" / "scripts" / "val_diagnostics.py"
_spec = importlib.util.spec_from_file_location("val_diagnostics", _SCRIPT)
vd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vd)


def test_coverage_of_head_counts_days_and_months():
    # 10-minute windows from 1 Jan 2024: 144 per day
    times = pd.date_range("2024-01-01", periods=144 * 40, freq="10min")
    cov = vd.coverage_of_head(times, [144, 144 * 3])

    assert list(cov["n_windows"]) == [144, 432, 144 * 40]
    assert list(cov["n_days"]) == [1, 3, 40]
    assert list(cov["n_months"]) == [1, 1, 2]
    assert cov["first"].iloc[0] == pd.Timestamp("2024-01-01")
    assert cov["last"].iloc[1] == pd.Timestamp("2024-01-03 23:50")


def test_coverage_of_head_caps_at_full_length():
    times = pd.date_range("2024-01-01", periods=10, freq="D")
    cov = vd.coverage_of_head(times, [100])
    assert list(cov["n_windows"]) == [10, 10]


def test_describe_stats_skips_missing_columns():
    a = pd.DataFrame({"mean": [0.0, 1.0, 2.0, 3.0], "frac_wet": [0.0, 0.0, 0.5, 1.0]})
    b = pd.DataFrame({"mean": [5.0, 5.0]})
    out = vd.describe_stats({"a": a, "b": b})

    assert set(out.index) == {("a", "mean"), ("a", "frac_wet"), ("b", "mean")}
    assert out.loc[("a", "frac_wet"), "frac_zero"] == pytest.approx(0.5)
    assert out.loc[("a", "mean"), "mean"] == pytest.approx(1.5)
    assert out.loc[("b", "mean"), "n"] == 2


@pytest.mark.parametrize("n_total,n_windows", [(10_000, 2000), (2000, 2000), (50, 2000), (7, 3)])
def test_strided_positions_span_whole_range(n_total, n_windows):
    pos = vd.strided_positions(n_total, n_windows)

    assert len(pos) == min(n_total, n_windows)
    assert pos[0] == 0 and pos[-1] == n_total - 1
    assert np.all(np.diff(pos) > 0)


def test_quantile_bins_partition_by_value():
    rng = np.random.default_rng(0)
    values = rng.random(301)
    bins = vd.quantile_bins(values, 3)

    assert sorted(np.concatenate(bins).tolist()) == list(range(301))
    assert [len(b) for b in bins] == [101, 100, 100]
    assert values[bins[0]].max() <= values[bins[1]].min()
    assert values[bins[1]].max() <= values[bins[2]].min()


def test_quantile_bins_with_ties_are_balanced():
    values = np.zeros(10)  # e.g. many completely dry windows
    bins = vd.quantile_bins(values, 2)
    assert [len(b) for b in bins] == [5, 5]


def test_with_val_window_start_changes_val_only() -> None:
    cfg = vd.build_config(vd.parse_args(["--check", "coverage"]))
    vd.with_val_window_start(cfg, "first")
    assert cfg.data.window_start == {"train": "random", "val": "first", "test": "first"}


def test_persistence_repeats_last_frame_for_every_lead_and_member():
    x = torch.arange(2 * 3 * 1 * 4 * 4, dtype=torch.float32).reshape(2, 3, 1, 4, 4)
    out = vd.PersistenceNetwork()(x, steps=5, ensemble_size=3)

    assert out.shape == (2, 5, 3, 4, 4)
    assert torch.equal(out, x[:, -1:].expand(2, 5, 3, 4, 4))


def test_always_dry_is_dry_everywhere():
    x = torch.rand(2, 3, 1, 4, 4)
    out = vd.AlwaysDryNetwork()(x, steps=5, ensemble_size=3)

    assert out.shape == (2, 5, 3, 4, 4)
    assert torch.all(out == vd.DRY_VALUE)


def test_reference_forecasts_score_zero_on_dry_windows():
    """Persistence and always-dry are exact on a window with no rain at all."""
    x = torch.full((2, 3, 1, 8, 8), vd.DRY_VALUE)
    target = torch.full((2, 4, 1, 8, 8), vd.DRY_VALUE)
    for reference in vd.REFERENCE_NETWORKS:
        module = vd.build_module(_tiny_module_cfg(), reference=reference)
        preds = module(x, forecast_steps=4, ensemble_size=3)
        loss = module.criterion(preds, target, torch.ones(2, 1, 1, 8, 8))
        loss = loss[0] if isinstance(loss, tuple) else loss
        assert float(loss) == pytest.approx(0.0, abs=1e-7), reference


def _tiny_module_cfg():
    """Experiment config whose ``pl_module`` uses the DMI training loss (afCRPS, masked)."""
    from mlcast.config import training_experiment

    cfg = training_experiment.as_buildable()
    cfg.pl_module.network.num_blocks = 1
    cfg.pl_module.loss_class = "afcrps"
    cfg.pl_module.ensemble_size = 3
    return cfg


def test_select_trainlike_uses_train_selector():
    from mlcast.data.source_data.sampling import ImportanceSelector

    candidates = pd.DataFrame({"t": np.arange(6), "mean": [-32.0, -32.0, -10.0, 0.0, 5.0, 20.0]})

    class _DM:
        train_selector = ImportanceSelector()

    kept = vd.select_trainlike(_DM(), candidates, seed=0)
    # dBZ means below 0 get a non-positive weight and are never kept (see STATUS)
    assert (kept["mean"] > -1).all()
    assert 20.0 in kept["mean"].to_numpy()

    _DM.train_selector = None
    assert len(vd.select_trainlike(_DM(), candidates, seed=0)) == len(candidates)


def test_build_intensity_bins_fills_each_bin_evenly():
    values = np.array([-32.0] * 10 + [-20.0] * 5 + [3.0] * 3 + [30.0])
    bins = vd.build_intensity_bins(values, edges=[-32.0, 0.0, 20.0], per_bin=4)

    labels = [b[0] for b in bins]
    assert labels == ["<= -32", "(-32, 0]", "(0, 20]", "> 20"]
    sizes = [len(b[3]) for b in bins]
    assert sizes == [4, 4, 3, 1]
    # positions stay inside their bin and are spread over it (first and last member kept)
    assert list(bins[0][3]) == [0, 3, 6, 9]
    for _, lo, hi, pos in bins:
        assert np.all((values[pos] > lo) & (values[pos] <= hi))


def test_build_intensity_bins_skips_empty_bins():
    bins = vd.build_intensity_bins(np.array([-32.0, -32.0]), edges=[-32.0, 0.0], per_bin=10)
    assert [b[0] for b in bins] == ["<= -32"]


def test_read_checkpoint_run_id():
    assert vd.read_checkpoint_run_id("114/abc123/checkpoints/epoch=0-step=5.ckpt") == "abc123"
    assert vd.read_checkpoint_run_id("/x/114/abc123/checkpoints/a.ckpt") == "abc123"
    assert vd.read_checkpoint_run_id("tiny.ckpt") == ""


def test_parse_args_requires_checkpoint_for_gpu_checks():
    with pytest.raises(SystemExit):
        vd.parse_args(["--check", "noise"])
    args = vd.parse_args(["--check", "checkpoints", "--checkpoint", "a.ckpt", "--checkpoint", "b.ckpt"])
    assert args.checkpoint == ["a.ckpt", "b.ckpt"]


# Per-window `frac_wet` of the tiny index, cycled over `t`: one window per coverage bin
# (dry, near-dry, scattered, widespread) in every 4.
TINY_FRAC_WET = (0.0, 5e-4, 0.01, 0.5)
# Intensity class of the tiny index's windows, cycled over `t // 4`, with the shares of
# the wet pixels reaching 1 and 10 mm/h that give it.
TINY_INTENSITY = (("light", 0.05, 0.0), ("moderate", 0.5, 0.001), ("heavy", 0.5, 0.05))


def _tiny_params(zarr_path: str, **overrides: object) -> SamplingParameters:
    """Sampling parameters of a small rain-rate index on the test zarr."""
    fields = dict(
        zarr_path=zarr_path,
        data_var="RR",
        time_var="time",
        start_date="2010-01-01",
        end_date="2010-01-02",
        time_step_minutes=15,
        time_depth=4,
        width=32,
        height=32,
        step_t=1,
        step_x=1,
        step_y=1,
        max_nan=0,
        wet_threshold=0.1,
        data_kind="rainrate",
        units="mm/h",
    )
    return SamplingParameters(**{**fields, **overrides})


def _tiny_frac_wet(t: np.ndarray) -> np.ndarray:
    """The tiny index's ``frac_wet`` at absolute window starts ``t``."""
    return np.asarray(TINY_FRAC_WET)[np.asarray(t) % len(TINY_FRAC_WET)]


def _tiny_intensity(t: np.ndarray) -> np.ndarray:
    """The tiny index's intensity class at absolute window starts ``t`` ("" where dry)."""
    t = np.asarray(t)
    classes = np.array([c for c, _, _ in TINY_INTENSITY], dtype=object)[(t // 4) % len(TINY_INTENSITY)]
    return np.where(_tiny_frac_wet(t) > 0, classes, "")


def _write_tiny_index(path: Path, zarr_path: Path, thresholds: tuple[float, ...] = (), **overrides: object) -> None:
    """Write a 96-window sampling index on the test zarr, with the ``TINY_*`` coverage pattern.

    ``thresholds`` adds the wet fraction per rain-rate threshold (``frac_wet_<thr>``) for
    0.1, 1 and 10 mm/h in the ``TINY_INTENSITY`` pattern (other thresholds get 0).
    """
    meta = _tiny_params(str(zarr_path), wet_fraction_thresholds=thresholds, **overrides)
    t = np.arange(0, 96, dtype=np.int32)
    rng = np.random.default_rng(0)
    frac_wet = _tiny_frac_wet(t)
    columns = {
        "t": t,
        "x": np.full(len(t), 600),
        "y": np.full(len(t), 600),
        "nan_count": np.zeros(len(t)),
        "sum": rng.random(len(t)),
        "mean": rng.random(len(t)),
        "frac_wet": frac_wet,
    }
    shares = np.array([(s1, s10) for _, s1, s10 in TINY_INTENSITY])[(t // 4) % len(TINY_INTENSITY)]
    for thr in thresholds:
        share = {0.1: 1.0, 1.0: shares[:, 0], 10.0: shares[:, 1]}.get(thr, 0.0)
        columns[wet_fraction_column(thr)] = frac_wet * share
    schema = build_schema(meta)
    table = pa.table({name: pa.array(columns[name], schema.field(name).type) for name in schema.names}, schema=schema)
    pq.write_table(table, path)


@pytest.fixture
def tiny_cfg(fp_test_dataset: Path, tmp_path: Path):
    """A small indexed-dataset config on the Italian test zarr, plus a 1-step checkpoint."""
    index_path = tmp_path / "index.parquet"
    _write_tiny_index(index_path, fp_test_dataset)

    cfg = training_experiment.as_buildable()
    f = cfg.data.dataset_factory
    f.zarr_path = str(fp_test_dataset.absolute())
    f.index_path = str(index_path)
    f.standard_names = ["rainfall_flux"]
    f.input_steps, f.forecast_steps, f.time_depth = 2, 2, 6
    f.width = f.height = 32
    cfg.data.splits = {
        "time": {
            "train": ("2010-01-01T00:00", "2010-01-01T11:59"),
            "val": ("2010-01-01T12:00", "2010-01-02T00:45"),
            "test": None,
        }
    }
    cfg.data.eval_selector = fdl.Config(UniformSelector)
    cfg.data.batch_size = 2
    cfg.data.num_workers = 0
    cfg.pl_module.network.num_blocks = 2
    cfg.pl_module.ensemble_size = 2

    module = fdl.build(cfg.pl_module)
    trainer = pl.Trainer(
        max_steps=1, limit_val_batches=0, logger=False, enable_checkpointing=False, default_root_dir=tmp_path
    )
    dm = fdl.build(cfg.data)
    trainer.fit(module, datamodule=dm)
    ckpt = tmp_path / "tiny.ckpt"
    trainer.save_checkpoint(ckpt)
    return cfg, str(ckpt)


def test_checks_run_end_to_end(tiny_cfg, monkeypatch, capsys):
    cfg, ckpt = tiny_cfg
    monkeypatch.setattr(vd, "build_config", lambda args: cfg)

    vd.check_coverage(vd.parse_args(["--check", "coverage", "--head-sizes", "4"]))
    out = capsys.readouterr().out
    assert "val head 4" in out and "train (importance)" in out

    noise = vd.check_noise(
        vd.parse_args(["--check", "noise", "--checkpoint", ckpt, "--repeats", "2", "--limit-batches", "2"])
    )
    # fixed windows and seed: repeats agree exactly
    assert noise["fixed"][0] == pytest.approx(noise["fixed"][1], rel=1e-6)
    assert np.all(np.isfinite(noise["as-training"]))

    table = vd.check_checkpoints(
        vd.parse_args(
            ["--check", "checkpoints", "--checkpoint", ckpt, "--n-windows", "6", "--bins", "2", "--bins-by", "mean"]
        )
    )
    assert list(table["forecast"]) == [ckpt, "persistence", "always-dry"]
    assert table.shape[1] == 1 + 1 + 2 + 1  # forecast, all, two `mean` bins, trainlike
    assert table.columns[2].startswith("mean q1")
    assert table.columns[-1].startswith("trainlike")
    assert np.all(np.isfinite(table.drop(columns="forecast").to_numpy(dtype=float)))

    no_refs = vd.check_checkpoints(
        vd.parse_args(
            ["--check", "checkpoints", "--checkpoint", ckpt, "--n-windows", "6", "--bins", "2", "--no-references"]
            + ["--bins-by", "mean"]
        )
    )
    assert list(no_refs["forecast"]) == [ckpt]

    out = Path(ckpt).parent / "bins.csv"
    bins = vd.check_bins(
        vd.parse_args(
            ["--check", "bins", "--checkpoint", ckpt, "--bin-edges", "0.5", "--per-bin", "4", "--out", str(out)]
            + ["--bins-by", "mean"]
        )
    )
    assert (bins["statistic"] == "mean").all()
    assert out.exists()
    assert set(bins["forecast"]) == {ckpt, "persistence", "always-dry"}
    assert set(bins["bin"]) == {"<= 0.5", "> 0.5"}
    assert (bins.loc[bins["forecast"] == ckpt, "global_step"] == 1).all()
    assert bins["global_step"][bins["forecast"] == "persistence"].isna().all()
    assert np.all(np.isfinite(bins["val_loss"]))
    assert (bins["n_windows"] <= 4).all()


def test_build_config_applies_overrides():
    args = vd.parse_args(["--check", "coverage", "--batch-size", "24", "--num-workers", "2"])
    cfg = vd.build_config(args)

    assert cfg.data.batch_size == 24
    assert cfg.data.num_workers == 2
    assert cfg.data.dataset_factory.forecast_steps == 12
    assert cfg.pl_module.ensemble_size == 10
    assert cfg.pl_module.loss_class == "afcrps"


def test_build_config_restores_the_october_val_set() -> None:
    """The DMI config's fixed val set is switched off: the checks draw their own subsets
    from the whole (10%) val set, and `coverage`/`noise` describe the October behaviour."""
    cfg = vd.build_config(vd.parse_args(["--check", "coverage"]))
    assert cfg.data.eval_selector.__fn_or_cls__ is UniformSelector
    assert cfg.data.eval_selector.keep_fraction == 0.1
    assert cfg.data.window_start["val"] == "random"
    assert cfg.pl_module.val_seed is None


def test_training_val_matches_check_checkpoints_all_column(tiny_cfg: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """A training run's validation with the DMI config's settings (a strided eval selector
    over the uniform one, `window_start` "first" for val, `val_seed`) scores the same windows,
    and gets the same `val_loss`, as the `all` column of `--check checkpoints`."""
    cfg, ckpt = tiny_cfg
    n_windows, seed = 6, 0
    monkeypatch.setattr(vd, "build_config", lambda args: cfg)
    table = vd.check_checkpoints(
        vd.parse_args(
            ["--check", "checkpoints", "--checkpoint", ckpt, "--n-windows", str(n_windows), "--seed", str(seed)]
            + ["--bins", "2", "--no-references"]
        )
    )

    # what `--check checkpoints` scores as "all"
    dm = fdl.build(vd.with_val_window_start(copy.deepcopy(cfg), "first").data)
    dm.setup("validate")
    script_times = vd.window_start_times(dm.val_dataset)[vd.strided_positions(len(dm.val_dataset), n_windows)]

    # the DMI config's validation, as a training run does it
    train_cfg = copy.deepcopy(cfg)
    train_cfg.data.eval_selector = fdl.Config(StridedSelector, n_windows=n_windows, base=train_cfg.data.eval_selector)
    train_cfg.data.window_start = {"train": "random", "val": "first", "test": "first"}
    train_cfg.pl_module.val_seed = seed
    train_dm = fdl.build(train_cfg.data)
    train_dm.setup("validate")
    assert train_dm.val_dataset.window_start == "first"
    assert train_dm.val_dataset.steps < train_dm.val_dataset.dt  # so the window start matters
    assert list(vd.window_start_times(train_dm.val_dataset)) == list(script_times)

    module = fdl.build(train_cfg.pl_module)
    # same device as `vd.score` ("auto"): CPU and GPU give slightly different losses
    trainer = pl.Trainer(accelerator="auto", devices=1, logger=False, enable_checkpointing=False)
    torch.manual_seed(123)  # whatever state training left the generators in
    (metrics,) = trainer.validate(module, datamodule=train_dm, ckpt_path=ckpt, verbose=False)
    assert float(metrics["val_loss"]) == pytest.approx(table["all"].iloc[0], rel=1e-6)


# --- H1's coverage bins -------------------------------------------------------------------

COVERAGE_LABELS = ["dry", "near-dry", "scattered", "widespread"]
SPLIT_LABELS = [
    "dry",
    "near-dry",
    "scattered",
    "scattered light",
    "scattered moderate",
    "scattered heavy",
    "widespread",
    "widespread light",
    "widespread moderate",
    "widespread heavy",
]


def test_coverage_bins_edges() -> None:
    """dry is exactly 0, near-dry (0, 1e-3), scattered [1e-3, 0.1), widespread [0.1, 1]."""
    frac_wet = np.array([0.0, 1e-9, 9.99e-4, 1e-3, 0.0999, 0.1, 1.0, 0.0], dtype=np.float32)
    bins = vd.coverage_bins(pd.DataFrame({"frac_wet": frac_wet}))

    assert list(bins) == COVERAGE_LABELS
    assert {label: list(pos) for label, (_, _, pos) in bins.items()} == {
        "dry": [0, 7],
        "near-dry": [1, 2],
        "scattered": [3, 4],
        "widespread": [5, 6],
    }
    assert bins["widespread"][:2] == (0.1, np.inf)


def test_intensity_class_thresholds() -> None:
    """heavy: >= 1% of wet pixels at 10 mm/h; light: not heavy and < 10% at 1 mm/h."""
    stats = pd.DataFrame(
        {
            "frac_wet_0p1": [0.2, 0.2, 0.2, 0.2, 0.2, 0.0],
            "frac_wet_1": [0.01, 0.03, 0.1, 0.1, 0.0, 0.0],
            "frac_wet_10": [0.0, 0.0, 0.0019, 0.0021, 0.0021, 0.0],
        }
    )
    assert list(vd.intensity_class(stats)) == ["light", "moderate", "moderate", "heavy", "heavy", ""]


def test_coverage_bins_split_by_intensity() -> None:
    t = np.arange(48)
    stats = pd.DataFrame({"frac_wet": _tiny_frac_wet(t)})
    shares = np.array([(s1, s10) for _, s1, s10 in TINY_INTENSITY])[(t // 4) % 3]
    stats["frac_wet_0p1"] = stats["frac_wet"]
    stats["frac_wet_1"] = stats["frac_wet"] * shares[:, 0]
    stats["frac_wet_10"] = stats["frac_wet"] * shares[:, 1]
    bins = vd.coverage_bins(stats)

    assert list(bins) == SPLIT_LABELS
    expected = _tiny_intensity(t)
    for label in ("scattered", "widespread"):
        parent = bins[label][2]
        children = [bins[f"{label} {c}"][2] for c in vd.INTENSITY_CLASSES]
        assert sorted(np.concatenate(children).tolist()) == parent.tolist()  # a partition
        for cls, pos in zip(vd.INTENSITY_CLASSES, children, strict=True):
            assert len(pos) == 4 and (expected[pos] == cls).all()


@pytest.mark.parametrize(
    "overrides",
    [
        {},  # rain rate, 0.1 mm/h
        {"data_kind": "reflectivity", "units": "dBZ", "stat_units": "dBZ", "wet_threshold": 7.0},  # old DMI index
        {
            "data_kind": "reflectivity",
            "units": "dBZ",
            "stat_units": "mm/h",
            "zr_a": 200.0,
            "zr_b": 1.6,
            "zr_dbz_floor": 0.0,
        },
    ],
)
def test_check_coverage_threshold_accepts_0p1_mmh_or_7_dbz(overrides: dict) -> None:
    vd.check_coverage_threshold(_tiny_params("x.zarr", **overrides), "index.parquet")


@pytest.mark.parametrize(
    "overrides",
    [
        {"wet_threshold": 0.2},
        {"wet_threshold": 0.0},
        {"data_kind": "reflectivity", "units": "dBZ", "stat_units": "dBZ", "wet_threshold": 0.1},
    ],
)
def test_check_coverage_threshold_refuses_other_thresholds(overrides: dict) -> None:
    with pytest.raises(ValueError, match="coverage bins"):
        vd.check_coverage_threshold(_tiny_params("x.zarr", **overrides), "index.parquet")


def test_check_coverage_threshold_refuses_index_without_metadata() -> None:
    with pytest.raises(ValueError, match="no sampling-index metadata"):
        vd.check_coverage_threshold(None, "index.csv")


def test_intensity_columns_need_all_three_thresholds() -> None:
    columns = {wet_fraction_column(t) for t in (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)}
    full = _tiny_params("x.zarr", wet_fraction_thresholds=(0.1, 0.3, 1.0, 3.0, 10.0, 30.0))
    assert vd.intensity_columns(full, columns) == ("frac_wet_0p1", "frac_wet_1", "frac_wet_10")
    assert vd.intensity_columns(full, columns - {"frac_wet_10"}) == ()  # recorded but not in the file
    assert vd.intensity_columns(_tiny_params("x.zarr", wet_fraction_thresholds=(0.1, 1.0)), columns) == ()
    assert vd.intensity_columns(_tiny_params("x.zarr"), set()) == ()  # an index before schema v3


def test_lookup_index_columns_matches_on_t_x_y() -> None:
    rng = np.random.default_rng(1)
    index = pd.DataFrame(
        {"t": np.repeat(np.arange(5), 4), "x": np.tile([0, 16, 0, 16], 5), "y": np.tile([0, 0, 16, 16], 5)}
    )
    index["frac_wet"] = np.arange(len(index)) / 100
    index = index.iloc[rng.permutation(len(index))].reset_index(drop=True)
    candidates = pd.DataFrame({"t": [4, 0, 2], "x": [16, 0, 0], "y": [16, 0, 16], "mean": [1.0, 2.0, 3.0]})

    out = vd.lookup_index_columns(candidates, index, ["frac_wet"])
    assert list(out["frac_wet"]) == [0.19, 0.0, 0.10]

    with pytest.raises(ValueError, match="1 of 1 windows are not in the sampling index"):
        vd.lookup_index_columns(pd.DataFrame({"t": [9], "x": [0], "y": [0]}), index, ["frac_wet"])


@pytest.fixture
def tiny_cfg_thresholds(tiny_cfg: tuple, fp_test_dataset: Path, tmp_path: Path) -> tuple:
    """``tiny_cfg`` on an index with the wet fraction per rain-rate threshold (schema v3 and later)."""
    cfg, ckpt = tiny_cfg
    cfg = copy.deepcopy(cfg)
    index_path = tmp_path / "index_thresholds.parquet"
    _write_tiny_index(index_path, fp_test_dataset, thresholds=(0.1, 0.3, 1.0, 3.0, 10.0, 30.0))
    cfg.data.dataset_factory.index_path = str(index_path)
    return cfg, ckpt


def test_window_coverage_stats_match_the_index(tiny_cfg_thresholds: tuple) -> None:
    """The val windows (`t` rebased onto the val period) get their own index rows' statistics."""
    cfg, _ = tiny_cfg_thresholds
    dm = fdl.build(vd.with_val_window_start(copy.deepcopy(cfg), "first").data)
    dm.setup("validate")
    val = dm.val_dataset
    stats = vd.window_coverage_stats(val, cfg.data.dataset_factory.index_path)

    t_abs = val.candidates["t"].to_numpy() + val._time_index_slice.start
    assert val._time_index_slice.start > 0  # so the rebasing is tested
    assert list(stats.columns) == ["frac_wet", *vd.INTENSITY_COLUMNS]
    np.testing.assert_allclose(stats["frac_wet"], _tiny_frac_wet(t_abs), rtol=1e-6)
    assert list(vd.intensity_class(stats)) == list(_tiny_intensity(t_abs))


def test_check_checkpoints_coverage_bins(
    tiny_cfg_thresholds: tuple, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """Coverage bins (split by intensity) for the model and both references; "all" as with the October bins."""
    cfg, ckpt = tiny_cfg_thresholds
    monkeypatch.setattr(vd, "build_config", lambda args: cfg)
    argv = ["--check", "checkpoints", "--checkpoint", ckpt]  # all (about 46) val windows
    table = vd.check_checkpoints(vd.parse_args(argv))

    assert list(table["forecast"]) == [ckpt, "persistence", "always-dry"]
    assert list(table.columns[1:-1]) == ["all", *SPLIT_LABELS]
    assert table.columns[-1].startswith("trainlike")
    assert np.all(np.isfinite(table.drop(columns="forecast").to_numpy(dtype=float)))
    out = capsys.readouterr().out
    assert "Windows per bin (fixed uniform subset," in out
    assert "scattered heavy" in out

    october = vd.check_checkpoints(vd.parse_args(argv + ["--bins-by", "mean"]))
    pd.testing.assert_series_equal(table["all"], october["all"])
    pd.testing.assert_series_equal(table.iloc[:, -1], october.iloc[:, -1], check_names=False)


def test_check_checkpoints_four_bins_without_threshold_columns(
    tiny_cfg: tuple, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    cfg, ckpt = tiny_cfg
    monkeypatch.setattr(vd, "build_config", lambda args: cfg)
    table = vd.check_checkpoints(
        vd.parse_args(
            ["--check", "checkpoints", "--checkpoint", ckpt, "--n-windows", "8", "--no-references"]
            + ["--min-bin-windows", "3"]
        )
    )
    assert list(table.columns[1:-1]) == ["all", *COVERAGE_LABELS]
    out = capsys.readouterr().out
    assert "Windows per bin (fixed uniform subset, 8 windows)" in out


def test_check_bins_coverage(tiny_cfg_thresholds: tuple, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg, ckpt = tiny_cfg_thresholds
    monkeypatch.setattr(vd, "build_config", lambda args: cfg)
    out = tmp_path / "bins.csv"
    bins = vd.check_bins(vd.parse_args(["--check", "bins", "--checkpoint", ckpt, "--per-bin", "3", "--out", str(out)]))

    assert out.exists()
    assert set(bins["forecast"]) == {ckpt, "persistence", "always-dry"}
    assert list(bins.loc[bins["forecast"] == ckpt, "bin"]) == SPLIT_LABELS
    assert (bins["statistic"] == "frac_wet").all()
    assert (bins["n_windows"] <= 3).all()
    assert np.all(np.isfinite(bins["val_loss"]))
    near_dry = bins[(bins["forecast"] == ckpt) & (bins["bin"] == "near-dry")].iloc[0]
    assert (near_dry["lower"], near_dry["upper"]) == (0.0, vd.NEAR_DRY_MAX)


def test_coverage_bins_stop_on_another_wet_threshold(
    tiny_cfg: tuple, fp_test_dataset: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg, ckpt = tiny_cfg
    cfg = copy.deepcopy(cfg)
    index_path = tmp_path / "index_0p5.parquet"
    _write_tiny_index(index_path, fp_test_dataset, wet_threshold=0.5)
    cfg.data.dataset_factory.index_path = str(index_path)
    monkeypatch.setattr(vd, "build_config", lambda args: cfg)

    for check in ("checkpoints", "bins"):
        with pytest.raises(ValueError, match="above 0.5 mm/h"):
            vd.main(["--check", check, "--checkpoint", ckpt, "--out", str(tmp_path / "x.csv")])
    # the October bins don't need the wet threshold
    table = vd.check_checkpoints(
        vd.parse_args(["--check", "checkpoints", "--checkpoint", ckpt, "--bins-by", "mean", "--no-references"])
    )
    assert np.isfinite(table["all"].iloc[0])
