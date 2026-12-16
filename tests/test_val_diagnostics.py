"""Tests for the pure helpers in ``examples/scripts/val_diagnostics.py``."""

import copy
import importlib.util
from pathlib import Path

import fiddle as fdl
import numpy as np
import pandas as pd
import pytest
import pytorch_lightning as pl
import torch

from mlcast.data.source_data.sampling import StridedSelector, UniformSelector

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


@pytest.fixture
def tiny_cfg(fp_test_dataset: Path, tmp_path: Path):
    """A small indexed-dataset config on the Italian test zarr, plus a 1-step checkpoint."""
    import fiddle as fdl
    import pyarrow as pa
    import pyarrow.parquet as pq
    import pytorch_lightning as pl

    from mlcast.config import training_experiment
    from mlcast.data.source_data.sampling import UniformSelector
    from mlcast.data.source_data.sampling.sampling_index_spec import SamplingParameters, build_schema

    meta = SamplingParameters(
        zarr_path=str(fp_test_dataset),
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
    t = np.arange(0, 96, dtype=np.int32)
    rng = np.random.default_rng(0)
    table = pa.table(
        {
            "t": pa.array(t, pa.int32()),
            "x": pa.array(np.full(len(t), 600), pa.int32()),
            "y": pa.array(np.full(len(t), 600), pa.int32()),
            "nan_count": pa.array(np.zeros(len(t)), pa.int32()),
            "sum": pa.array(rng.random(len(t)), pa.float32()),
            "mean": pa.array(rng.random(len(t)), pa.float32()),
            "frac_wet": pa.array(rng.random(len(t)), pa.float32()),
        },
        schema=build_schema(meta),
    )
    index_path = tmp_path / "index.parquet"
    pq.write_table(table, index_path)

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
        vd.parse_args(["--check", "checkpoints", "--checkpoint", ckpt, "--n-windows", "6", "--bins", "2"])
    )
    assert list(table["forecast"]) == [ckpt, "persistence", "always-dry"]
    assert table.shape[1] == 1 + 1 + 2 + 1  # forecast, all, two `mean` bins, trainlike
    assert table.columns[-1].startswith("trainlike")
    assert np.all(np.isfinite(table.drop(columns="forecast").to_numpy(dtype=float)))

    no_refs = vd.check_checkpoints(
        vd.parse_args(
            ["--check", "checkpoints", "--checkpoint", ckpt, "--n-windows", "6", "--bins", "2", "--no-references"]
        )
    )
    assert list(no_refs["forecast"]) == [ckpt]

    out = Path(ckpt).parent / "bins.csv"
    bins = vd.check_bins(
        vd.parse_args(
            ["--check", "bins", "--checkpoint", ckpt, "--bin-edges", "0.5", "--per-bin", "4", "--out", str(out)]
        )
    )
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
