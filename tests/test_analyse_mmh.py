"""Tests for ``examples/scripts/analyse_mmh.py``."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

_SCRIPT = Path(__file__).parents[1] / "examples" / "scripts" / "analyse_mmh.py"
_spec = importlib.util.spec_from_file_location("analyse_mmh", _SCRIPT)
am = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(am)


def _fake_run(path: Path, name: str, model_offset: float, rng: np.random.Generator) -> None:
    """Score files as verify_mmh.py writes them, with the same references in every run."""
    path.mkdir(parents=True)
    lead = (np.arange(1, 4) * np.timedelta64(10, "m")).astype("timedelta64[ns]")
    init = pd.date_range("2025-01-01", periods=20, freq="D").values
    sources = [name, "persistence", "always_dry"]
    for group in ("all", "wet_ge0.1", "wet_ge1"):
        ref = np.random.default_rng(1).uniform(0.05, 0.1, size=(2, len(init), len(lead)))
        model = ref[0] + model_offset + rng.normal(0, 1e-3, size=ref[0].shape)
        values = np.stack([model, ref[0], ref[1]])
        ds = xr.Dataset(
            {
                "crps.tp": (("forecast_source", "init_time", "lead_time"), values),
                "mae.tp": (("forecast_source", "init_time", "lead_time"), values),
                "crps_pooled.tp": (("forecast_source", "lead_time"), values.mean(1)),
                "mae_pooled.tp": (("forecast_source", "lead_time"), values.mean(1)),
            },
            coords={"forecast_source": sources, "init_time": init, "lead_time": lead},
        )
        ds.to_netcdf(path / f"scores_mmh_{group}.nc")
    summary = {
        "n_cases": len(init),
        "n_crops": 100,
        "ensemble_size": 10,
        "precision": "bf16",
        "lead_min": [10, 20, 30],
        "wet_freq_obs": [0.05, 0.05, 0.05],
        "wet_freq_persistence": [0.05, 0.05, 0.05],
        "wet_freq_fc_ensmean": [0.06, 0.2, 0.5],
        "fc_ensmean_on_obs_dry_mm_h": [0.01, 0.1, 0.5],
    }
    (path / "summary.json").write_text(json.dumps(summary))


def test_analyse_writes_tables_verdicts_and_figures(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    _fake_run(tmp_path / "good", "good", -0.03, rng)
    _fake_run(tmp_path / "bad", "bad", +0.5, rng)
    out = tmp_path / "out"

    am.main(["--run", f"good={tmp_path / 'good'}", "--run", f"bad={tmp_path / 'bad'}", "--out-dir", str(out)])

    df = pd.read_csv(out / "scores_table_long.csv")
    crps = df[(df.metric == "crps") & (df.pixels == "all") & (df.reference == "persistence")]
    assert (crps[crps.checkpoint == "good"].diff_hi < 0).all()
    assert (crps[crps.checkpoint == "bad"].diff_lo > 0).all()
    verdicts = (out / "crps_verdicts.md").read_text()
    assert "| good | all | persistence | yes | yes | yes |" in verdicts
    assert "| bad | all | always-dry | no | no | no |" in verdicts
    assert "Mean forecast (ensemble mean, mm/h) on observed-dry pixels" in (out / "pixel_stats.md").read_text()
    for name in ("crps_vs_lead_all.png", "wet_area_fraction.png", "fc_on_obs_dry.png"):
        assert (out / "figures" / name).stat().st_size > 0


def test_analyse_refuses_runs_on_different_cases(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    _fake_run(tmp_path / "a", "a", 0.0, rng)
    _fake_run(tmp_path / "b", "b", 0.0, rng)
    ds = xr.load_dataset(tmp_path / "b" / "scores_mmh_all.nc")
    ds["crps.tp"].loc[{"forecast_source": "persistence"}] += 1.0
    ds.to_netcdf(tmp_path / "b" / "scores_mmh_all.nc")

    with pytest.raises(ValueError, match="not scored on the same cases"):
        am.analyse({"a": tmp_path / "a", "b": tmp_path / "b"}, tmp_path / "out", n_boot=50)


def test_parse_runs_requires_label_and_dir() -> None:
    assert am.parse_runs(["B0 5k=/x/y"]) == {"B0 5k": Path("/x/y")}
    with pytest.raises(ValueError, match="LABEL=DIR"):
        am.parse_runs(["/x/y"])
