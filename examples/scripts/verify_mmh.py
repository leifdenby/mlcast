"""Verify an mlcast checkpoint of a reflectivity run in mm/h on its test split.

``verify-trained-model`` (mlcast-verification-tools) scores reflectivity data in dBZ
only (no Z-R conversion) and has no always-dry or wet-pixel scores. This script runs
the tool's own pipeline (run config loading, the test split's crops as with
``--crops``, model loading, bf16 autocast, de-normalisation, crops cut out of the
full-domain forecast, and its ``ScoreAccumulator`` CRPS/MAE kernels pooled per init
time) and only adds, before scoring:

- conversion of forecast, observation and persistence from dBZ (clipped to
  ``[dbz_floor, dbz_ceiling]`` by the tool) to mm/h with mlcast's Marshall-Palmer
  constants (Z = 200 R^1.6, <= ``dbz_floor`` -> 0);
- zeroing of values below 0.04 mm/h (the model outputs 0 dBZ, about 0.037 mm/h, for
  no rain);
- an always-dry reference (0 mm/h everywhere) next to persistence;
- wet-pixel CRPS/MAE: the same scores on the pixels whose observation is at or above
  0.1 mm/h, and separately 1 mm/h;
- per lead time, pooled over all scored pixels: the forecast wet fraction (ensemble
  mean >= 0.1 mm/h) against the observed and persistence wet fractions, and the mean
  forecast intensity (ensemble mean, mm/h) on observed-dry pixels (obs < 0.1 mm/h);
- the tool's own dBZ scores of model and persistence, to cross-check against
  ``verify-trained-model --crops`` on the same cases.

Frame alignment (checked in verify-b0-checks, 2026-12-23): the tool's case for init
time t0 has inputs t0 - 50 min .. t0, forecast lead k is scored against the frame at
t0 + k * 10 min, and persistence is the frame at t0 (checked against the Zarr read by
time label; training also pairs model output k with the frame k + 1 steps after the
last input). On B0's step-83k checkpoint, scoring against observations one step
earlier or later is clearly worse at 10-30 min (CRPS +31% / +44% at 10 min);
persistence scored one step earlier has zero error at 10 min.

The test crops are the run's test split as the tool reads it
(``_mlcast_core.split_crops``): every crop starts at its index window's first step
(offset 0, no random offset), whatever ``window_start`` the run config has.

Usage
-----
Install mlcast with the GPU and dev extras (``uv sync --extra gpu-cu128 --extra dev``)
and run on a machine with the run's data and checkpoints. B0's step-83k numbers of
verify-b0 (500 init times of 2025, 10 members, seed 0) are reproduced with::

    uv run python examples/scripts/verify_mmh.py \\
        --config ~/git-repos/mlcast/.mlcast-resume/52dd4f17fad94d2eb0ac8489c234f6c2/config/config.yaml \\
        --checkpoint ~/git-repos/mlcast/114/52dd4f17fad94d2eb0ac8489c234f6c2/checkpoints/epoch=0-step=83299.ckpt \\
        --name B0-step83299 --out-dir results/B0-step83299 --max-cases 500

and the tables and figures of several such runs with ``examples/scripts/analyse_mmh.py``.
With ``--crops``, bf16 and 10 members it takes about 8.5 s per init time on an H100
(500 init times: about 71 min).

Outputs in ``--out-dir``: ``scores_mmh_{all,wet_ge0.1,wet_ge1}.nc`` (per init time and
lead time, sources model, ``persistence`` and ``always_dry``, plus pixel-pooled
``crps_pooled.tp``/``mae_pooled.tp``), ``scores_dbz.nc`` (the tool's dBZ scores) and
``summary.json`` (cases, timing, and the wet fractions and dry-pixel intensity per lead
time).
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time

import numpy as np
import torch
import xarray as xr
from loguru import logger
from mlcast_verification_tools.accumulator import ScoreAccumulator, merge_sources
from mlcast_verification_tools.integrations import _mlcast_core as core

#: Rain rates below this (mm/h) are set to 0 before scoring.
ZERO_MMH = 0.04
#: Observed rain rate (mm/h) at or above which a pixel is wet.
WET_MMH = 0.1
#: Thresholds (mm/h) of the wet-pixel score sets.
WET_THRESHOLDS = (0.1, 1.0)
#: Sums accumulated per lead time by :func:`pixel_stats`.
STAT_KEYS = ("n", "obs_wet", "fc_wet", "pers_wet", "n_obs_dry", "fc_on_obs_dry")


def dbz_to_mmh(x: torch.Tensor, scaling, zero_below: float = ZERO_MMH) -> torch.Tensor:
    """
    Convert reflectivity (dBZ) to rain rate (mm/h) as scored here.

    Uses the inverse Marshall-Palmer relation ``R = 10 ** ((dBZ - 10 log10(a)) / (10 b))``
    with the constants of `scaling`; values at or below ``scaling.dbz_floor`` become 0,
    and so do rates below `zero_below`.

    Parameters
    ----------
    x : torch.Tensor
        Reflectivity in dBZ, any shape.
    scaling : mlcast.data.normalization.ReflectivityScaling
        Provides ``a``, ``b`` and ``dbz_floor``.
    zero_below : float
        Rates below this (mm/h) are set to 0.

    Returns
    -------
    torch.Tensor
        Rain rate in mm/h, same shape, dtype and device as `x`.
    """
    rate = torch.pow(10.0, (x - 10.0 * math.log10(scaling.a)) / (10.0 * scaling.b))
    rate = torch.where(x <= scaling.dbz_floor, torch.zeros_like(rate), rate)
    return torch.where(rate < zero_below, torch.zeros_like(rate), rate)


def pixel_stats(
    fc: torch.Tensor,
    obs: torch.Tensor,
    pers: torch.Tensor,
    mask: torch.Tensor,
    wet: float = WET_MMH,
) -> dict[str, np.ndarray]:
    """
    Per-lead-time pixel counts and sums for the wet fractions and the dry-pixel intensity.

    Parameters
    ----------
    fc : torch.Tensor
        Forecast ``(B, T, M, H, W)`` in mm/h.
    obs : torch.Tensor
        Observation ``(B, T, H, W)`` in mm/h.
    pers : torch.Tensor
        Persistence forecast ``(B, T, 1, H, W)`` in mm/h.
    mask : torch.Tensor
        Boolean ``(B, H, W)``, True where a pixel is scored.
    wet : float
        Rain rate (mm/h) at or above which a pixel counts as wet.

    Returns
    -------
    dict of str to np.ndarray
        Arrays of length T (float64): ``n`` scored pixels, ``obs_wet``/``fc_wet``/
        ``pers_wet`` wet pixels in the observation, the ensemble mean and persistence,
        ``n_obs_dry`` observed-dry pixels (obs < `wet`) and ``fc_on_obs_dry`` the sum of
        the ensemble-mean forecast (mm/h) over them. Add them up over batches and
        finish with :func:`finish_stats`.
    """
    m = mask[:, None].expand_as(obs)
    fc_mean = fc.mean(dim=2)
    obs_dry = m & (obs < wet)

    def count(x: torch.Tensor) -> np.ndarray:
        return x.sum(dim=(0, 2, 3)).double().cpu().numpy()

    return {
        "n": count(m),
        "obs_wet": count((obs >= wet) & m),
        "fc_wet": count((fc_mean >= wet) & m),
        "pers_wet": count((pers[:, :, 0] >= wet) & m),
        "n_obs_dry": count(obs_dry),
        "fc_on_obs_dry": count(torch.where(obs_dry, fc_mean, torch.zeros_like(fc_mean))),
    }


def finish_stats(sums: dict[str, np.ndarray]) -> dict[str, list[float]]:
    """
    Turn the summed :func:`pixel_stats` into fractions and means per lead time.

    Parameters
    ----------
    sums : dict of str to np.ndarray
        Sums of :func:`pixel_stats` over all batches.

    Returns
    -------
    dict of str to list of float
        ``wet_freq_obs``, ``wet_freq_fc_ensmean`` and ``wet_freq_persistence`` (share of
        scored pixels that are wet), ``dry_freq_obs`` (share observed dry) and
        ``fc_ensmean_on_obs_dry_mm_h`` (mean ensemble-mean forecast on observed-dry
        pixels, mm/h). NaN where there are no pixels.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        return {
            "wet_freq_obs": (sums["obs_wet"] / sums["n"]).tolist(),
            "wet_freq_fc_ensmean": (sums["fc_wet"] / sums["n"]).tolist(),
            "wet_freq_persistence": (sums["pers_wet"] / sums["n"]).tolist(),
            "dry_freq_obs": (sums["n_obs_dry"] / sums["n"]).tolist(),
            "fc_ensmean_on_obs_dry_mm_h": (sums["fc_on_obs_dry"] / sums["n_obs_dry"]).tolist(),
        }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """
    Parse the command line.

    Parameters
    ----------
    argv : list of str, optional
        Arguments; default ``sys.argv[1:]``.

    Returns
    -------
    argparse.Namespace
        The parsed arguments.
    """
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="the run's config.yaml")
    p.add_argument("--checkpoint", required=True, help="Lightning .ckpt of the run")
    p.add_argument("--name", required=True, help="forecast source name of the model")
    p.add_argument("--out-dir", required=True, type=pathlib.Path)
    p.add_argument("--ensemble-size", type=int, default=10)
    p.add_argument("--precision", default="bf16", choices=("bf16", "fp32"))
    p.add_argument("--max-cases", type=int, help="init times, evenly spread over the split")
    p.add_argument("--max-crops", type=int)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--region",
        type=int,
        nargs=4,
        metavar=("Y0", "Y1", "X0", "X1"),
        help="forecast and score only this fixed sub-domain instead of the test crops",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """
    Run the verification and write the score files and ``summary.json``.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments, see :func:`parse_args`.
    """
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    config = core.load_run_config(args.config)
    if args.region:
        y0, y1, x0, x1 = args.region
        domain = {"region": {"y": slice(y0, y1), "x": slice(x0, x1)}}
    else:
        domain = {"crops": True, "max_crops": args.max_crops}
    run = core._prepare_run(
        config,
        args.checkpoint,
        split="test",
        forecast_source=args.name,
        max_cases=args.max_cases,
        **domain,
    )
    ds = run.dataset
    scaling = ds.scaling
    if ds.standard_name != "equivalent_reflectivity_factor":
        raise ValueError(f"expected a reflectivity run, got {ds.standard_name!r}")

    def acc(source: str, variable: str, units: str, zero: float) -> ScoreAccumulator:
        return ScoreAccumulator(
            source,
            ds.lead_times,
            ds.dx_km,
            variable=variable,
            units=units,
            zero_threshold=zero,
            seed=args.seed,
            compute_psd=False,
            pool_by_init_time=True,
        )

    sources = (args.name, "persistence", "always_dry")
    groups = {"all": None, **{f"wet_ge{t:g}": t for t in WET_THRESHOLDS}}
    accs = {(g, s): acc(s, "tp", "mm h-1", ZERO_MMH) for g in groups for s in sources}
    accs_dbz = {s: acc(s, "dbz", "dBZ", scaling.dbz_floor) for s in (args.name, "persistence")}
    n_lead = len(ds.lead_times)
    sums = {k: np.zeros(n_lead) for k in STAT_KEYS}

    batches = core._iter_forecasts(
        run.model,
        ds,
        args.ensemble_size,
        batch_size=1,
        device=run.device,
        num_workers=args.num_workers,
        seed=args.seed,
        precision=args.precision,
        progress=True,
        desc=f"verifying {args.name} (mm/h)",
    )
    started = time.time()
    with torch.inference_mode():
        for b in batches:
            # b.obs[:, k] is the frame at t0 + (k + 1) step, b.last_obs the frame at t0
            pers_dbz = core._persistence_forecast(b.last_obs, n_lead)
            accs_dbz[args.name].update(b.fc, b.obs, b.mask, b.init_times)
            accs_dbz["persistence"].update(pers_dbz, b.obs, b.mask, b.init_times)

            fc = dbz_to_mmh(b.fc, scaling)
            obs = dbz_to_mmh(b.obs, scaling)
            pers = dbz_to_mmh(pers_dbz, scaling)
            dry = torch.zeros_like(pers)
            for g, thr in groups.items():
                mask = b.mask if thr is None else (b.mask[:, None] & (obs >= thr))
                for s, f in zip(sources, (fc, pers, dry), strict=True):
                    accs[(g, s)].update(f, obs, mask, b.init_times)
            for k, v in pixel_stats(fc, obs, pers, b.mask).items():
                sums[k] += v
            del b, fc, obs, pers, dry

    elapsed = time.time() - started
    lead_min = (ds.lead_times / np.timedelta64(1, "m")).astype(int)
    coords = {"forecast_source": list(sources), "lead_time": ds.lead_times}
    for g in groups:
        scores = merge_sources([accs[(g, s)].to_dataset() for s in sources])
        # pixel-pooled totals over all cases, from the accumulators' running sums
        # (`_sums` is private to ScoreAccumulator: per-case sums of score * pixels and pixels)
        n = None
        for metric in ("crps", "mae"):
            pooled = np.full((len(sources), n_lead), np.nan)
            for i, s in enumerate(sources):
                case_sums = accs[(g, s)]._sums
                n = case_sums["n"].sum(axis=0)
                pooled[i] = case_sums[metric].sum(axis=0) / n
            scores[f"{metric}_pooled.tp"] = xr.DataArray(pooled, dims=("forecast_source", "lead_time"), coords=coords)
        scores["n_pixels"] = ("lead_time", n)
        scores.attrs.update(
            title=f"{args.name}: scores in mm/h ({g}) on the test split crops",
            checkpoint=str(args.checkpoint),
            zero_below_mm_h=ZERO_MMH,
            wet_threshold_mm_h=float("nan") if groups[g] is None else groups[g],
        )
        scores.to_netcdf(args.out_dir / f"scores_mmh_{g}.nc")
    merge_sources([a.to_dataset() for a in accs_dbz.values()]).to_netcdf(args.out_dir / "scores_dbz.nc")
    summary = {
        "name": args.name,
        "checkpoint": str(args.checkpoint),
        "n_cases": len(ds),
        "n_crops": ds.n_crops,
        "first_init": str(ds.init_times[0]),
        "last_init": str(ds.init_times[-1]),
        "ensemble_size": args.ensemble_size,
        "precision": args.precision,
        "seed": args.seed,
        "elapsed_s": elapsed,
        "lead_min": lead_min.tolist(),
        "wet_threshold_mm_h": WET_MMH,
        **finish_stats(sums),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("summary:\n{}", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
