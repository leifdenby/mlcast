"""Tables, verdicts and figures from one or more ``verify_mmh.py`` result directories.

Scores are case means as in mlcast-verification-tools: each init time weighted equally,
pixels pooled over the crops of an init time. Wet-pixel scores average over the init
times that have wet pixels at that lead time (``nanmean``); pixel-pooled values are in
the long CSV. The 95% intervals of model minus reference are a bootstrap over init
times. A model "beats" a reference at a lead time when the whole interval is below 0.

All runs must have been scored on the same cases (same config, ``--max-cases`` and
``--max-crops``): their persistence and always-dry scores are checked to be identical.

Usage
-----
After ``verify_mmh.py`` has written ``results/B0-step5000`` and ``results/B0-step83299``::

    uv run python examples/scripts/analyse_mmh.py \\
        --run "B0 step 5k=results/B0-step5000" \\
        --run "B0 step 83k=results/B0-step83299" \\
        --out-dir analysis

Outputs in ``--out-dir``: ``scores_table_long.csv`` (every number), ``scores_tables.md``
(CRPS and MAE per lead time for all, wet >= 0.1 and wet >= 1 mm/h pixels),
``crps_verdicts.md`` (beats / doesn't / n.s. per lead time), ``pixel_stats.md`` (wet
fractions and the forecast intensity on observed-dry pixels) and PNG figures in
``figures/``.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402
from loguru import logger  # noqa: E402

GROUPS = {
    "all": "all pixels",
    "wet_ge0.1": "wet pixels (obs ≥ 0.1 mm/h)",
    "wet_ge1": "wet pixels (obs ≥ 1 mm/h)",
}
REFERENCES = {"persistence": "persistence", "always_dry": "always-dry"}
REF_COLORS = {"persistence": "#00b894", "always-dry": "#f2a600"}
RUN_COLORS = ("#257de0", "#f47230", "#8e44ad", "#c0392b", "#2c3e50", "#16a085")
RUN_MARKERS = ("o", "s", "v", "P", "X", "*")
TEXT, TEXT2 = "#191919", "#666666"


def per_case(ds: xr.Dataset, metric: str) -> dict[str, np.ndarray]:
    """
    Per-case scores of each source of a score file.

    Parameters
    ----------
    ds : xr.Dataset
        A ``scores_mmh_*.nc`` file of ``verify_mmh.py``.
    metric : {"crps", "mae"}
        Score.

    Returns
    -------
    dict of str to np.ndarray
        ``(init_time, lead_time)`` arrays keyed ``"model"``, ``"persistence"`` and
        ``"always-dry"``.
    """
    out = {}
    for s in ds.forecast_source.values:
        out[REFERENCES.get(str(s), "model")] = ds[f"{metric}.tp"].sel(forecast_source=s).values
    return out


def boot_ci(diff: np.ndarray, rng: np.random.Generator, n: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    """
    95% bootstrap interval over cases of the case mean of a difference.

    Parameters
    ----------
    diff : np.ndarray
        ``(cases, lead_time)`` differences; NaN (no pixels) is ignored.
    rng : np.random.Generator
        Random numbers for the resampling.
    n : int
        Number of resamples.

    Returns
    -------
    lo, hi : np.ndarray
        2.5th and 97.5th percentiles per lead time.
    """
    k = diff.shape[0]
    idx = rng.integers(0, k, size=(n, k))
    with np.errstate(invalid="ignore"):
        means = np.nanmean(diff[idx], axis=1)
    return np.nanpercentile(means, 2.5, axis=0), np.nanpercentile(means, 97.5, axis=0)


def markdown_table(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    """
    Format a data frame as a GitHub markdown table (without needing ``tabulate``).

    Parameters
    ----------
    df : pd.DataFrame
        Table; the index is not written.
    floatfmt : str
        Format of float cells.

    Returns
    -------
    str
        The table.
    """

    def cell(v) -> str:
        return format(v, floatfmt) if isinstance(v, float | np.floating) else str(v)

    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---:|" * len(df.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def verdict(lo: float, hi: float) -> str:
    """``"yes"`` if the interval of model minus reference is below 0, ``"no"`` if above."""
    if hi < 0:
        return "yes"
    if lo > 0:
        return "no"
    return "n.s."


def analyse(runs: dict[str, pathlib.Path], out_dir: pathlib.Path, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """
    Write tables, verdicts and figures for `runs` to `out_dir`.

    Parameters
    ----------
    runs : dict of str to pathlib.Path
        Label of each model and its ``verify_mmh.py`` output directory.
    out_dir : pathlib.Path
        Where to write; created if needed.
    n_boot : int
        Bootstrap resamples.
    seed : int
        Seed of the bootstrap.

    Returns
    -------
    pd.DataFrame
        The long table (also written as ``scores_table_long.csv``).
    """
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    labels = list(runs)
    summaries = {label: json.loads((path / "summary.json").read_text()) for label, path in runs.items()}

    lead = None
    rows = []
    curves: dict[tuple[str, str, str], dict[str, np.ndarray]] = {}
    for label, path in runs.items():
        for group in GROUPS:
            with xr.open_dataset(path / f"scores_mmh_{group}.nc") as ds:
                lead = (ds.lead_time.values / np.timedelta64(1, "m")).astype(int)
                for metric in ("crps", "mae"):
                    pc = per_case(ds, metric)
                    with np.errstate(invalid="ignore"):
                        means = {k: np.nanmean(v, axis=0) for k, v in pc.items()}
                    curves[(group, metric, label)] = means
                    for ref in REFERENCES.values():
                        lo, hi = boot_ci(pc["model"] - pc[ref], rng, n_boot)
                        for i, lt in enumerate(lead):
                            rows.append(
                                dict(
                                    checkpoint=label,
                                    pixels=group,
                                    metric=metric,
                                    lead_min=int(lt),
                                    model=means["model"][i],
                                    reference=ref,
                                    ref_score=means[ref][i],
                                    diff=means["model"][i] - means[ref][i],
                                    diff_lo=lo[i],
                                    diff_hi=hi[i],
                                )
                            )
                    pooled = ds[f"{metric}_pooled.tp"]
                    for s in pooled.forecast_source.values:
                        for i, lt in enumerate(lead):
                            rows.append(
                                dict(
                                    checkpoint=label,
                                    pixels=group,
                                    metric=f"{metric}_pooled",
                                    lead_min=int(lt),
                                    source=str(s),
                                    value=float(pooled.sel(forecast_source=s)[i]),
                                )
                            )
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "scores_table_long.csv", index=False)

    # the references depend only on the cases, so they must agree between runs
    for group in GROUPS:
        for metric in ("crps", "mae"):
            first = curves[(group, metric, labels[0])]
            for label in labels[1:]:
                for ref in REFERENCES.values():
                    if not np.allclose(first[ref], curves[(group, metric, label)][ref], equal_nan=True):
                        raise ValueError(
                            f"{ref} {metric} ({group}) differs between {labels[0]!r} and {label!r}: "
                            "the runs were not scored on the same cases"
                        )

    lines = []
    for group, title in GROUPS.items():
        for metric in ("crps", "mae"):
            ref = curves[(group, metric, labels[0])]
            tab = pd.DataFrame(
                {
                    "lead (min)": lead,
                    **{label: curves[(group, metric, label)]["model"] for label in labels},
                    "persistence": ref["persistence"],
                    "always-dry": ref["always-dry"],
                }
            )
            lines += [f"\n### {metric.upper()} (mm/h), {title}\n", markdown_table(tab)]
    (out_dir / "scores_tables.md").write_text("\n".join(lines) + "\n")

    v = df[df.metric == "crps"].copy()
    v["beats"] = [verdict(lo, hi) for lo, hi in zip(v.diff_lo, v.diff_hi, strict=True)]
    table = v.pivot_table(
        index=["checkpoint", "pixels", "reference"], columns="lead_min", values="beats", aggfunc="first"
    ).reset_index()
    table.columns = [str(c) for c in table.columns]
    (out_dir / "crps_verdicts.md").write_text(markdown_table(table) + "\n")

    stats_lines = []
    for key, title, fmt in (
        ("wet_freq_fc_ensmean", "Forecast wet fraction (ensemble mean ≥ 0.1 mm/h)", ".3f"),
        ("fc_ensmean_on_obs_dry_mm_h", "Mean forecast (ensemble mean, mm/h) on observed-dry pixels", ".4f"),
    ):
        tab = pd.DataFrame({"lead (min)": lead, **{label: summaries[label].get(key) for label in labels}})
        if key == "wet_freq_fc_ensmean":
            tab["observed"] = summaries[labels[0]]["wet_freq_obs"]
            tab["persistence"] = summaries[labels[0]]["wet_freq_persistence"]
        if tab.isna().any().any():
            logger.warning("{} is missing in some summary.json (older verify_mmh.py)", key)
        stats_lines += [f"\n### {title}\n", markdown_table(tab, fmt)]
    (out_dir / "pixel_stats.md").write_text("\n".join(stats_lines) + "\n")

    _plots(curves, summaries, labels, lead, fig_dir)
    logger.info("wrote tables and figures to {}", out_dir)
    return df


def _style(ax, lead: np.ndarray, title: str, ylabel: str) -> None:
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.set_xlabel("lead time (min)", color=TEXT2)
    ax.set_ylabel(ylabel, color=TEXT2)
    ax.set_xticks(lead[1::2])
    ax.grid(color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT2)


def _line(ax, lead, y, label: str, i: int | None, **kw) -> None:
    color = REF_COLORS.get(label) if i is None else RUN_COLORS[i % len(RUN_COLORS)]
    marker = {"persistence": "^", "always-dry": "D"}.get(label) if i is None else RUN_MARKERS[i % len(RUN_MARKERS)]
    ax.plot(lead, y, color=color, lw=2, marker=marker, ms=5, markeredgecolor="white", markeredgewidth=0.8,
            label=label, **kw)  # fmt: skip


def _plots(curves, summaries, labels, lead, fig_dir: pathlib.Path) -> None:
    s0 = summaries[labels[0]]
    footer = (
        f"test split, {s0['n_cases']} init times, {s0['n_crops']:,} crops; "
        f"{s0['ensemble_size']} members, {s0['precision']}; values < 0.04 mm/h set to 0"
    )

    def finish(fig, ax, name: str) -> None:
        ax.legend(frameon=False, labelcolor=TEXT, fontsize=9)
        fig.text(0.01, 0.01, footer, color=TEXT2, fontsize=7)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(fig_dir / name, dpi=150)
        plt.close(fig)

    for group, metric, name, title, log in (
        ("all", "crps", "crps_vs_lead_all.png", "CRPS, all pixels (mm/h)", True),
        ("all", "mae", "mae_vs_lead_all.png", "MAE of the ensemble mean, all pixels (mm/h)", True),
        ("wet_ge0.1", "crps", "crps_vs_lead_wet0p1.png", "CRPS on wet pixels (obs ≥ 0.1 mm/h)", False),
        ("wet_ge1", "crps", "crps_vs_lead_wet1.png", "CRPS on wet pixels (obs ≥ 1 mm/h)", False),
    ):
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for i, label in enumerate(labels):
            _line(ax, lead, curves[(group, metric, label)]["model"], label, i)
        for ref in REFERENCES.values():
            _line(ax, lead, curves[(group, metric, labels[0])][ref], ref, None)
        if log:
            ax.set_yscale("log")
        _style(ax, lead, title, f"{metric.upper()} (mm/h)")
        finish(fig, ax, name)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, label in enumerate(labels):
        _line(ax, lead, np.array(summaries[label]["wet_freq_fc_ensmean"]) * 100, label, i)
    _line(ax, lead, np.array(s0["wet_freq_persistence"]) * 100, "persistence", None)
    obs = np.array(s0["wet_freq_obs"]) * 100
    ax.plot(lead, obs, color=TEXT, lw=2, ls="--", label="observed")
    ax.fill_between(lead, obs * 0.5, obs * 2, color=TEXT, alpha=0.08, lw=0, label="0.5–2× observed")
    ax.set_ylim(0, 100)
    _style(ax, lead, "Share of pixels with rain ≥ 0.1 mm/h (ensemble mean)", "% of scored pixels")
    finish(fig, ax, "wet_area_fraction.png")

    if all("fc_ensmean_on_obs_dry_mm_h" in summaries[label] for label in labels):
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for i, label in enumerate(labels):
            _line(ax, lead, summaries[label]["fc_ensmean_on_obs_dry_mm_h"], label, i)
        ax.set_yscale("log")
        _style(ax, lead, "Mean forecast on observed-dry pixels (obs < 0.1 mm/h)", "ensemble mean (mm/h)")
        finish(fig, ax, "fc_on_obs_dry.png")


def parse_runs(items: list[str]) -> dict[str, pathlib.Path]:
    """
    Parse ``LABEL=DIR`` arguments.

    Parameters
    ----------
    items : list of str
        ``--run`` values.

    Returns
    -------
    dict of str to pathlib.Path
        Run directories by label, in the order given.
    """
    runs = {}
    for item in items:
        label, sep, path = item.partition("=")
        if not sep or not label or not path:
            raise ValueError(f"--run must be LABEL=DIR, got {item!r}")
        runs[label] = pathlib.Path(path).expanduser()
    return runs


def main(argv: list[str] | None = None) -> None:
    """
    Command-line entry point.

    Parameters
    ----------
    argv : list of str, optional
        Arguments; default ``sys.argv[1:]``.
    """
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", required=True, metavar="LABEL=DIR", help="a verify_mmh.py out dir")
    p.add_argument("--out-dir", type=pathlib.Path, required=True)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    analyse(parse_runs(args.run), args.out_dir, args.n_boot, args.seed)


if __name__ == "__main__":
    main()
