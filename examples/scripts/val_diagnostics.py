"""Diagnose whether the validation loss can tell checkpoints and runs apart.

The October 2026 DMI training runs validated on ``limit_val_batches``
batches of a val loader that is not shuffled and whose candidates are sorted
by time, with a window start offset drawn at random on every pass and fresh
ensemble noise. This script measures what that val subset covers and how noisy
its loss is, and scores checkpoints on a fixed, time-spread val subset instead.

The DMI config now validates on that fixed subset itself (a strided
``eval_selector``, ``window_start`` "first" for val and ``val_seed`` in
``mlcast.config.dmi``), so a run's logged ``val_loss`` equals the ``all``
column of ``--check checkpoints`` (with the default ``--n-windows`` and
``--seed``). ``build_config`` here switches those back to the October val set
(the uniform 10%, ``window_start`` "random", unseeded noise), so ``coverage``
and ``noise`` still describe the October behaviour; ``noise`` (its ``fixed``
mode), ``checkpoints`` and ``bins`` build their val set with ``window_start``
"first" and draw their subsets from the whole val set, as before.

Four checks, selected with ``--check``:

- ``coverage`` (CPU): size of the val set, the dates covered by the first
  ``--head-sizes`` windows (what ``limit_val_batches`` actually scores), and
  the distribution of the index statistics there versus all val windows and
  the importance-selected train windows.
- ``noise`` (GPU): score one checkpoint ``--repeats`` times on the first
  ``--limit-batches`` batches, once as in training (random window offsets and
  ensemble noise) and once with fixed windows and a fixed seed. The spread of
  the first is the noise floor of the logged ``val_loss``.
- ``checkpoints`` (GPU): score each ``--checkpoint`` on the same fixed
  ``--n-windows`` windows strided evenly across the whole val period, overall
  (``all``), per bin of those windows (see below), and on as many val windows
  chosen by the train selector (``trainlike``: the rain-weighted mix the
  model trains on). Persistence and always-dry are scored the same way as
  reference rows (``--no-references`` to skip them).
- ``bins`` (GPU): score each ``--checkpoint`` (and the references) per bin,
  with up to ``--per-bin`` windows in each bin spread across the val period.
  Writes a CSV (``--out``) with the checkpoint's global step, for
  loss-against-step curves per bin.

Bins (``--bins-by``):

- ``coverage`` (default): H1's bins (2026-12-23) by the share of wet pixels,
  the index's ``frac_wet`` (wet at 0.1 mm/h; 7 dBZ on an index with dBZ
  statistics, the same on DMI data): ``dry`` (0), ``near-dry`` (above 0 and
  below 0.001), ``scattered`` (0.001 to below 0.1) and ``widespread`` (0.1 or
  more). If the index has the wet fraction per rain-rate threshold at 0.1, 1
  and 10 mm/h (``frac_wet_0p1``, ``frac_wet_1``, ``frac_wet_10``), scattered
  and widespread are also split by intensity: ``heavy`` if at least 1% of the
  wet pixels reach 10 mm/h, else ``light`` if under 10% reach 1 mm/h, else
  ``moderate`` (index-rebuild-checks, 2026-12-21, item 5). The index metadata
  must give that wet threshold, or the script stops.
- ``mean``: the October bins on the index ``mean``: ``--bins`` quantile bins
  of the fixed windows in ``checkpoints`` (thirds by default) and the dBZ
  ``--bin-edges`` in ``bins``, to reproduce the October numbers.

The ``all`` and ``trainlike`` scores don't depend on ``--bins-by``. Both
checks print the number of windows per bin and warn about bins with fewer
than ``--min-bin-windows``, whose score is too noisy to compare runs on.

Run from the repository root on a machine with the DMI data, e.g.::

    uv run python examples/scripts/val_diagnostics.py --check coverage
    uv run python examples/scripts/val_diagnostics.py --check noise \\
        --checkpoint 114/<run_id>/checkpoints/every-3h-epoch=0-step=170000.ckpt
    uv run python examples/scripts/val_diagnostics.py --check checkpoints \\
        --checkpoint a.ckpt --checkpoint b.ckpt
    # the October table (thirds of the index `mean`)
    uv run python examples/scripts/val_diagnostics.py --check checkpoints \\
        --bins-by mean --checkpoint a.ckpt

The dataset and model are built from ``dmi_500m_10min_convgru_experiment``
with the overrides given on the command line, so the val selection is the
one training used. Only ``cfg.data`` and ``cfg.pl_module`` are built, so no
MLflow run is started.
"""

import argparse
import copy
import sys

import fiddle as fdl
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytorch_lightning as pl
import torch
from loguru import logger
from torch.utils.data import DataLoader, Subset

from mlcast.data.source_data.sampling import SamplingParameters, read_sampling_parameters, wet_fraction_column
from mlcast.data.source_data.sampling.selection import strided_positions

STAT_COLUMNS = ("mean", "frac_wet")


def window_start_times(dataset) -> pd.DatetimeIndex:
    """Return the start time of every candidate window in an indexed dataset.

    Parameters
    ----------
    dataset : SourceDataIndexedDataset
        Dataset whose ``candidates["t"]`` index its (time-subset) ``ds``.

    Returns
    -------
    pandas.DatetimeIndex
        One timestamp per candidate row, in candidate order.
    """
    return pd.DatetimeIndex(dataset.ds.indexes[dataset.t_dim][dataset.candidates["t"].to_numpy()])


def coverage_of_head(times: pd.DatetimeIndex, head_sizes: list[int]) -> pd.DataFrame:
    """Summarise the time span covered by the first ``n`` windows, for each ``n``.

    Parameters
    ----------
    times : pandas.DatetimeIndex
        Window start times, in the order the val loader yields them.
    head_sizes : list of int
        Numbers of leading windows to summarise (e.g. ``batch_size * limit_val_batches``).
        The full set is always added as the last row.

    Returns
    -------
    pandas.DataFrame
        One row per head size with columns ``n_windows``, ``first``, ``last``,
        ``n_days`` (distinct calendar days) and ``n_months``.
    """
    rows = []
    for n in [*head_sizes, len(times)]:
        head = times[: min(n, len(times))]
        rows.append(
            {
                "n_windows": len(head),
                "first": head.min(),
                "last": head.max(),
                "n_days": head.normalize().nunique(),
                "n_months": head.to_period("M").nunique(),
            }
        )
    return pd.DataFrame(rows)


def describe_stats(groups: dict[str, pd.DataFrame], columns=STAT_COLUMNS) -> pd.DataFrame:
    """Compare the index statistics of several candidate sets.

    Parameters
    ----------
    groups : dict of str to pandas.DataFrame
        Named candidate sets (sampling-index rows).
    columns : sequence of str
        Statistic columns to summarise; those absent from a set are skipped.

    Returns
    -------
    pandas.DataFrame
        Rows ``(group, column)`` with the count, mean, 10/50/90th percentiles
        and the fraction of rows equal to zero.
    """
    rows = []
    for name, df in groups.items():
        for col in columns:
            if col not in df.columns:
                continue
            v = df[col].to_numpy(dtype=float)
            rows.append(
                {
                    "group": name,
                    "column": col,
                    "n": len(v),
                    "mean": np.nanmean(v),
                    "p10": np.nanpercentile(v, 10),
                    "p50": np.nanpercentile(v, 50),
                    "p90": np.nanpercentile(v, 90),
                    "frac_zero": float(np.mean(v == 0)),
                }
            )
    return pd.DataFrame(rows).set_index(["group", "column"])


def quantile_bins(values: np.ndarray, n_bins: int) -> list[np.ndarray]:
    """Split positions into ``n_bins`` groups by quantile of ``values``.

    Parameters
    ----------
    values : numpy.ndarray
        Per-window statistic (e.g. the index ``mean``).
    n_bins : int
        Number of quantile bins.

    Returns
    -------
    list of numpy.ndarray
        Positions into ``values`` for each bin, lowest values first. Ties are
        broken by position, so every bin has (nearly) the same size.
    """
    order = np.argsort(values, kind="stable")
    return [np.sort(chunk) for chunk in np.array_split(order, n_bins)]


# H1's coverage bins (Leif, 2026-12-23) on `frac_wet`, the share of a window's pixels
# wet at 0.1 mm/h: (label, lower, upper), a window in a bin if lower <= frac_wet < upper,
# except "dry", which is exactly 0, and "near-dry", which starts above 0.
NEAR_DRY_MAX = 1e-3
SCATTERED_MAX = 0.1
COVERAGE_BINS = (
    ("dry", 0.0, 0.0),
    ("near-dry", 0.0, NEAR_DRY_MAX),
    ("scattered", NEAR_DRY_MAX, SCATTERED_MAX),
    ("widespread", SCATTERED_MAX, np.inf),
)
# Coverage bins that are split by intensity; near-dry isn't, as a handful of pixels
# can make it "heavy" (index-rebuild-checks, 2026-12-21, item 5).
INTENSITY_SPLIT_BINS = ("scattered", "widespread")
INTENSITY_CLASSES = ("light", "moderate", "heavy")
# Intensity classes, from the wet fraction per rain-rate threshold (mm/h): "heavy" if at
# least HEAVY_SHARE of the wet (>= 0.1 mm/h) pixels reach HEAVY_RATE, else "light" if
# under LIGHT_SHARE of them reach MODERATE_RATE, else "moderate".
WET_RATE, MODERATE_RATE, HEAVY_RATE = 0.1, 1.0, 10.0
HEAVY_SHARE, LIGHT_SHARE = 0.01, 0.1
INTENSITY_COLUMNS = tuple(wet_fraction_column(r) for r in (WET_RATE, MODERATE_RATE, HEAVY_RATE))
# Wet threshold of `frac_wet` the coverage bins are defined on, per `stat_units` of the
# index: 0.1 mm/h, or 7 dBZ on an index with dBZ statistics (0.1 mm/h in Marshall-Palmer,
# so the same on DMI data).
COVERAGE_WET_THRESHOLD = {"mm/h": 0.1, "dBZ": 7.0}
# Default minimum number of windows for a stable per-bin score.
MIN_BIN_WINDOWS = 100


def check_coverage_threshold(params: SamplingParameters | None, index_path: str) -> None:
    """Stop unless the index's ``frac_wet`` is the share of pixels wet at 0.1 mm/h.

    Parameters
    ----------
    params : SamplingParameters or None
        The index's metadata, or ``None`` if it has none.
    index_path : str
        Path of the index, for the error message.

    Raises
    ------
    ValueError
        If there is no metadata, or the wet threshold isn't 0.1 mm/h (or 7 dBZ
        on reflectivity data with dBZ statistics).
    """
    if params is None:
        raise ValueError(
            f"{index_path}: no sampling-index metadata, so the wet threshold of `frac_wet` is unknown; "
            "the coverage bins need 0.1 mm/h (or 7 dBZ). Use --bins-by mean for the October bins."
        )
    units = params.stat_units
    expected = COVERAGE_WET_THRESHOLD[units]
    if units == "dBZ" and params.data_kind != "reflectivity":
        raise ValueError(f"{index_path}: dBZ statistics on {params.data_kind} data")
    if not np.isclose(params.wet_threshold, expected):
        raise ValueError(
            f"{index_path}: `frac_wet` counts pixels above {params.wet_threshold:g} {units}, but the coverage bins "
            f"(H1) are defined at {expected:g} {units} (0.1 mm/h). Use an index built with that wet threshold, "
            "or --bins-by mean for the October bins."
        )


def intensity_columns(params: SamplingParameters, available: set[str]) -> tuple[str, ...]:
    """Return the wet-fraction columns for the intensity split, or ``()`` if the index lacks any.

    Parameters
    ----------
    params : SamplingParameters
        The index's metadata (``wet_fraction_thresholds``).
    available : set of str
        Column names in the index file.

    Returns
    -------
    tuple of str
        ``INTENSITY_COLUMNS`` if all are recorded and present, else empty.
    """
    recorded = {wet_fraction_column(thr) for thr in params.wet_fraction_thresholds}
    missing = [c for c in INTENSITY_COLUMNS if c not in recorded or c not in available]
    if not missing:
        return INTENSITY_COLUMNS
    if recorded:
        logger.warning(
            "index has wet fractions {} but not {}: no intensity split, only the four coverage bins",
            sorted(recorded),
            missing,
        )
    return ()


def intensity_class(stats: pd.DataFrame) -> np.ndarray:
    """Classify windows as light, moderate or heavy from their wet fraction per rain-rate threshold.

    Parameters
    ----------
    stats : pandas.DataFrame
        Columns ``INTENSITY_COLUMNS`` (shares of pixels at or above 0.1, 1 and
        10 mm/h).

    Returns
    -------
    numpy.ndarray of str
        ``"heavy"`` if at least ``HEAVY_SHARE`` of the wet pixels reach 10
        mm/h, else ``"light"`` if under ``LIGHT_SHARE`` of them reach 1 mm/h,
        else ``"moderate"``; ``""`` for windows without wet pixels.
    """
    wet, moderate, heavy = (stats[c].to_numpy(dtype=float) for c in INTENSITY_COLUMNS)
    # the ratios to `wet` as products, so dry windows need no division
    is_heavy = heavy >= HEAVY_SHARE * wet
    is_light = ~is_heavy & (moderate < LIGHT_SHARE * wet)
    out = np.where(is_heavy, "heavy", np.where(is_light, "light", "moderate")).astype(object)
    out[wet <= 0] = ""
    return out


def coverage_bins(stats: pd.DataFrame) -> dict[str, tuple[float, float, np.ndarray]]:
    """Split windows into H1's coverage bins, and by intensity where the columns allow.

    Parameters
    ----------
    stats : pandas.DataFrame
        One row per window, with ``frac_wet`` and optionally
        ``INTENSITY_COLUMNS``.

    Returns
    -------
    dict of str to (float, float, numpy.ndarray)
        ``label -> (lower, upper, positions)`` of ``frac_wet`` per bin, in the
        order dry, near-dry, scattered, widespread, each split bin followed by
        its intensity classes (e.g. ``"scattered heavy"``). Bins with no windows
        are included, with no positions.
    """
    frac_wet = stats["frac_wet"].to_numpy(dtype=float)
    classes = intensity_class(stats) if all(c in stats.columns for c in INTENSITY_COLUMNS) else None
    bins = {}
    for label, lo, hi in COVERAGE_BINS:
        if label == "dry":
            member = frac_wet == 0
        else:  # near-dry starts above 0, the others at their lower edge
            member = ((frac_wet > lo) if lo == 0 else (frac_wet >= lo)) & (frac_wet < hi)
        bins[label] = (lo, hi, np.flatnonzero(member))
        if classes is not None and label in INTENSITY_SPLIT_BINS:
            for cls in INTENSITY_CLASSES:
                bins[f"{label} {cls}"] = (lo, hi, np.flatnonzero(member & (classes == cls)))
    return bins


def lookup_index_columns(candidates: pd.DataFrame, index: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Return the index's ``columns`` for each candidate window, matched on ``(t, x, y)``.

    Parameters
    ----------
    candidates : pandas.DataFrame
        Windows (``t``, ``x``, ``y``), on the same time axis as ``index``.
    index : pandas.DataFrame
        Sampling-index rows with ``t``, ``x``, ``y`` and ``columns``.
    columns : list of str
        Columns to return.

    Returns
    -------
    pandas.DataFrame
        ``columns``, one row per candidate, in candidate order.

    Raises
    ------
    ValueError
        If a candidate isn't in ``index``.
    """

    def key(df: pd.DataFrame) -> np.ndarray:
        # one int64 per (t, x, y): pixel corners stay far below 2**16 on any composite
        return (df["t"].to_numpy(np.int64) << 32) | (df["x"].to_numpy(np.int64) << 16) | df["y"].to_numpy(np.int64)

    for df in (candidates, index):
        if len(df) and (df[["x", "y"]].to_numpy().max() >= 2**16 or df[["x", "y"]].to_numpy().min() < 0):
            raise ValueError("window corners outside [0, 65536)")
    index_key = key(index)
    order = np.argsort(index_key, kind="stable")
    sorted_key = index_key[order]
    wanted = key(candidates)
    pos = np.minimum(np.searchsorted(sorted_key, wanted), max(len(sorted_key) - 1, 0))
    found = sorted_key[pos] == wanted if len(sorted_key) else np.zeros(len(wanted), bool)
    if not found.all():
        raise ValueError(f"{int((~found).sum())} of {len(wanted)} windows are not in the sampling index")
    return index[columns].iloc[order[pos]].reset_index(drop=True)


def window_coverage_stats(dataset, index_path: str) -> pd.DataFrame:
    """Read ``frac_wet`` (and the intensity columns, if any) of a dataset's windows from its index.

    The indexed dataset loads only the statistics its selector needs (see
    ``_load_sampling_index``), so the coverage statistics are read here for
    the dataset's time range and matched to its candidates.

    Parameters
    ----------
    dataset : SourceDataIndexedDataset
        Dataset whose candidates to look up.
    index_path : str
        The sampling index (parquet) the dataset was built from.

    Returns
    -------
    pandas.DataFrame
        ``frac_wet`` and, if the index has them, ``INTENSITY_COLUMNS``, one
        row per candidate, in candidate order.

    Raises
    ------
    ValueError
        If the index's wet threshold isn't 0.1 mm/h (or 7 dBZ), see
        ``check_coverage_threshold``.
    """
    try:
        params = read_sampling_parameters(index_path)
    except KeyError:
        params = None
    check_coverage_threshold(params, index_path)
    columns = ["frac_wet", *intensity_columns(params, set(pq.read_schema(index_path).names))]
    # `_time_index_slice` is the dataset's (private) slice of the Zarr's time axis: its
    # candidates' `t` are rebased onto it, the index's are absolute.
    offset = dataset._time_index_slice.start if dataset._time_index_slice is not None else 0
    candidates = dataset.candidates
    t = candidates["t"].to_numpy(np.int64) + offset
    filters = [("t", ">=", int(t.min())), ("t", "<=", int(t.max()))] if len(t) else None
    index = pq.read_table(index_path, columns=["t", "x", "y", *columns], filters=filters).to_pandas()
    index["t"] = index["t"].astype(np.int64) - offset
    stats = lookup_index_columns(candidates, index, columns)
    logger.info("coverage statistics {} for {} windows from {}", columns, len(stats), index_path)
    return stats


def report_bin_counts(counts: dict[str, int], n_total: int, min_windows: int, what: str) -> None:
    """Print the number of windows per bin and warn about bins too small for a stable score.

    Parameters
    ----------
    counts : dict of str to int
        Windows scored per bin.
    n_total : int
        Windows the bins are drawn from, for the shares.
    min_windows : int
        Bins with fewer windows get a warning.
    what : str
        Description of the windows, for the header.
    """
    print(f"\nWindows per bin ({what}, {n_total} windows):")
    for label, n in counts.items():
        share = n / n_total if n_total else float("nan")
        print(f"  {label:22s} {n:8d}  {share:7.2%}")
    for label, n in counts.items():
        if n < min_windows:
            logger.warning(
                "bin {!r} has {} windows (< {}): too few for a stable score{}",
                label,
                n,
                min_windows,
                ", not scored" if n == 0 else "",
            )


def build_config(args: argparse.Namespace) -> fdl.Config:
    """Build the DMI experiment config with the run's overrides applied."""
    from mlcast.config.dmi import dmi_500m_10min_convgru_experiment

    cfg = dmi_500m_10min_convgru_experiment()
    cfg.data.batch_size = args.batch_size
    cfg.data.dataset_factory.forecast_steps = args.forecast_steps
    cfg.pl_module.ensemble_size = args.ensemble_size
    cfg.pl_module.loss_class = args.loss_class
    if args.num_workers is not None:
        cfg.data.num_workers = args.num_workers
    # Back to the October val set (the eval selector's uniform 10% under the strided
    # selector, random window starts, unseeded noise): the checks below select, fix and
    # seed their own subsets from it.
    cfg.data.eval_selector = cfg.data.eval_selector.base
    with_val_window_start(cfg, "random")
    cfg.pl_module.val_seed = None
    return cfg


def with_val_window_start(cfg: fdl.Config, window_start: str) -> fdl.Config:
    """Set where val samples start in their index windows (a fiddler; returns ``cfg``).

    Parameters
    ----------
    cfg : fdl.Config
        Experiment config, changed in place.
    window_start : {"random", "first"}
        ``"random"``: a random offset drawn on every access, as in the October
        runs; ``"first"``: the window's first step, for fixed windows.

    Returns
    -------
    fdl.Config
        ``cfg``, for chaining.
    """
    cfg.data.window_start = {**(cfg.data.window_start or {}), "val": window_start}
    return cfg


# Normalised value of "no rain": the reflectivity normalisation maps everything at
# or below its 0 dBZ floor to `norm_min` (-1), which is also the dataset's NaN fill.
DRY_VALUE = -1.0


class PersistenceNetwork(torch.nn.Module):
    """Reference forecast: the last input frame, repeated for every lead time and member."""

    def forward(self, x: torch.Tensor, steps: int, ensemble_size: int = 1) -> torch.Tensor:
        """Repeat the last input frame.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape ``(batch, time, channels, height, width)``.
        steps : int
            Number of lead times.
        ensemble_size : int
            Number of (identical) members, concatenated on the channel axis like
            ``ConvGruModel``'s.

        Returns
        -------
        torch.Tensor
            Shape ``(batch, steps, ensemble_size * channels, height, width)``.
        """
        return x[:, -1:].repeat(1, steps, ensemble_size, 1, 1)


class AlwaysDryNetwork(torch.nn.Module):
    """Reference forecast: no rain anywhere, at every lead time, for every member."""

    def forward(self, x: torch.Tensor, steps: int, ensemble_size: int = 1) -> torch.Tensor:
        """Return a forecast of all ``DRY_VALUE``.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape ``(batch, time, channels, height, width)``.
        steps : int
            Number of lead times.
        ensemble_size : int
            Number of (identical) members.

        Returns
        -------
        torch.Tensor
            Shape ``(batch, steps, ensemble_size * channels, height, width)``.
        """
        b, _, c, h, w = x.shape
        return torch.full((b, steps, ensemble_size * c, h, w), DRY_VALUE, dtype=x.dtype, device=x.device)


REFERENCE_NETWORKS = {"persistence": PersistenceNetwork, "always-dry": AlwaysDryNetwork}


def build_module(cfg: fdl.Config, reference: str | None = None):
    """Build the Lightning module, optionally with a reference network in place of the ConvGRU.

    Parameters
    ----------
    cfg : fdl.Config
        Experiment config; only ``cfg.pl_module`` is built.
    reference : str or None
        A key of ``REFERENCE_NETWORKS``, or ``None`` for the configured model.

    Returns
    -------
    NowcastLightningModule
        Module with the same loss as training.
    """
    module = fdl.build(cfg.pl_module)
    if reference is not None:
        module.network = REFERENCE_NETWORKS[reference]()
    return module


def val_loader(datamodule, dataset) -> DataLoader:
    """Build an unshuffled loader over ``dataset`` with the datamodule's loader settings."""
    return DataLoader(dataset, shuffle=False, **datamodule.dataloader_kwargs)


def score(
    module, loader: DataLoader, ckpt_path: str | None, seed: int | None, limit_batches: int | float = 1.0
) -> float:
    """Return the mean ``val_loss`` of a checkpoint over ``loader``.

    Parameters
    ----------
    module : NowcastLightningModule
        Freshly built module; the checkpoint's weights are loaded into it.
    loader : torch.utils.data.DataLoader
        Validation loader.
    ckpt_path : str or None
        Lightning checkpoint to score, or ``None`` to score ``module`` as it is
        (for the reference forecasts).
    seed : int or None
        If given, ``pl.seed_everything(seed)`` before scoring and the module's
        ``val_seed``, which fix the ensemble noise exactly as a training run's
        validation with that ``val_seed`` does. ``None`` leaves it random, as in
        the October runs.
    limit_batches : int or float
        Passed to the trainer as ``limit_val_batches``.

    Returns
    -------
    float
        The aggregated ``val_loss``.
    """
    if seed is not None:
        pl.seed_everything(seed, workers=True, verbose=False)
    module.val_seed = seed
    trainer = pl.Trainer(
        accelerator="auto",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        limit_val_batches=limit_batches,
    )
    (metrics,) = trainer.validate(module, dataloaders=loader, ckpt_path=ckpt_path, verbose=False)
    return float(metrics["val_loss"])


def check_coverage(args: argparse.Namespace) -> None:
    """Print what the val windows (and the first ``--head-sizes`` of them) cover."""
    cfg = build_config(args)
    dm = fdl.build(cfg.data)
    dm.setup("fit")
    val, train = dm.val_dataset, dm.train_dataset
    times = window_start_times(val)

    logger.info("val: {} windows, train: {} windows", len(val), len(train))
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print("\nTime span of the first n val windows (the loader is not shuffled):")
        print(coverage_of_head(times, args.head_sizes).to_string(index=False))

        print("\nVal windows per month (whole val set):")
        print(times.to_period("M").value_counts().sort_index().to_string())

        groups = {f"val head {n}": val.candidates.iloc[:n] for n in args.head_sizes}
        groups["val all"] = val.candidates
        groups["train (importance)"] = train.candidates
        print("\nIndex statistics:")
        print(describe_stats(groups).to_string(float_format=lambda x: f"{x:.4f}"))


def check_noise(args: argparse.Namespace) -> dict[str, np.ndarray]:
    """Score one checkpoint repeatedly on the training-time val subset.

    Returns the ``val_loss`` per repeat for the modes ``"as-training"``
    (random window offsets and ensemble noise) and ``"fixed"`` (fixed windows
    and seed, so all repeats should agree).
    """
    if len(args.checkpoint) != 1:
        sys.exit("--check noise takes exactly one --checkpoint")
    ckpt = args.checkpoint[0]
    cfg = build_config(args)

    results = {}
    for mode in ("as-training", "fixed"):
        mode_cfg = with_val_window_start(copy.deepcopy(cfg), "random" if mode == "as-training" else "first")
        dm = fdl.build(mode_cfg.data)
        dm.setup("validate")
        loader = val_loader(dm, dm.val_dataset)
        losses = []
        for i in range(args.repeats):
            module = fdl.build(cfg.pl_module)
            loss = score(
                module, loader, ckpt, seed=args.seed if mode == "fixed" else None, limit_batches=args.limit_batches
            )
            logger.info("{} repeat {}: val_loss={:.5f}", mode, i, loss)
            losses.append(loss)
        results[mode] = np.array(losses)

    print(f"\nval_loss of {ckpt} over {args.repeats} repeats, first {args.limit_batches} batches of {args.batch_size}:")
    for mode, v in results.items():
        print(f"  {mode:12s} mean {v.mean():.5f}  std {v.std(ddof=1):.5f}  min {v.min():.5f}  max {v.max():.5f}")
    return results


def select_trainlike(datamodule, candidates: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Return the val candidates the train selector would keep (rain-weighted, like training).

    Parameters
    ----------
    datamodule : SourceDataDataModule
        Supplies ``train_selector``; with none, all candidates are returned.
    candidates : pandas.DataFrame
        Val candidates, sorted by time.
    seed : int
        Seed for the selector's random keep/discard draw.

    Returns
    -------
    pandas.DataFrame
        The kept rows, in time order.
    """
    if datamodule.train_selector is None:
        return candidates
    kept = datamodule.train_selector.select(candidates, np.random.default_rng(seed))
    return candidates.iloc[kept].reset_index(drop=True)


def check_checkpoints(args: argparse.Namespace) -> pd.DataFrame:
    """Score each checkpoint, and the reference forecasts, on fixed, time-spread val windows.

    Two window sets are used, both ``--n-windows`` long and strided across the
    val period: ``uniform`` (the val set as configured, i.e. the real mix of
    dry and wet) and ``trainlike`` (the val windows the train selector would
    keep, i.e. the rain-weighted mix the model trains on).

    Returns one row per checkpoint and per reference forecast (persistence,
    always-dry), with the loss over all uniform windows, per bin of them
    (``--bins-by``: H1's coverage bins, or quantile bins of the index
    ``mean``), and over the trainlike windows.
    """
    cfg = with_val_window_start(build_config(args), "first")
    dm = fdl.build(cfg.data)
    dm.setup("validate")
    val = dm.val_dataset
    trainlike = copy.copy(val)
    trainlike.candidates = select_trainlike(dm, val.candidates, seed=args.seed)
    for name, ds in (("uniform", val), ("trainlike", trainlike)):
        pos = strided_positions(len(ds), args.n_windows)
        ds.candidates = ds.candidates.iloc[pos].reset_index(drop=True)
        times = window_start_times(ds)
        logger.info("fixed {} subset: {} windows from {} to {}", name, len(ds), times.min(), times.max())

    subsets = {"all": (val, np.arange(len(val)))}
    if args.bins_by == "coverage":
        bins = coverage_bins(window_coverage_stats(val, cfg.data.dataset_factory.index_path))
        report_bin_counts(
            {label: len(pos) for label, (_, _, pos) in bins.items()},
            len(val),
            args.min_bin_windows,
            "fixed uniform subset",
        )
        subsets.update({label: (val, pos) for label, (_, _, pos) in bins.items()})
    else:
        # the dataset loads only the index's `mean` statistic (see `_load_sampling_index`)
        bins = quantile_bins(val.candidates["mean"].to_numpy(dtype=float), args.bins)
        for i, b in enumerate(bins):
            m = val.candidates["mean"].iloc[b]
            subsets[f"mean q{i + 1} [{m.min():.3g}, {m.max():.3g}]"] = (val, b)
    m = trainlike.candidates["mean"]
    subsets[f"trainlike [{m.min():.3g}, {m.max():.3g}]"] = (trainlike, np.arange(len(trainlike)))

    entries = [(ckpt, ckpt, None) for ckpt in args.checkpoint]
    if not args.no_references:
        entries += [(ref, None, ref) for ref in REFERENCE_NETWORKS]

    rows = []
    for label, ckpt, reference in entries:
        row = {"forecast": label}
        for name, (ds, idx) in subsets.items():
            if len(idx) == 0:  # an empty bin: kept as a column, so tables of runs line up
                row[name] = np.nan
                continue
            loader = val_loader(dm, Subset(ds, idx.tolist()))
            row[name] = score(build_module(cfg, reference), loader, ckpt, seed=args.seed)
            logger.info("{} {}: val_loss={:.5f}", label, name, row[name])
        rows.append(row)

    with pd.option_context("display.width", 300, "display.max_columns", 20, "display.max_colwidth", 90):
        bins_by = "coverage bins" if args.bins_by == "coverage" else "`mean` bins"
        print(
            f"\nval_loss on fixed windows strided across the val period (seed {args.seed}): "
            f"{len(val)} uniform (all + {bins_by}), {len(trainlike)} trainlike:"
        )
        print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    return pd.DataFrame(rows)


# Default edges (dBZ) on the index's per-window `mean`. DMI stores no echo as -32 dBZ,
# so the first bin (<= -32) holds windows with no echo at all; the edges are dense
# below 0 dBZ, the range the default importance selector never trains on.
DEFAULT_BIN_EDGES = [-32.0, -28.0, -24.0, -20.0, -15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 20.0]


def build_intensity_bins(
    values: np.ndarray, edges: list[float], per_bin: int
) -> list[tuple[str, float, float, np.ndarray]]:
    """Pick up to ``per_bin`` positions in each intensity bin, spread evenly within it.

    Bins are ``(-inf, e0]``, ``(e0, e1]``, ..., ``(e_last, inf)``. Within a bin
    the positions are strided over that bin's members, so with candidates
    sorted by time each bin is spread over the whole period.

    Parameters
    ----------
    values : numpy.ndarray
        Per-window statistic (the index ``mean``), in candidate order.
    edges : list of float
        Increasing bin edges.
    per_bin : int
        Maximum number of windows per bin.

    Returns
    -------
    list of (str, float, float, numpy.ndarray)
        ``(label, lower, upper, positions)`` per non-empty bin, lowest first.
    """
    bounds = [-np.inf, *edges, np.inf]
    bins = []
    for lo, hi in zip(bounds[:-1], bounds[1:], strict=False):
        members = np.flatnonzero((values > lo) & (values <= hi))
        if len(members) == 0:
            continue
        chosen = members[strided_positions(len(members), per_bin)]
        label = f"<= {hi:g}" if np.isinf(lo) else (f"> {lo:g}" if np.isinf(hi) else f"({lo:g}, {hi:g}]")
        bins.append((label, float(lo), float(hi), chosen))
    return bins


def read_checkpoint_run_id(ckpt_path: str) -> str:
    """Return the MLflow run id in a ``<experiment>/<run_id>/checkpoints/<file>`` path, or ``""``."""
    parts = ckpt_path.replace("\\", "/").split("/")
    return parts[-3] if len(parts) >= 3 and parts[-2] == "checkpoints" else ""


def load_checkpoint_weights(module, ckpt_path: str) -> int:
    """Load a Lightning checkpoint's weights into ``module`` and return its global step.

    Parameters
    ----------
    module : NowcastLightningModule
        Freshly built module.
    ckpt_path : str
        Lightning checkpoint.

    Returns
    -------
    int
        The checkpoint's ``global_step``.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    module.load_state_dict(ckpt["state_dict"])
    return int(ckpt["global_step"])


def build_coverage_bins(stats: pd.DataFrame, per_bin: int) -> list[tuple[str, float, float, np.ndarray]]:
    """Pick up to ``per_bin`` positions in each of H1's coverage bins, spread evenly within it.

    Parameters
    ----------
    stats : pandas.DataFrame
        Per-window ``frac_wet`` (and optionally ``INTENSITY_COLUMNS``), in
        candidate order.
    per_bin : int
        Maximum number of windows per bin.

    Returns
    -------
    list of (str, float, float, numpy.ndarray)
        ``(label, lower, upper, positions)`` per bin of ``coverage_bins``, with
        ``lower`` and ``upper`` on ``frac_wet``; empty bins have no positions.
    """
    return [
        (label, lo, hi, members[strided_positions(len(members), per_bin)] if len(members) else members)
        for label, (lo, hi, members) in coverage_bins(stats).items()
    ]


def check_bins(args: argparse.Namespace) -> pd.DataFrame:
    """Score each checkpoint, and the reference forecasts, per bin of val windows.

    The bins are H1's coverage bins (``--bins-by coverage``) or the dBZ
    ``--bin-edges`` on the index ``mean`` (``--bins-by mean``). Each bin holds
    up to ``--per-bin`` val windows strided across the val period, so rare
    bins are as well sampled as common ones. The result is written to
    ``--out`` as CSV, one row per forecast and bin, for ``plot_bin_curves.py``
    in the project notes.

    Returns
    -------
    pandas.DataFrame
        Columns ``forecast``, ``run_id``, ``global_step``, ``bin``,
        ``statistic`` (the binned index column), ``lower``, ``upper``,
        ``n_windows`` and ``val_loss``.
    """
    cfg = with_val_window_start(build_config(args), "first")
    dm = fdl.build(cfg.data)
    dm.setup("validate")
    val = dm.val_dataset
    if args.bins_by == "coverage":
        statistic = "frac_wet"
        stats = window_coverage_stats(val, cfg.data.dataset_factory.index_path)
        report_bin_counts(
            {label: len(pos) for label, (_, _, pos) in coverage_bins(stats).items()},
            len(val),
            args.min_bin_windows,
            "whole val set",
        )
        bins = build_coverage_bins(stats, args.per_bin)
    else:
        statistic = "mean"
        # the dataset loads only the index's `mean` statistic (see `_load_sampling_index`)
        bins = build_intensity_bins(val.candidates["mean"].to_numpy(dtype=float), args.bin_edges, args.per_bin)
    report_bin_counts(
        {label: len(pos) for label, _, _, pos in bins},
        len(val),
        args.min_bin_windows,
        f"scored, up to {args.per_bin} per bin",
    )
    bins = [b for b in bins if len(b[3])]

    entries = [(ckpt, ckpt, None) for ckpt in args.checkpoint]
    if not args.no_references:
        entries += [(ref, None, ref) for ref in REFERENCE_NETWORKS]

    rows = []
    for label, ckpt, reference in entries:
        module = build_module(cfg, reference)
        step = load_checkpoint_weights(module, ckpt) if ckpt is not None else None
        for bin_label, lo, hi, pos in bins:
            loss = score(module, val_loader(dm, Subset(val, pos.tolist())), None, seed=args.seed)
            logger.info("{} (step {}) bin {}: val_loss={:.5f}", label, step, bin_label, loss)
            rows.append(
                {
                    "forecast": label,
                    "run_id": read_checkpoint_run_id(ckpt) if ckpt is not None else "",
                    "global_step": step,
                    "bin": bin_label,
                    "statistic": statistic,
                    "lower": lo,
                    "upper": hi,
                    "n_windows": len(pos),
                    "val_loss": loss,
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    logger.info("wrote {}", args.out)
    with pd.option_context("display.width", 300, "display.max_columns", 30, "display.max_colwidth", 60):
        table = df.pivot_table(index="forecast", columns="bin", values="val_loss", sort=False)
        what = "H1's coverage bins (`frac_wet`)" if args.bins_by == "coverage" else "bin of the index `mean` (dBZ)"
        print(f"\nval_loss per {what}, up to {args.per_bin} windows per bin (seed {args.seed}):")
        print(table.to_string(float_format=lambda x: f"{x:.4f}"))
    return df


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", choices=["coverage", "noise", "checkpoints", "bins"], required=True)
    p.add_argument("--checkpoint", action="append", default=[], help="Lightning checkpoint (repeatable)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--forecast-steps", type=int, default=12)
    p.add_argument("--ensemble-size", type=int, default=10, help="training ensemble size (val always uses 10)")
    p.add_argument("--loss-class", default="afcrps")
    p.add_argument("--num-workers", type=int, default=None, help="default: the config's")
    p.add_argument("--head-sizes", type=int, nargs="+", default=[1600, 2400], help="coverage: leading windows")
    p.add_argument("--limit-batches", type=int, default=100, help="noise: limit_val_batches, as in training")
    p.add_argument("--repeats", type=int, default=5, help="noise: repeats per mode")
    p.add_argument("--n-windows", type=int, default=2000, help="checkpoints: size of the fixed val subset")
    p.add_argument(
        "--bins-by",
        choices=["coverage", "mean"],
        default="coverage",
        help="checkpoints, bins: H1's bins by share of wet pixels (`frac_wet`), or the October bins on the "
        "index `mean` (--bins quantiles, --bin-edges)",
    )
    p.add_argument(
        "--min-bin-windows",
        type=int,
        default=MIN_BIN_WINDOWS,
        help="checkpoints, bins: warn about bins with fewer windows (too few for a stable score)",
    )
    p.add_argument(
        "--bins", type=int, default=3, help="checkpoints with --bins-by mean: quantile bins of the index `mean`"
    )
    p.add_argument("--seed", type=int, default=0, help="seed for the fixed-noise scores")
    p.add_argument(
        "--no-references", action="store_true", help="checkpoints, bins: skip the persistence and always-dry rows"
    )
    p.add_argument(
        "--bin-edges",
        type=float,
        nargs="+",
        default=DEFAULT_BIN_EDGES,
        help="bins with --bins-by mean: edges (dBZ) on the index `mean`",
    )
    p.add_argument("--per-bin", type=int, default=500, help="bins: windows per bin")
    p.add_argument("--out", default="val_bins.csv", help="bins: output CSV")
    args = p.parse_args(argv)
    if args.check in ("noise", "checkpoints", "bins") and not args.checkpoint:
        p.error(f"--check {args.check} needs at least one --checkpoint")
    return args


def main(argv: list[str] | None = None) -> None:
    """Run the selected check."""
    args = parse_args(argv)
    checks = {"coverage": check_coverage, "noise": check_noise, "checkpoints": check_checkpoints, "bins": check_bins}
    checks[args.check](args)


if __name__ == "__main__":
    main()
