"""Build a sampling index: candidate datacubes plus their sample stats.

Scans a Zarr dataset for valid datacube candidates and computes, for each
one, `nan_count`, `sum`, `mean`, and `frac_wet`, each in O(1) per window
amortized via a prefix-sum (cumsum) trick, and in the same pass the wet
fraction per rain-rate threshold (`frac_wet_<threshold>`, the share of pixels
at or above each threshold in mm/h) and IRENE's sampling statistic
(`mean_saturated_rr_<s>`, the window mean of 1 - exp(-RR / s)). The statistics
are by default taken in rain rate (mm/h): reflectivity data is converted chunk by chunk
with `ReflectivityScaling` (Marshall-Palmer, <= dbz_floor -> 0 mm/h) first,
so no rain is 0 and `mean` rises with rain from zero; `--stat-units dBZ`
keeps its statistics in dBZ. The survivors (those passing
the `max_nan`, stride, and time-continuity filters) are written to a
sampling index (a parquet file) whose contract is defined in
`sampling_index_spec`. Downstream, `SourceDataIndexedDataset` reads the index
and an `ImportanceSelector` (see `selection`) selects candidates by the `mean`
column; no separate sampling pass is needed.

Heavy stats that cannot be computed with cumsum (max, quantiles) are out
of scope here and could be added as extra columns in a future pass.
"""

from __future__ import annotations

import argparse
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from multiprocessing import Pool
from queue import Queue
from threading import Thread
from typing import TYPE_CHECKING

import bottleneck as bn
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import xarray as xr
import zarr
from loguru import logger

# numpy's switch for madvise(MADV_HUGEPAGE) on large allocations lives in this private
# module (numpy >= 2; the public `numpy.core` alias is deprecated). It is the documented way
# to turn the behaviour off at runtime; see `_numpy_hugepages_disabled`.
from numpy._core import multiarray as _np_multiarray
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

from mlcast.data.normalization import ReflectivityScaling

from ..console import console
from ..sampling_index_spec import SamplingParameters, build_schema
from ..units import (
    DEFAULT_WET_FRACTION_THRESHOLDS,
    default_wet_threshold,
    detect_data_kind,
    is_mm_per_hour,
)
from ._rain_rate_columns import RainRateColumns

if TYPE_CHECKING:
    from numpy.typing import NDArray


# Filename used when -o/--output is omitted; the fields are the matching CLI
# parameters, with dates formatted as YYYY-MM-DD.
DEFAULT_OUTPUT_FILENAME_TEMPLATE = (
    "sampling_index_{start_date}-{end_date}_{time_depth}x{width}x{height}_{step_t}x{step_x}x{step_y}_{max_nan}.parquet"
)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Add stats specific arguments to the parser."""
    parser.add_argument("zarr_path", type=str, help="Path to the Zarr dataset.")
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Output Parquet file path. If omitted, auto-generated from the sampling parameters "
        f"({DEFAULT_OUTPUT_FILENAME_TEMPLATE}) and "
        "written next to the Zarr dataset, in its parent directory. To write elsewhere, pass a path "
        "relative to the current directory (e.g. ./index.parquet) or an absolute path. Missing "
        "parent directories are created.",
    )
    parser.add_argument("--start-date", type=str, default=None, help="Start date (YYYY-MM-DD).")
    parser.add_argument("--end-date", type=str, default=None, help="End date (YYYY-MM-DD).")
    parser.add_argument("--time-depth", type=int, default=24, help="Time depth of datacubes.")
    parser.add_argument("--width", type=int, default=256, help="Spatial width of datacubes.")
    parser.add_argument("--height", type=int, default=256, help="Spatial height of datacubes.")
    parser.add_argument("--step-t", type=int, default=3, help="Time step between datacubes.")
    parser.add_argument("--step-x", type=int, default=16, help="X step between datacubes.")
    parser.add_argument("--step-y", type=int, default=16, help="Y step between datacubes.")
    parser.add_argument(
        "--max-nan",
        type=int,
        default=10000,
        help="Maximum NaN count per datacube (hard filter on output).",
    )
    parser.add_argument(
        "--wet-threshold",
        type=float,
        default=None,
        help="Wet-pixel threshold in the units of the statistics (see --stat-units). "
        "If omitted: 0.1 for mm/h, 7 for dBZ.",
    )
    parser.add_argument(
        "--wet-fraction-thresholds",
        type=float,
        nargs="*",
        default=None,
        metavar="MM_PER_H",
        help="Wet fraction per rain-rate threshold: for each threshold (mm/h), a column "
        "frac_wet_<threshold> (e.g. frac_wet_0p1) with the share of the window's pixels at or above it. "
        "For reflectivity the thresholds are rain rates via the Z-R relation, whatever --stat-units. "
        f"If omitted: {' '.join(f'{x:g}' for x in DEFAULT_WET_FRACTION_THRESHOLDS)}. "
        "Pass the flag without values for no such columns.",
    )
    parser.add_argument(
        "--saturated-rr-scale",
        type=_optional_positive_float,
        default=1.0,
        metavar="MM_PER_H",
        help="IRENE's sampling statistic: a column mean_saturated_rr_<scale> (e.g. mean_saturated_rr_1) with the "
        "window mean of 1 - exp(-RR / scale) over its valid pixels, RR in mm/h (via the Z-R relation for "
        "reflectivity). Weight on it with ImportanceSelector(column=..., saturate=False). Default 1 mm/h; "
        "'none' for no such column.",
    )
    parser.add_argument(
        "--stat-units",
        choices=["mm/h", "dBZ"],
        default="mm/h",
        help="Units of the sum/mean/frac_wet statistics. 'mm/h' (default) takes rain-rate data as is and "
        "converts reflectivity to rain rate (Marshall-Palmer, a=200, b=1.6, <= 0 dBZ -> 0 mm/h) first, "
        "so no rain is 0. 'dBZ' keeps reflectivity as is and is an error for rain-rate data.",
    )
    parser.add_argument(
        "--data-kind",
        choices=["rainrate", "reflectivity"],
        default=None,
        help="Override the data-kind auto-detection from zarr attrs. "
        "Needed only if the variable has non-standard attributes. 'rainrate' also asserts that "
        "the data is in mm/h, whatever its units attribute says.",
    )
    parser.add_argument(
        "--time-step-minutes",
        type=int,
        default=5,
        help="Expected time step between consecutive frames in minutes.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Compute backend. 'auto' (default) uses CUDA if a GPU is available, else the CPU. "
        "'cuda' requires a CUDA GPU.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="CPU: number of worker processes. GPU: number of chunk-reader threads.",
    )
    parser.add_argument("--data-var", type=str, default="RR", help="Name of the zarr data variable.")
    parser.add_argument("--time-var", type=str, default="time", help="Name of the zarr time variable.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output file if it exists.")


def _optional_positive_float(value: str) -> float | None:
    """argparse type: a positive float, or ``None`` for 'none'."""
    if value.strip().lower() == "none":
        return None
    x = float(value)
    if x <= 0:
        raise argparse.ArgumentTypeError(f"must be positive or 'none', got {value}")
    return x


def _dim_cumsum_window(
    arr: NDArray,
    dim: int,
    delta: int,
    dim_len: int,
) -> NDArray:
    """3D sliding-window sum along one axis via a prefix-sum difference.

    Works for any numeric dtype (int for counting, float for summing). For
    every window of size `delta` along `dim`, returns the sum of the
    elements inside that window. O(n) per axis regardless of `delta`.

    The output length along `dim` is ``dim_len - delta + 1`` (one entry per
    valid window start, including the final one at ``dim_len - delta``).
    """
    # Use int32 (not the numpy default int64) for int inputs to halve memory.
    # A window count is bounded by Dt*w*h <= 2^31, safe in int32.
    cumsum = np.cumsum(arr, axis=dim, dtype=arr.dtype if arr.dtype.kind == "f" else np.int32)

    # Prepend a zero plane so window [k, k+delta) == padded[k+delta] - padded[k].
    pad_width = [(1, 0) if i == dim else (0, 0) for i in range(arr.ndim)]
    padded = np.pad(cumsum, pad_width=pad_width, mode="constant", constant_values=0)

    # Window starts k = 0 .. dim_len-delta, so padded[k] spans [0, dim_len-delta]
    # and padded[k+delta] spans [delta, dim_len] (note the inclusive +1 ends).
    slices_start = [slice(dim_len - delta + 1) if i == dim else slice(None) for i in range(arr.ndim)]
    slices_end = [slice(delta, dim_len + 1) if i == dim else slice(None) for i in range(arr.ndim)]

    return padded[tuple(slices_end)] - padded[tuple(slices_start)]


def _datacube_window_sum(
    arr: NDArray,
    deltas: tuple[int, int, int],
    dim_lengths: tuple[int, int, int],
    order: tuple[int, int, int] = (0, 1, 2),
) -> NDArray:
    """3-axis cumsum-window sum over a (T, X, Y) array (all positions).

    `order` is the sequence in which the axes are windowed. Windowing one
    axis only shrinks that axis, so for an associative reduction the result
    is independent of `order`. The production path uses `_strided_window`
    instead (it evaluates only the kept positions); this full-cube variant
    is kept for tests and reference.
    """
    s = arr
    for ax in order:
        s = _dim_cumsum_window(s, dim=ax, delta=deltas[ax], dim_len=dim_lengths[ax])
    return s


def _strided_window(
    arr: NDArray,
    deltas: tuple[int, int, int],
    dim_lengths: tuple[int, int, int],
    off_t: int,
    steps: tuple[int, int, int],
    keep_t: NDArray[np.bool_],
) -> NDArray:
    """Windowed sum reduced to the strided, gap-free candidate grid.

    Windows the time axis, keeps only the strided, gap-free t-slices, then
    windows x and y on the already-strided (smaller) arrays. Selecting the
    candidate grid *between* the axes shrinks the x cumsum by ``step_t`` and
    the y cumsum by ``step_t * step_x`` while leaving the kept values
    unchanged: windowing one axis is independent of which positions are kept
    on the others.

    The full-array time axis uses bottleneck's ``move_sum`` (faster than a
    numpy cumsum on this large, non-contiguous axis); the small strided
    spatial axes stay on numpy. ``move_sum`` needs float input and emits NaN
    for the first ``Dt-1`` incomplete windows, dropped with ``[Dt-1:]``;
    integer counts are cast back to int32 (exact to 2^31).

    `keep_t` is the boolean continuity mask over the strided t-grid
    ``arange(off_t, dim_lengths[0] - deltas[0] + 1, step_t)``; its length
    must match that grid.
    """
    Dt, w, h = deltas
    step_t, step_x, step_y = steps
    s = bn.move_sum(arr.astype(np.float32, copy=False), Dt, axis=0)[Dt - 1 :]
    if arr.dtype.kind in "bi":
        s = s.astype(np.int32)
    s = s[off_t::step_t][keep_t]
    s = _dim_cumsum_window(s, dim=1, delta=w, dim_len=dim_lengths[1])
    s = s[:, 0::step_x]
    s = _dim_cumsum_window(s, dim=2, delta=h, dim_len=dim_lengths[2])
    return s[:, :, 0::step_y]


def _dominant_time_step(time_diffs: pd.TimedeltaIndex) -> tuple[pd.Timedelta, float]:
    """Most frequent step between consecutive frames and its share of all steps."""
    values, counts = np.unique(time_diffs, return_counts=True)
    i = int(np.argmax(counts))
    return pd.Timedelta(values[i]), counts[i] / len(time_diffs)


def _read_chunk(
    data: zarr.Array,
    start: int,
    stop: int,
    scaling: ReflectivityScaling | None,
    dbz_ceiling: float | None = None,
) -> NDArray[np.float32]:
    """Read frames ``[start, stop)`` as float32, converted to mm/h if `scaling` is given.

    With a `dbz_ceiling`, reflectivity above it is first clipped to it, as
    `ReflectivityScaling.normalize_reflectivity` does for the model's input:
    non-physical echoes (95 dBZ is 32,000 mm/h) would otherwise dominate a
    window's mean rain rate. With a `scaling`, reflectivity (dBZ) becomes rain rate via
    `ReflectivityScaling.reflectivity_to_rainfall_rate`: values at or below its
    ``dbz_floor`` (e.g. DMI's -32 dBZ "no echo") become exactly 0 mm/h, NaNs
    stay NaN. Shared by the CPU and the GPU path, so both see the same values.
    """
    chunk = np.asarray(data[start:stop, :, :]).astype(np.float32, copy=False)
    if dbz_ceiling is not None:
        chunk = np.minimum(chunk, np.float32(dbz_ceiling))  # NaNs stay NaN
    if scaling is not None:
        chunk = scaling.reflectivity_to_rainfall_rate(chunk)
    return chunk


def _process_chunk(
    time_range: tuple[int, int],
    t_start_idx: int,
    data: zarr.Array,
    max_nan: int,
    wet_threshold: float,
    deltas: tuple[int, int, int],
    steps: tuple[int, int, int],
    valid_start_mask: NDArray[np.bool_],
    scaling: ReflectivityScaling | None = None,
    rain_rate_columns: RainRateColumns | None = None,
    dbz_ceiling: float | None = None,
) -> dict[str, NDArray]:
    """Compute the windowed stats for one time chunk's candidate datacubes.

    Returns the survivors — windows passing the `max_nan`, stride, and
    time-continuity filters — with their `nan_count`, `sum`, `mean`, and
    `frac_wet`, as a dict of numpy arrays matching `SAMPLING_INDEX_SCHEMA`,
    plus the optional `rain_rate_columns`: the wet fraction per rain-rate
    threshold, each one more windowed count like `frac_wet`'s, and the
    saturated rain-rate mean, a windowed sum like `sum`'s divided by the
    window's valid pixel count like `mean`.

    The three reductions (nan_count, sum, wet_count) are each computed with
    `_strided_window` and freed before the next, keeping peak memory near a
    single windowed array. `valid_start_mask` is a boolean lookup over the
    filtered time axis (True at gap-free window starts). With a `scaling`, the
    chunk is converted from dBZ to mm/h before any statistic, and with a
    `dbz_ceiling` it is clipped there before that (see `_read_chunk`).
    """
    start_t, end_t = time_range
    chunk = _read_chunk(data, start_t + t_start_idx, end_t + t_start_idx, scaling, dbz_ceiling)
    dim_lengths = chunk.shape
    # Data axes follow the MLCast source-data spec (§4.3): (time, y=height, x=width).
    Dt, dy, dx = deltas
    step_t, step_y, step_x = steps
    total_px = Dt * dy * dx

    # Strided, gap-free time-window starts, absolute-index aligned. The time
    # window count is dim_lengths[0] - Dt + 1 (see _dim_cumsum_window); the
    # x/y stride offsets are 0 because chunk x/y are already absolute.
    off_t = (-(start_t + t_start_idx)) % step_t
    t_rel_strided = np.arange(off_t, dim_lengths[0] - Dt + 1, step_t, dtype=np.int32)
    keep_t = valid_start_mask[t_rel_strided + start_t]  # time-continuity filter
    t_rel_kept = t_rel_strided[keep_t]

    # Build the NaN mask once; (a) drives nan_count, (b) zero-fills the sum pass.
    nan_mask = np.isnan(chunk)  # bool, 1 byte/element

    # --- Pass A: nan_count on the strided candidate grid -------------------------
    ncw_s = _strided_window(nan_mask, deltas, dim_lengths, off_t, steps, keep_t)
    surv_t, surv_y, surv_x = np.where(ncw_s <= max_nan)
    nan_count = ncw_s[surv_t, surv_y, surv_x].astype(np.int32)
    del ncw_s

    # Map strided survivor indices back to chunk-relative / absolute coords.
    idx_t_rel = t_rel_kept[surv_t]
    idx_y = (surv_y * step_y).astype(np.int32)
    idx_x = (surv_x * step_x).astype(np.int32)
    idx_t_abs = (idx_t_rel + (start_t + t_start_idx)).astype(np.int32)

    # --- Pass B: sum -------------------------------------------------------------
    chunk[nan_mask] = 0.0
    sum_vals = _strided_window(chunk, deltas, dim_lengths, off_t, steps, keep_t)[surv_t, surv_y, surv_x]

    # --- Pass C: wet_count -------------------------------------------------------
    # `chunk` is now zero where it was NaN, so `> wet_threshold` is equivalent
    # to (value > threshold AND not NaN).
    wet_mask = chunk > wet_threshold
    wet_count = _strided_window(wet_mask, deltas, dim_lengths, off_t, steps, keep_t)[surv_t, surv_y, surv_x]
    del wet_mask

    # --- Pass D (optional): wet fraction per rain-rate threshold ------------------
    # Same windowed count as pass C, with `>=` on the threshold in the chunk's
    # units; NaN pixels (zero-filled above) are excluded explicitly, since 0 can
    # pass a test in dBZ.
    extra: dict[str, NDArray] = {}
    for test in rain_rate_columns.threshold_tests if rain_rate_columns is not None else ():
        above = chunk > test.threshold if test.strict else chunk >= test.threshold
        above &= ~nan_mask
        count = _strided_window(above, deltas, dim_lengths, off_t, steps, keep_t)[surv_t, surv_y, surv_x]
        extra[test.column] = count.astype(np.float32) / total_px
        del above

    # --- Pass E (optional): mean of the per-pixel saturated rain rate -------------
    sat_column = rain_rate_columns.saturated_column if rain_rate_columns is not None else None
    if sat_column is not None:
        sat = rain_rate_columns.saturated(chunk, nan_mask)
        sat_sum = _strided_window(sat, deltas, dim_lengths, off_t, steps, keep_t)[surv_t, surv_y, surv_x]
        del sat
    del chunk, nan_mask

    # Derived stats.
    valid_count = total_px - nan_count
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_vals = np.where(valid_count > 0, sum_vals / valid_count, np.nan).astype(np.float32)
    frac_wet = wet_count.astype(np.float32) / total_px
    if sat_column is not None:
        with np.errstate(invalid="ignore", divide="ignore"):
            # The prefix-sum differences leave float32 round-off (about -1e-8 on dry windows that
            # follow rain); the statistic is a mean of values in [0, 1], so clip to that range.
            sat_mean = np.clip(sat_sum / np.maximum(valid_count, 1), 0.0, 1.0)
            extra[sat_column] = np.where(valid_count > 0, sat_mean, np.nan).astype(np.float32)

    return {
        "t": idx_t_abs,
        "x": idx_x,
        "y": idx_y,
        "nan_count": nan_count,
        "sum": sum_vals.astype(np.float32),
        "mean": mean_vals,
        "frac_wet": frac_wet,
        **extra,
    }


def _open_parquet_writer(filename: str, schema: pa.Schema) -> pq.ParquetWriter:
    """Create the output's parent directories and open the Parquet writer.

    Called on the main thread before the scan starts, so an unwritable output
    (missing permissions, disk quota, ...) fails immediately rather than
    after reading the first chunks. `schema` is the canonical
    SAMPLING_INDEX_SCHEMA with the mlcast sampling parameters attached as
    metadata (see `sampling_index_spec.build_schema`), so downstream commands
    don't need to parse the filename.
    """
    parent = os.path.dirname(filename)
    if parent:
        os.makedirs(parent, exist_ok=True)
    # Column encodings tuned to the data: `t` is written in ascending order so
    # it delta-encodes to almost nothing; x/y/nan_count are low-cardinality
    # (dictionary); the floats compress better split into byte planes.
    return pq.ParquetWriter(
        filename,
        schema,
        compression="zstd",
        compression_level=9,
        use_dictionary=["x", "y", "nan_count"],
        column_encoding={
            "t": "DELTA_BINARY_PACKED",
            # float statistics, including the optional rain-rate columns
            **{f.name: "BYTE_STREAM_SPLIT" for f in schema if pa.types.is_floating(f.type)},
        },
    )


def _parquet_writer(
    output_queue: Queue,
    writer: pq.ParquetWriter,
    schema: pa.Schema,
    errors: list[BaseException],
) -> None:
    """Drain the queue and stream rows to a Parquet file.

    Each queue item is the dict returned by `_process_chunk`. We buffer
    into Arrow RecordBatches and append to a single ParquetWriter so the
    on-disk file stays a single self-contained parquet.

    A write failure is appended to `errors` for the producer to re-raise.
    The queue is then still drained until the ``None`` sentinel so the
    producer never blocks on a full queue.
    """
    total_rows = 0
    try:
        while (item := output_queue.get()) is not None:
            if item["t"].size == 0:
                continue
            batch = pa.record_batch([pa.array(item[c]) for c in schema.names], schema=schema)
            writer.write_batch(batch)
            total_rows += batch.num_rows
        writer.close()
    except Exception as e:
        errors.append(e)
        while output_queue.get() is not None:
            pass
        return
    logger.info(f"Wrote {total_rows} rows to {writer.where}")


def _resolve_device(requested: str) -> tuple[str, str]:
    """Resolve the compute backend to ('cpu'|'cuda', human label).

    'auto' picks CUDA when PyTorch + a GPU are importable/available, else CPU.
    'cuda' raises ValueError if PyTorch or a GPU is missing. 'cpu' is forced.
    """
    if requested == "cpu":
        return "cpu", "cpu (bottleneck)"
    try:
        import torch
    except ImportError:
        if requested == "cuda":
            raise ValueError("--device cuda requested but PyTorch is not installed.") from None
        return "cpu", "cpu (bottleneck)"
    if torch.cuda.is_available():
        return "cuda", f"cuda ({torch.cuda.get_device_name(0)})"
    if requested == "cuda":
        raise ValueError("--device cuda requested but no CUDA GPU is available.")
    return "cpu", "cpu (bottleneck)"


@contextmanager
def _numpy_hugepages_disabled() -> Iterator[None]:
    """Allocate numpy arrays without ``madvise(MADV_HUGEPAGE)`` inside the block.

    On Linux, numpy advises the kernel to back every allocation of 4 MB or more
    with transparent huge pages (2 MB). With THP ``defrag`` set to ``madvise``
    (Ubuntu's default), a page fault on such memory makes the faulting thread
    compact memory directly when no free 2 MB block is at hand. On a host whose
    RAM is mostly page cache (superjuice: 1.5 TB, about 1.3 TB cached after
    reading the radar Zarr over NFS), that compaction mostly fails, and each
    2 MB fault can then cost about 0.2 s of system time.

    The GPU path suffers most. zarr 3 copies every decoded chunk into the
    output array on its single event-loop thread (``zarr_io``), so all reader
    threads wait on that one thread. That thread first-touches a fresh
    1.3 GB array per time chunk, and when it runs on a fragmented NUMA node the
    whole build stalls: no reads, one thread in R state, system time growing by
    1 s per second. With ordinary 4 kB pages the same copy takes about 0.6 s
    per chunk and never compacts.

    The setting is process-global (not per thread), so it also covers the
    reader and zarr threads. The previous value is restored on exit.

    Yields
    ------
    None
    """
    previous = _np_multiarray._set_madvise_hugepage(False)
    try:
        yield
    finally:
        _np_multiarray._set_madvise_hugepage(previous)


def _prefetched(read_fn, items, lookahead: int, n_workers: int):
    """Yield ``read_fn(item)`` results in submission order, keeping up to
    `lookahead` reads in flight across `n_workers` threads.

    Used by the GPU path to overlap chunk reads/decompression (which release
    the GIL) with GPU compute, so the device stays fed. Memory is bounded by
    `lookahead` chunks.
    """
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        it = iter(items)
        inflight: deque = deque()
        for _ in range(lookahead):
            try:
                inflight.append(ex.submit(read_fn, next(it)))
            except StopIteration:
                break
        while inflight:
            fut = inflight.popleft()
            try:
                inflight.append(ex.submit(read_fn, next(it)))
            except StopIteration:
                pass
            yield fut.result()


def run(args: argparse.Namespace) -> int:
    """Execute the build-sampling-index command."""
    start_time = time.time()
    Dt = args.time_depth
    w = args.width
    h = args.height
    step_T = args.step_t
    step_X = args.step_x
    step_Y = args.step_y
    max_nan = args.max_nan
    n_workers = args.workers
    time_chunk_size = 3 * Dt

    # Window extents and strides in the array's (time, y, x) axis order. Per the
    # MLCast source-data spec the spatial axes are y=height (axis 1) and
    # x=width (axis 2), so height/step_y bind to axis 1 and width/step_x to axis 2.
    deltas = (Dt, h, w)
    steps = (step_T, step_Y, step_X)

    try:
        device, device_label = _resolve_device(args.device)
    except ValueError as e:
        logger.error(str(e))
        return 1
    logger.info(f"Compute backend: {device_label}")

    logger.info(f"Opening Zarr dataset: {args.zarr_path}")
    try:
        zg = zarr.open(args.zarr_path, mode="r")
        data = zg[args.data_var]
        ds = xr.open_zarr(args.zarr_path)
        time_array_full = pd.DatetimeIndex(ds[args.time_var].values)
        logger.info(f"Full dataset shape: T={data.shape[0]}, Y={data.shape[1]}, X={data.shape[2]}")
        logger.info(f"Time range: {time_array_full[0]} to {time_array_full[-1]}")
        var_attrs = dict(ds[args.data_var].attrs)
    except Exception as e:
        logger.error(f"Error loading Zarr dataset: {e}")
        return 1

    # Detect or override the data kind, then resolve the wet-pixel threshold.
    if args.data_kind is not None:
        data_kind = args.data_kind
        logger.info(f"Data kind overridden via --data-kind: {data_kind}")
    else:
        try:
            data_kind = detect_data_kind(var_attrs)
        except ValueError as e:
            logger.error(str(e))
            return 1
        logger.info(
            f"Detected data kind: {data_kind} "
            f"(standard_name={var_attrs.get('standard_name')!r}, "
            f"units={var_attrs.get('units')!r})"
        )
        # `standard_name` alone says nothing about units: CF's canonical rainfall_flux is kg m-2 s-1.
        if data_kind == "rainrate" and not is_mm_per_hour(var_attrs.get("units")):
            logger.error(
                f"Rain-rate data must be in mm/h, got units={var_attrs.get('units')!r}. "
                "If the data is in mm/h anyway, pass --data-kind rainrate."
            )
            return 1

    stat_units = args.stat_units
    if stat_units == "dBZ" and data_kind != "reflectivity":
        logger.error("--stat-units dBZ is only for reflectivity data; this data is rain rate, use 'mm/h'.")
        return 1
    # Reflectivity -> rain rate conversion applied to every chunk (None: data already in `stat_units`).
    scaling = ReflectivityScaling() if data_kind == "reflectivity" and stat_units == "mm/h" else None
    if scaling is not None:
        logger.info(
            f"Statistics in mm/h: Marshall-Palmer Z = {scaling.a:g} R^{scaling.b:g}, "
            f"<= {scaling.dbz_floor:g} dBZ -> 0 mm/h"
        )
    # Reflectivity is clipped at the ceiling the model's input is clipped at, whatever the `stat_units`.
    dbz_ceiling = ReflectivityScaling().dbz_ceiling if data_kind == "reflectivity" else None
    if dbz_ceiling is not None:
        logger.info(f"Reflectivity above {dbz_ceiling:g} dBZ is clipped to {dbz_ceiling:g} dBZ")

    wet_threshold = args.wet_threshold if args.wet_threshold is not None else default_wet_threshold(stat_units)
    logger.info(f"Wet-pixel threshold: {wet_threshold} {stat_units}")

    # Rain-rate columns: the thresholds are rain rates (mm/h) for every data kind.
    # For reflectivity they need the Z-R relation, also when the statistics stay in
    # dBZ (they are then compared in dBZ, see `_rain_rate_columns`).
    thresholds = tuple(
        DEFAULT_WET_FRACTION_THRESHOLDS if args.wet_fraction_thresholds is None else args.wet_fraction_thresholds
    )
    zr = ReflectivityScaling() if data_kind == "reflectivity" else None
    try:
        rain_rate_columns = RainRateColumns(
            wet_fraction_thresholds=thresholds,
            saturated_rr_scale=args.saturated_rr_scale,
            dbz_zr=zr if scaling is None else None,
        )
    except ValueError as e:
        logger.error(str(e))
        return 1
    if thresholds:
        logger.info(f"Wet fraction per rain-rate threshold (mm/h): {', '.join(f'{x:g}' for x in thresholds)}")
    if rain_rate_columns.saturated_column is not None:
        logger.info(
            f"IRENE's sampling statistic: {rain_rate_columns.saturated_column} = window mean of "
            f"1 - exp(-RR / {args.saturated_rr_scale:g} mm/h)"
        )
    # The Z-R constants define the mm/h statistics and the rain-rate columns.
    record_zr = zr if (scaling is not None or rain_rate_columns.columns) else None

    start_date = pd.to_datetime(args.start_date) if args.start_date else time_array_full[0]
    end_date = pd.to_datetime(args.end_date) if args.end_date else time_array_full[-1]

    mask = (time_array_full >= start_date) & (time_array_full <= end_date)
    valid_indices = np.where(mask)[0]
    if len(valid_indices) == 0:
        logger.error(f"No data found between {start_date} and {end_date}")
        return 1

    t_start_idx = valid_indices[0]
    t_end_idx = valid_indices[-1] + 1
    size_T = t_end_idx - t_start_idx
    size_Y = data.shape[1]  # axis 1 = y (height), per the source-data spec
    size_X = data.shape[2]  # axis 2 = x (width)
    time_array = time_array_full[t_start_idx:t_end_idx]

    logger.info(f"Filtered dataset shape: T={size_T}, X={size_X}, Y={size_Y}")
    logger.info(f"Filtered time range: {time_array[0]} to {time_array[-1]}")
    max_t = size_T - Dt + 1
    if max_t < 1:
        logger.error(
            f"The selected time range holds only {size_T} frames but --time-depth is {Dt}: "
            "no datacube fits. Widen the date range or reduce --time-depth."
        )
        return 1

    logger.info("Checking time continuity...")
    expected_step = pd.Timedelta(minutes=args.time_step_minutes)
    time_diffs = time_array[1:] - time_array[:-1]
    gaps = (time_diffs != expected_step).astype(int)
    window_sum = np.convolve(gaps, np.ones(Dt - 1, dtype=int), mode="valid")
    valid_starts_gap = np.where(window_sum == 0)[0]
    logger.info(f"Found {len(valid_starts_gap)} valid time starts without gaps")
    if len(valid_starts_gap) == 0:
        dominant, share = _dominant_time_step(time_diffs)
        if dominant != expected_step:
            dominant_min = dominant / pd.Timedelta(minutes=1)
            hint = (
                f"If that is the dataset's real cadence, rerun with --time-step-minutes {dominant_min:g}."
                if dominant_min == int(dominant_min)
                else "Set --time-step-minutes to the dataset's real cadence."
            )
            logger.error(
                f"0 gap-free time windows: expecting a {args.time_step_minutes}-min step between "
                f"frames (--time-step-minutes) but the dominant observed step is {dominant_min:g} min "
                f"({share:.1%} of {len(time_diffs):,} steps). {hint}"
            )
        else:
            logger.error(
                f"0 gap-free time windows: the time axis matches the expected "
                f"{args.time_step_minutes}-min step, but every window of {Dt} frames spans a gap. "
                "Reduce --time-depth or pick a date range with fewer missing frames."
            )
        return 1
    # Boolean lookup over the filtered time axis for an O(1) continuity test
    # per candidate window start.
    valid_start_mask = np.zeros(size_T, dtype=bool)
    valid_start_mask[valid_starts_gap] = True

    # Peak memory per worker ~= chunk (float32) + cumsum working set + nan_mask (bool).
    # The three cumsum reductions run sequentially, so only one window array is
    # alive at a time.
    chunk_bytes = (time_chunk_size + Dt - 1) * size_X * size_Y * 4
    per_chunk_gb = 2 * chunk_bytes / (1024**3)
    logger.info(f"Estimated memory per chunk: {per_chunk_gb:.2f} GB (pipelined cumsums)")
    logger.info(f"Estimated total memory ({n_workers} workers): {per_chunk_gb * n_workers:.2f} GB")

    t_starts = np.arange(0, max_t, time_chunk_size)
    t_ends = np.minimum(t_starts + time_chunk_size + Dt - 1, size_T)
    t_pairs = np.stack((t_starts, t_ends), axis=1)

    start_str = start_date.strftime("%Y-%m-%d")
    end_str = end_date.strftime("%Y-%m-%d")
    if args.output:
        output_file = os.path.abspath(args.output)
    elif "://" in args.zarr_path:
        logger.error(f"Cannot place the output next to a remote dataset ({args.zarr_path}); pass -o/--output.")
        return 1
    else:
        output_name = DEFAULT_OUTPUT_FILENAME_TEMPLATE.format(
            start_date=start_str,
            end_date=end_str,
            time_depth=Dt,
            width=w,
            height=h,
            step_t=step_T,
            step_x=step_X,
            step_y=step_Y,
            max_nan=max_nan,
        )
        # rstrip so a trailing slash on the store path doesn't make dirname
        # return the store directory itself.
        dataset_dir = os.path.dirname(os.path.abspath(args.zarr_path.rstrip("/")))
        output_file = os.path.join(dataset_dir, output_name)
    if os.path.exists(output_file) and not args.overwrite:
        logger.error(f"File {output_file} already exists. Use --overwrite to replace.")
        return 1
    logger.info(f"Output file: {output_file}")

    metadata = SamplingParameters(
        zarr_path=args.zarr_path,
        data_var=args.data_var,
        time_var=args.time_var,
        start_date=start_date.isoformat(),
        end_date=end_date.isoformat(),
        time_step_minutes=args.time_step_minutes,
        time_depth=Dt,
        width=w,
        height=h,
        step_t=step_T,
        step_x=step_X,
        step_y=step_Y,
        max_nan=max_nan,
        wet_threshold=wet_threshold,
        data_kind=data_kind,
        units=var_attrs.get("units"),
        stat_units=stat_units,
        zr_a=record_zr.a if record_zr is not None else None,
        zr_b=record_zr.b if record_zr is not None else None,
        zr_dbz_floor=record_zr.dbz_floor if record_zr is not None else None,
        zr_dbz_ceiling=dbz_ceiling,
        wet_fraction_thresholds=thresholds,
        saturated_rr_scale=args.saturated_rr_scale,
    )
    schema = build_schema(metadata)

    try:
        writer = _open_parquet_writer(output_file, schema)
    except OSError as e:
        logger.error(f"Cannot write output file {output_file}: {e}")
        return 1

    cfg = Table.grid(padding=(0, 2))
    cfg.add_column(justify="right", style="bold cyan")
    cfg.add_column()
    cfg.add_row("Dataset", f"📦  T={size_T:,}  X={size_X:,}  Y={size_Y:,}")
    cfg.add_row("Time range", f"📅  {time_array[0]:%Y-%m-%d %H:%M} → {time_array[-1]:%Y-%m-%d %H:%M}")
    cfg.add_row("Time step", f"🕒  {args.time_step_minutes} min")
    cfg.add_row("Datacube", f"🧊  {Dt} × {w} × {h}   stride {step_T} × {step_X} × {step_Y}")
    cfg.add_row("Valid starts", f"✅  {len(valid_starts_gap):,} gap-free")
    cfg.add_row("Filters", f"🔍  max_nan={max_nan:,}   wet > {wet_threshold:g} {stat_units}")
    cfg.add_row("Data kind", f"💧  {data_kind}   statistics in {stat_units}")
    if dbz_ceiling is not None:
        ceiling_mmh = ReflectivityScaling().reflectivity_to_rainfall_rate(np.array([dbz_ceiling]))[0]
        cfg.add_row("Ceiling", f"✂️  clipped at {dbz_ceiling:g} dBZ ({ceiling_mmh:.0f} mm/h)")
    if thresholds:
        cfg.add_row("Wet fraction", f"🌧️  at or above {', '.join(f'{x:g}' for x in thresholds)} mm/h")
    if rain_rate_columns.saturated_column is not None:
        cfg.add_row("Saturated", f"🌧️  {rain_rate_columns.saturated_column}: mean of 1 - exp(-RR / s)")
    cfg.add_row("Device", f"⚡  {device_label}")
    if device == "cuda":
        cfg.add_row("Readers", f"🧵  {n_workers} threads")
    else:
        cfg.add_row("Workers", f"🧵  {n_workers}   ~{per_chunk_gb * n_workers:.1f} GB peak")
    cfg.add_row("Output", f"💾  {output_file}")
    console.print(
        Panel(
            cfg,
            title="[bold]📊 mlcast build-sampling-index[/]",
            subtitle=f"[dim]{os.path.basename(args.zarr_path)}[/]",
            border_style="blue",
            expand=False,
        )
    )

    output_queue: Queue = Queue(maxsize=100)
    writer_errors: list[BaseException] = []
    writer_thread = Thread(target=_parquet_writer, args=(output_queue, writer, schema, writer_errors))
    writer_thread.daemon = False
    writer_thread.start()

    def _emit(hits: dict) -> None:
        # Fail fast if the writer thread has died, instead of scanning the
        # whole dataset into a queue nobody writes out.
        if writer_errors:
            raise writer_errors[0]
        output_queue.put(hits)

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
    )
    try:
        if device == "cuda":
            import torch

            from . import _sample_stats_gpu

            dev = torch.device("cuda")

            def _read_gpu_chunk(tp):
                # Runs in the reader threads, so the mm/h conversion overlaps GPU compute.
                s0, e0 = int(tp[0]), int(tp[1])
                return (s0, e0), _read_chunk(data, s0 + t_start_idx, e0 + t_start_idx, scaling, dbz_ceiling)

            # Without huge-page advice: on superjuice the zarr_io thread otherwise
            # stalls for minutes compacting memory (see _numpy_hugepages_disabled).
            with _numpy_hugepages_disabled(), progress:
                task = progress.add_task("🔍 Scanning time chunks (GPU)", total=len(t_starts))
                for time_range, chunk_np in _prefetched(
                    _read_gpu_chunk, t_pairs, lookahead=n_workers + 2, n_workers=max(1, n_workers)
                ):
                    hits = _sample_stats_gpu.process_chunk(
                        time_range,
                        t_start_idx,
                        chunk_np,
                        max_nan,
                        wet_threshold,
                        deltas,
                        steps,
                        valid_start_mask,
                        dev,
                        rain_rate_columns,
                    )
                    _emit(hits)
                    progress.advance(task)
        else:
            process_chunk_partial = partial(
                _process_chunk,
                t_start_idx=t_start_idx,
                data=data,
                max_nan=max_nan,
                wet_threshold=wet_threshold,
                deltas=deltas,
                steps=steps,
                valid_start_mask=valid_start_mask,
                scaling=scaling,
                rain_rate_columns=rain_rate_columns,
                dbz_ceiling=dbz_ceiling,
            )
            with progress:
                task = progress.add_task("🔍 Scanning time chunks", total=len(t_starts))
                with Pool(n_workers) as pool:
                    for hits in pool.imap(process_chunk_partial, t_pairs, chunksize=1):
                        _emit(hits)
                        progress.advance(task)
    finally:
        # Always deliver the sentinel, so the (non-daemon) writer thread exits
        # and the process can terminate even when the scan raised.
        output_queue.put(None)
        writer_thread.join()

    if writer_errors:
        raise writer_errors[0]

    n_rows = pq.read_metadata(output_file).num_rows
    if n_rows == 0:
        console.print(
            Panel(
                f"⚠️  0 datacube candidates survived the filters: every {Dt} × {w} × {h} window "
                f"holds more than max_nan={max_nan:,} NaNs.\n"
                "The window may be larger than the radar coverage, or the selected period all-NaN. "
                "Raise --max-nan or shrink --width/--height/--time-depth.\n"
                f"[dim]💾 {output_file} (empty)[/]",
                title="[bold yellow]⚠️ stats found nothing[/]",
                border_style="yellow",
                expand=False,
            )
        )
        return 1
    console.print(
        Panel(
            f"✅ Wrote [bold]{n_rows:,}[/] datacube candidates "
            f"in [bold]{time.time() - start_time:.1f}s[/]\n"
            f"[dim]💾 {output_file}[/]",
            title="[bold green]🎉 stats complete[/]",
            border_style="green",
            expand=False,
        )
    )
    return 0
