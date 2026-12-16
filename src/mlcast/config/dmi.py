"""DMI 500m/10min radar composite (v012) ConvGRU training config.

Derives from the default `training_experiment` config graph (same model,
optimizer, and trainer defaults), swapping in DMI-specific dataset paths,
forecast horizon, and fixed calendar-year splits instead of the default
ratio split.
"""

import datetime

import fiddle as fdl
from pytorch_lightning.callbacks import ModelCheckpoint

from ..data.source_data.sampling import StridedSelector
from .base import Experiment, training_experiment
from .fiddlers import set_variables, use_mlflow_logger

ZARR_PATH = "/dmidata/projects/radar/products/composite/zarrComposite/tmp_folder/DMI_500m_10min_v012.zarr"
INDEX_PATH = (
    "/dmidata/projects/cloudphysics/mlcast/sampling_index_2016-02-29-2025-12-31_24x256x256_3x16x16_10000.parquet"
)
MLFLOW_TRACKING_URI = "https://mlflow.dmidev.org/"
CHECKPOINT_EVERY_HOURS = 3
# Fixed evaluation sets: this many windows strided across each of the val and test
# years, and the seed for the val ensemble noise. For val, the same windows and seed as
# `examples/scripts/val_diagnostics.py --check checkpoints` (defaults `--n-windows 2000`,
# `--seed 0`), so a run's logged `val_loss` is that script's "all" column. The strided
# set also bounds `trainer.test()`, which took 15 h on the whole 2025 split.
EVAL_N_WINDOWS = 2000
VAL_SEED = 0


def dmi_500m_10min_convgru_experiment() -> fdl.Config[Experiment]:
    """Build a Fiddle config for ConvGRU training on DMI's 500m/10min composite.

    Starts from `training_experiment.as_buildable()` (same model/optimizer/
    trainer defaults) and overrides:

    - the dataset factory's `zarr_path`/`index_path` to point at the DMI
      composite and its precomputed sampling index;
    - `input_steps`/`forecast_steps` to 6/18 (1h in -> 3h lead), summing to
      exactly the sampling index's 24-frame/10-min datacube depth -- see
      the index filename's `{time_depth}x{width}x{height}` field;
    - `standard_names` to `["equivalent_reflectivity_factor"]`, via the
      `set_variables` fiddler so the network's `input_channels` stays in
      sync;
    - `batch_size` to 32 (default 16 left the A40 on ohm.dmi.dk at ~43%
      memory utilization);
    - `data.splits` to fixed date ranges (2019-07-13 to 2023 train, since
      earlier data is missing / 2024 val / 2025 test) instead of the
      default ratio split, so the 2025
      test season can never be contaminated by a ratio boundary landing
      mid-year;
    - fixed, time-spread val and test sets: the eval selector keeps
      `EVAL_N_WINDOWS` windows strided across each split's year (after the
      default uniform 10% eval selection), each sample starting at its
      indexed window's first step (`window_start` "first"; train keeps a
      random start), with the val ensemble noise seeded by `VAL_SEED` -- so
      the logged `val_loss` is the same on every pass and comparable between
      runs and checkpoints (the default scores the first `limit_val_batches`
      batches of the time-sorted val set, i.e. the first hours of
      1 January, with random window offsets and noise), and `trainer.test()`
      scores 2000 windows over 2025 instead of the whole split (15 h). Don't
      set `limit_val_batches` or `limit_test_batches`: they would score only
      the start of the year (`validate_config` contract 5 refuses it);
    - `save_on_train_epoch_end=True` on the `train_loss_epoch` checkpoint,
      which otherwise runs after every validation and, with mid-epoch
      validation (`val_check_interval`), fails because `train_loss_epoch`
      isn't logged until the epoch ends;
    - an extra checkpoint callback saving a checkpoint every
      `CHECKPOINT_EVERY_HOURS` hours of training, kept alongside the
      best-loss checkpoints;
    - the trainer logger to MLflow, pointed at the project's tracking
      server.

    Not `@auto_config`-decorated, deliberately: that decorator only
    supports constructing a graph fresh (as if eager), not mutating an
    existing one -- a multi-level attribute-assignment target off a
    dataclass-typed config (e.g. `cfg.data.dataset_factory.zarr_path = ...`
    where `cfg` is an inlined `training_experiment()` call) raises inside
    an `@auto_config` body, and routing it through a plain helper function
    doesn't help either: calls to non-`@auto_config` functions from inside
    an `@auto_config` body never execute -- they get wrapped as inert
    config nodes, the same mechanism that turns `ConvGruModel(...)` into
    `fdl.Config(ConvGruModel, ...)`. A plain function that returns a
    `fdl.Config` directly works identically from the CLI --
    `fiddle.absl_flags` calls a resolved target directly whenever it isn't
    an `AutoConfig` instance -- and for `--config set:...` overrides on
    top.

    Call `mlcast train --config=config:dmi_500m_10min_convgru_experiment`,
    optionally with further `--config set:...` overrides on top, exactly
    as for the default config.

    Returns
    -------
    fdl.Config[Experiment]
        Buildable experiment config with model, data, and trainer.
    """
    cfg = training_experiment.as_buildable()

    cfg.data.dataset_factory.zarr_path = ZARR_PATH
    cfg.data.dataset_factory.index_path = INDEX_PATH
    cfg.data.dataset_factory.input_steps = 6
    cfg.data.dataset_factory.forecast_steps = 18
    set_variables(cfg, standard_names=["equivalent_reflectivity_factor"])

    # Default batch_size=16 left the A40 on ohm.dmi.dk at ~43% memory
    # utilization; double it rather than leaving headroom unused.
    cfg.data.batch_size = 32

    # Tuple-range mode (see mlcast.data.splits): explicit inclusive date
    # ranges, not mlcast's default fraction-of-timeline split.
    cfg.data.splits = {
        "time": {
            "train": ("2019-07-13", "2023-12-31"),
            "val": ("2024-01-01", "2024-12-31"),
            "test": ("2025-01-01", "2025-12-31"),
        }
    }

    # Fixed val and test sets (see EVAL_N_WINDOWS): the base eval selector's uniform 10%,
    # then strided over each split's year. Score the whole set each time: don't set
    # `limit_val_batches`/`limit_test_batches`, or only the start of the year is scored.
    cfg.data.eval_selector = fdl.Config(StridedSelector, n_windows=EVAL_N_WINDOWS, base=cfg.data.eval_selector)
    # Samples (6 + forecast_steps) can be shorter than the index's 24-step windows (B0
    # trained with 12 forecast steps): train draws a random start in the window on every
    # access, val and test start at its first step, so their samples are fixed.
    cfg.data.window_start = {"train": "random", "val": "first", "test": "first"}
    cfg.pl_module.val_seed = VAL_SEED

    # callbacks[1] is the base config's ModelCheckpoint(monitor="train_loss_epoch"). Unset,
    # Lightning saves it after every validation when validation runs mid-epoch, before
    # `train_loss_epoch` exists, and the run crashes at its first validation.
    cfg.trainer.callbacks[1].save_on_train_epoch_end = True

    # Time-based checkpoints (Lightning's ModelCheckpoint `train_time_interval`,
    # checked at the end of each training batch), kept alongside the
    # best-val_loss/train_loss checkpoints. `save_top_k=-1` keeps every one; the
    # distinct filename prefix stops them colliding with the top-k callbacks'
    # default `{epoch}-{step}` names. The timedelta is itself an fdl.Config so
    # the config graph stays serialisable to YAML.
    cfg.trainer.callbacks.append(
        fdl.Config(
            ModelCheckpoint,
            filename=f"every-{CHECKPOINT_EVERY_HOURS}h-{{epoch}}-{{step}}",
            save_top_k=-1,
            train_time_interval=fdl.Config(datetime.timedelta, hours=CHECKPOINT_EVERY_HOURS),
        )
    )

    cfg.trainer.logger.name = "dmi-500m-10min-convgru"
    use_mlflow_logger(cfg, tracking_uri=MLFLOW_TRACKING_URI)

    return cfg
