"""Generate a Graphviz diagram of the default training_experiment config.

The diagram is kept in two files:

- ``docs/config_diagram.dot``: the graph's DOT source, as produced by
  ``fiddle.graphviz.render``. This is the file that is checked.
- ``docs/config_diagram.svg``: the DOT source rendered with Graphviz's ``dot``,
  for the README. It is regenerated from the DOT file but never compared,
  because the SVG bytes depend on the installed Graphviz version, fonts and
  cairo/pango build.

Run without arguments to regenerate both files (needs the ``dot`` binary):

    uv run python docs/generate_base_experiment_config_diagram.py

Run with --check to verify the DOT source is up to date (used by pre-commit).
The check builds the DOT text in Python and doesn't run ``dot``, so its result
doesn't depend on the Graphviz version, or on Graphviz being installed:

    uv run python docs/generate_base_experiment_config_diagram.py --check
"""

import argparse
import sys
from pathlib import Path

import fiddle as fdl
import fiddle.graphviz as fgv
import graphviz

from mlcast.config import training_experiment

DOCS_DIR = Path(__file__).parent
DOT_PATH = DOCS_DIR / "config_diagram.dot"
SVG_PATH = DOCS_DIR / "config_diagram.svg"
REGENERATE_CMD = "uv run python docs/generate_base_experiment_config_diagram.py"


def render_dot(cfg: fdl.Buildable | None = None) -> str:
    """Return the DOT source of the config graph.

    The source is built by the ``graphviz`` Python package and doesn't run the
    ``dot`` binary. Node names are sequential counters assigned while walking
    the config, not object ids, so the text is deterministic and needs no
    normalisation.

    Parameters
    ----------
    cfg : fdl.Buildable, optional
        Config to draw. Defaults to ``training_experiment.as_buildable()``.

    Returns
    -------
    str
        The DOT source.
    """
    if cfg is None:
        cfg = training_experiment.as_buildable()
    return fgv.render(cfg, max_str_length=40).source


def is_up_to_date(dot_source: str, dot_path: Path = DOT_PATH) -> bool:
    """Check whether the committed DOT file matches ``dot_source`` exactly.

    Parameters
    ----------
    dot_source : str
        Freshly generated DOT source.
    dot_path : Path
        Committed DOT file.

    Returns
    -------
    bool
        True if the file exists and its text equals ``dot_source``.
    """
    return dot_path.exists() and dot_path.read_text() == dot_source


def main() -> None:
    """Generate or verify the base experiment config diagram."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check that the DOT source is up to date rather than regenerating.",
    )
    args = parser.parse_args()

    dot_source = render_dot()

    if args.check:
        if not is_up_to_date(dot_source):
            print(
                "docs/config_diagram.dot is out of date.\n"
                f"Run: {REGENERATE_CMD}\n"
                "and commit docs/config_diagram.dot and docs/config_diagram.svg."
            )
            sys.exit(1)
        print("docs/config_diagram.dot is up to date.")
        return

    DOT_PATH.write_text(dot_source)
    print(f"Written {DOT_PATH}")
    try:
        svg = graphviz.Source(dot_source).pipe(format="svg").decode()
    except graphviz.ExecutableNotFound:
        print(
            f"Graphviz's `dot` was not found, so {SVG_PATH} was not regenerated.\n"
            "Install Graphviz and run the command again."
        )
        sys.exit(1)
    SVG_PATH.write_text(svg)
    print(f"Written {SVG_PATH}")


if __name__ == "__main__":
    main()
