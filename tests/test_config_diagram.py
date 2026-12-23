"""Tests for ``docs/generate_base_experiment_config_diagram.py --check``.

The check compares the config graph's DOT source with the committed
``docs/config_diagram.dot``; it doesn't run Graphviz's ``dot`` binary, so these
tests pass whether or not Graphviz is installed.
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

import fiddle as fdl
import pytest

from mlcast.config import training_experiment

_REPO = Path(__file__).parents[1]
_SCRIPT = _REPO / "docs" / "generate_base_experiment_config_diagram.py"
_spec = importlib.util.spec_from_file_location("config_diagram", _SCRIPT)
diagram = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(diagram)


def _changed_base_config() -> fdl.Buildable:
    """Return the base experiment config with one argument changed."""
    cfg = training_experiment.as_buildable()
    cfg.trainer.max_epochs = cfg.trainer.max_epochs + 1
    return cfg


def test_check_passes_on_committed_files() -> None:
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), "--check"],
        capture_output=True,
        text=True,
        cwd=_REPO,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "up to date" in result.stdout


def test_dot_source_is_deterministic() -> None:
    assert diagram.render_dot() == diagram.render_dot()


def test_changed_base_config_is_detected() -> None:
    assert diagram.is_up_to_date(diagram.render_dot())
    assert not diagram.is_up_to_date(diagram.render_dot(_changed_base_config()))


def test_check_fails_after_base_config_change(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class _ChangedExperiment:
        def as_buildable(self) -> fdl.Buildable:
            return _changed_base_config()

    monkeypatch.setattr(diagram, "training_experiment", _ChangedExperiment())
    monkeypatch.setattr(sys, "argv", [str(_SCRIPT), "--check"])

    with pytest.raises(SystemExit) as exc:
        diagram.main()

    assert exc.value.code == 1
    assert "out of date" in capsys.readouterr().out
