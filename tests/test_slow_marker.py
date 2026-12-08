"""Tests that tests marked ``slow`` only run when asked for."""

from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

CONFTEST_PATH = Path(__file__).parent / "conftest.py"

SLOW_AND_FAST_TESTS = """
import pytest


@pytest.mark.slow
def test_slow() -> None:
    pass


def test_fast() -> None:
    pass
"""


@pytest.mark.parametrize(
    ("args", "expected_outcomes"),
    [
        ([], {"passed": 1, "skipped": 1}),
        (["--run-slow"], {"passed": 2}),
        (["-m", "slow"], {"passed": 1, "deselected": 1}),
        (["-m", "not slow"], {"passed": 1, "deselected": 1}),
    ],
)
def test_slow_tests_run_only_when_asked_for(
    pytester: pytest.Pytester, args: list[str], expected_outcomes: dict[str, int]
) -> None:
    """Slow tests are skipped by default and run with ``--run-slow`` or ``-m slow``."""
    pytester.makeconftest(CONFTEST_PATH.read_text())
    pytester.makeini("[pytest]\nmarkers =\n    slow: slow tests\n")
    pytester.makepyfile(SLOW_AND_FAST_TESTS)

    result = pytester.runpytest(*args)

    result.assert_outcomes(**expected_outcomes)
