"""The hidden tests: the directed cases of ``cases.py`` by group, and random programs against ``model.py``.

Every case runs on its own and with a limit of processor time, so that a busy machine does no harm; a test reports all its cases that fail.
"""

from __future__ import annotations

import gc
import importlib
import signal
from typing import Any

import cases
import pytest

tapegrad: Any = importlib.import_module("tapegrad")
importlib.import_module("tapegrad.device")

CASE_SECONDS = 12
MAX_TIMEOUTS = 3


class TimeUp(BaseException):
    pass


def _ring(*_: object) -> None:
    raise TimeUp


def _run(group: str, seconds: int = CASE_SECONDS) -> None:
    problems, timeouts = [], 0
    signal.signal(signal.SIGPROF, _ring)
    for case in cases.GROUPS[group]:
        if timeouts == MAX_TIMEOUTS:
            problems.append("(the remaining cases were not run)")
            break
        clause = (case.__doc__ or "").strip().splitlines()[0]
        signal.setitimer(signal.ITIMER_PROF, seconds)
        try:
            cases.run_case(tapegrad, case)
        except TimeUp:
            timeouts += 1
            problems.append(f"{case.__name__} [{clause}]: not finished after {seconds} s of processor time")
        except Exception as error:
            problems.append(f"{case.__name__} [{clause}]: {type(error).__name__}: {str(error)[:300]}")
        finally:
            signal.setitimer(signal.ITIMER_PROF, 0)
            gc.enable()
    if problems:
        pytest.fail(
            f"{len(problems)} of {len(cases.GROUPS[group])} cases:\n" + "\n".join(problems), pytrace=False
        )


def test_01_shared_subgraphs() -> None:
    _run("shared_subgraphs")


def test_02_only_used_ops() -> None:
    _run("only_used_ops")


def test_03_handling_order_and_hooks() -> None:
    _run("handling_order_and_hooks")


def test_04_consume_and_failure() -> None:
    _run("consume_and_failure")


def test_05_values_are_independent() -> None:
    _run("values_are_independent")


def test_06_in_place_storage() -> None:
    _run("in_place_storage")


def test_07_what_ops_save() -> None:
    _run("what_ops_save")


def test_08_release_during_call() -> None:
    _run("release_during_call")


def test_09_rows_and_slices() -> None:
    _run("rows_and_slices")


def test_10_higher_order() -> None:
    _run("higher_order")


def test_11_checkpoint() -> None:
    _run("checkpoint")


def test_12_optimizers() -> None:
    _run("optimizers")


def test_13_depth_and_width() -> None:
    _run("depth_and_width", 60)


def test_14_random_programs() -> None:
    _run("random_programs")
