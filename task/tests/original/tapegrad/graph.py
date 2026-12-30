"""Graph bookkeeping: tensor identities, op nodes and the recording switches."""

from __future__ import annotations

import contextlib
import itertools
from collections.abc import Callable, Iterator, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tapegrad.tensor import Tensor


class GradError(RuntimeError):
    """An operation that the autograd rules do not allow."""


_serials = itertools.count()


def next_serial() -> int:
    """A number larger than all handed out before; it gives tensors their creation order."""
    return next(_serials)


Hook = Callable[["Tensor"], "Tensor | None"]
# rule(inputs, result, gradient, needed per input, retain_graph) -> one contribution per input
Rule = Callable[["Sequence[Tensor]", "Tensor", "Tensor", Sequence[bool], bool], "Sequence[Tensor | None]"]


class Meta:
    """The identity of a tensor: everything about it except its value."""

    __slots__ = ("grad", "hooks", "node", "requires_grad", "retain", "serial")

    def __init__(self, requires_grad: bool = False, node: Node | None = None) -> None:
        self.serial = next_serial()
        self.requires_grad = requires_grad
        self.node = node
        self.grad: Tensor | None = None
        self.hooks: dict[int, Hook] = {}
        self.retain = False


class Node:
    """A recorded op: its inputs and its result with the values they had, and its rule."""

    __slots__ = ("consumed", "inputs", "once", "result", "rule")

    def __init__(self, inputs: Sequence[Tensor], result: Tensor, rule: Rule, once: bool = False) -> None:
        self.inputs = list(inputs)
        self.result = result
        self.rule = rule
        self.once = once  # the rule may run only once per call
        self.consumed = False


class HookHandle:
    """Returned by ``register_hook``."""

    def __init__(self, hooks: dict[int, Hook], key: int) -> None:
        self._hooks = hooks
        self._key = key

    def remove(self) -> None:
        self._hooks.pop(self._key, None)


class _State:
    def __init__(self) -> None:
        self.recording = True
        # (first serial inside, tensors from before it that recorded ops have used)
        self.collectors: list[tuple[int, dict[int, Tensor]]] = []

    def note(self, inputs: Sequence[Tensor]) -> None:
        for start, captured in self.collectors:
            for tensor in inputs:
                if tensor.requires_grad and tensor._meta.serial < start:
                    captured.setdefault(tensor._meta.serial, tensor)


state = _State()


@contextlib.contextmanager
def recording(enabled: bool) -> Iterator[None]:
    previous = state.recording
    state.recording = enabled
    try:
        yield
    finally:
        state.recording = previous


@contextlib.contextmanager
def collecting(start: int) -> Iterator[dict[int, Tensor]]:
    """Collect the tensors older than ``start`` that ops recorded in the block use."""
    captured: dict[int, Tensor] = {}
    state.collectors.append((start, captured))
    try:
        yield captured
    finally:
        state.collectors.pop()


def no_grad() -> contextlib.AbstractContextManager[None]:
    """Turn recording off for the duration of a ``with`` block."""
    return recording(False)


def enable_grad() -> contextlib.AbstractContextManager[None]:
    """Turn recording on for the duration of a ``with`` block."""
    return recording(True)


def is_recording() -> bool:
    return state.recording
