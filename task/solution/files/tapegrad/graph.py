"""Graph bookkeeping: value holders, tensor identities, op nodes and the recording switches.

A tensor is a pair of a :class:`Ref` (its value) and a :class:`Meta` (its place in the graph). Nodes
remember the metas of their inputs, never the input tensors, so recording an op does not keep values
alive. Nothing here points back from a node to its result, hence the graph has no reference cycles.
"""

from __future__ import annotations

import contextlib
import itertools
import traceback
from collections.abc import Callable, Iterator, Sequence
from typing import TYPE_CHECKING, NamedTuple

from tapegrad import device

if TYPE_CHECKING:
    from tapegrad.tensor import Tensor


class GradError(RuntimeError):
    """An operation that the autograd rules do not allow."""


_serials = itertools.count()


def next_serial() -> int:
    """A number larger than all handed out before; it gives tensors their creation order."""
    return next(_serials)


class Ref:
    """One holder of a value. Holders of the same storage share a counter, for copy on write."""

    __slots__ = ("_holders", "buffer")

    def __init__(self, buffer: device.Buffer, holders: list[int] | None = None) -> None:
        self.buffer = buffer
        self._holders = [0] if holders is None else holders
        self._holders[0] += 1

    def __del__(self) -> None:
        self._holders[0] -= 1

    def share(self) -> Ref:
        return Ref(self.buffer, self._holders)

    def view(self, shape: tuple[int, ...]) -> Ref:
        return Ref(device.view(self.buffer, shape), self._holders)

    @property
    def shared(self) -> bool:
        return self._holders[0] > 1

    @property
    def key(self) -> int:
        """Identifies the storage for as long as this holder exists."""
        return id(self._holders)

    def replace(self, buffer: device.Buffer) -> None:
        """Let go of the value and hold ``buffer``, which nothing else holds."""
        self._holders[0] -= 1
        self._holders = [1]
        self.buffer = buffer

    def writable(self) -> device.Buffer:
        """The buffer to write into: a copy is made first if the value has other holders."""
        if self.shared:
            self.replace(device.copy(self.buffer))
        return self.buffer


# The part of the graph above a tensor, as serial numbers only. It outlives consumed ops, so that
# a later call can still tell whether it would have to go through one of them.
Trace = tuple[int, tuple["Trace", ...]]

Hook = Callable[["Tensor"], "Tensor | None"]


class Meta:
    """The identity of a tensor: everything about it except its value."""

    __slots__ = (
        "grad",
        "hooks",
        "node",
        "requires_grad",
        "retain",
        "serial",
        "shape",
        "trace",
        "wrappers",
    )

    def __init__(
        self,
        shape: tuple[int, ...],
        requires_grad: bool = False,
        node: Node | None = None,
        inputs: Sequence[Meta | None] = (),
    ) -> None:
        self.serial = next_serial()
        self.shape = shape
        self.requires_grad = requires_grad
        self.node = node
        self.trace: Trace = (self.serial, tuple(m.trace for m in inputs if m is not None))
        self.grad: Tensor | None = None
        self.hooks: dict[int, Hook] | None = None
        self.retain = False
        # Number of Tensor objects with this identity. The grad can only be read through one of them,
        # so it is dropped with the last one, which also breaks the cycle between a grad and its history.
        self.wrappers = 0


class Rows(NamedTuple):
    """A contribution that only touches the given rows of an input."""

    rows: Sequence[int]
    block: Tensor


# rule(gradient, meta of the result, needed per input, retain_graph) -> contribution per input
Rule = Callable[["Tensor", Meta, Sequence[bool], bool], "list[Tensor | Rows | None]"]


class Node:
    """A recorded op. It is consumed once ``rule``, which holds the saved values, is gone."""

    __slots__ = ("inputs", "rule")

    def __init__(self, inputs: tuple[Meta | None, ...], rule: Rule | None) -> None:
        self.inputs = inputs
        self.rule = rule

    def release(self) -> None:
        self.inputs = ()
        self.rule = None


class HookHandle:
    """Returned by ``register_hook``; it does not keep the tensor or its graph alive."""

    def __init__(self, hooks: dict[int, Hook], key: int) -> None:
        self._hooks = hooks
        self._key = key

    def remove(self) -> None:
        self._hooks.pop(self._key, None)


class _State:
    def __init__(self) -> None:
        self.recording = True
        self.saving = True
        # (first serial inside, metas from before it that recorded ops have used)
        self.collectors: list[tuple[int, dict[Meta, None]]] = []

    def note(self, inputs: Sequence[Meta | None]) -> None:
        for start, captured in self.collectors:
            for meta in inputs:
                if meta is not None and meta.serial < start:
                    captured[meta] = None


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
def saving(enabled: bool) -> Iterator[None]:
    """Whether recorded ops save what they need for differentiation."""
    previous = state.saving
    state.saving = enabled
    try:
        yield
    finally:
        state.saving = previous


@contextlib.contextmanager
def collecting(start: int) -> Iterator[dict[Meta, None]]:
    """Collect the metas older than ``start`` that ops recorded in the block use."""
    captured: dict[Meta, None] = {}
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


def forget_frames(error: BaseException) -> None:
    """Clear the locals that the traceback of ``error`` would otherwise keep alive."""
    pending: list[BaseException | None] = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        traceback.clear_frames(current.__traceback__)
        pending += [current.__cause__, current.__context__]
