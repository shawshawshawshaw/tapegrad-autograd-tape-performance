"""Checkpoints: one op that saves its arguments and calls the function again to differentiate."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from tapegrad import engine, ops
from tapegrad.graph import (
    Meta,
    Rows,
    Rule,
    collecting,
    enable_grad,
    forget_frames,
    is_recording,
    next_serial,
    saving,
    state,
)
from tapegrad.tensor import Tensor


def _call(fn: Callable[..., Tensor], args: Sequence[Tensor]) -> Tensor:
    result = fn(*args)
    if not isinstance(result, Tensor):
        raise TypeError("the function of a checkpoint must return one tensor")
    return result


def checkpoint(fn: Callable[..., Tensor], *args: Tensor) -> Tensor:
    """``fn(*args)`` as a single op that does not keep what is computed inside ``fn``."""
    if not all(isinstance(a, Tensor) for a in args):
        raise TypeError("the arguments of a checkpoint must be tensors")
    if not is_recording():
        with saving(False):
            return _call(fn, [a.detach() for a in args]).detach()
    start = next_serial()
    wrappers = [Tensor._wrap(a._ref.share(), Meta(a.shape, a.requires_grad)) for a in args]
    with saving(False), collecting(start) as captured:
        try:
            result = _call(fn, wrappers)
        except BaseException as error:
            forget_frames(error)
            wrappers.clear()
            captured.clear()
            raise
    value = result._ref.share()
    del result, wrappers
    metas = [a._meta if a.requires_grad else None for a in args] + list(captured)
    return ops.record(value, metas, lambda: _rule(fn, [ops.Saved(a) for a in args], list(captured)))


def _argument(saved: ops.Saved, needed: bool, create_graph: bool) -> Tensor:
    """A new tensor with a saved argument's value, at which the inner sweep stops."""
    if not create_graph:
        return Tensor._wrap(saved.ref.share(), Meta(saved.ref.buffer.shape, needed))
    # The gradients are to be differentiated again, so it must lead back to the argument.
    argument = saved.get()
    return ops.clone(argument) if argument.requires_grad else argument.detach()


def _rule(fn: Callable[..., Tensor], saved: list[ops.Saved], captured: list[Meta]) -> Rule:
    def rule(g: Tensor, out: Meta, needed: Sequence[bool], retain: bool) -> list[Tensor | Rows | None]:
        create_graph = state.recording
        start = next_serial()
        wanted = needed[: len(saved)]
        args = [_argument(s, need, create_graph) for s, need in zip(saved, wanted, strict=True)]
        boundary = {a._meta.serial for a in args}
        sources = [a._meta for a in args] + captured
        targets = [m if need else None for m, need in zip(sources, needed, strict=True)]
        with enable_grad(), saving(True):
            result = _call(fn, args)
        grads = engine.inner_gradients(
            result,
            g,
            {m.serial for m in targets if m is not None},
            # Stop at the arguments and at everything that existed before this call of ``fn``.
            lambda meta: meta.serial < start or meta.serial in boundary,
            retain and create_graph,
            create_graph,
        )
        return [None if m is None else grads.get(m.serial) for m in targets]

    return rule
