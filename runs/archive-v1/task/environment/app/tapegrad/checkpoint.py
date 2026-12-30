"""Checkpoints: one op that saves its arguments and calls the function again to differentiate."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from tapegrad import engine, ops
from tapegrad.graph import Meta, Rule, collecting, enable_grad, is_recording, next_serial, state
from tapegrad.tensor import Tensor


def _call(fn: Callable[..., Tensor], args: Sequence[Tensor]) -> Tensor:
    result = fn(*args)
    if not isinstance(result, Tensor):
        raise TypeError("the function of a checkpoint must return one tensor")
    return result


def _argument(tensor: Tensor) -> Tensor:
    """A new tensor with the value of an argument, for a call of the function."""
    return Tensor._wrap(tensor.detach()._buffer, Meta(tensor.requires_grad))


def checkpoint(fn: Callable[..., Tensor], *args: Tensor) -> Tensor:
    """``fn(*args)`` as a single op that calls ``fn`` again when it is differentiated."""
    if not all(isinstance(a, Tensor) for a in args):
        raise TypeError("the arguments of a checkpoint must be tensors")
    if not is_recording():
        return _call(fn, [a.detach() for a in args]).detach()
    start = next_serial()
    with collecting(start) as captured:
        result = _call(fn, [_argument(a) for a in args])
    return ops.record(result._buffer, [*args, *captured.values()], _rule(fn, len(args)), once=True)


def _rule(fn: Callable[..., Tensor], count: int) -> Rule:
    def rule(
        inputs: Sequence[Tensor], out: Tensor, g: Tensor, needed: Sequence[bool], retain: bool
    ) -> Sequence[Tensor | None]:
        create_graph = state.recording
        start = next_serial()
        saved = inputs[:count]
        # To be differentiated again, the gradients must lead back to the arguments.
        args = [ops.clone(a) if create_graph and a.requires_grad else _argument(a) for a in saved]
        sources = args + list(inputs[count:])
        boundary = {a._meta.serial for a in args}
        with enable_grad():
            result = _call(fn, args)
        grads = engine.inner_gradients(
            result,
            g,
            {t._meta.serial for t, need in zip(sources, needed, strict=True) if need},
            # Stop at the arguments and at everything that existed before this call of ``fn``.
            lambda meta: meta.serial < start or meta.serial in boundary,
            retain and create_graph,
            create_graph,
        )
        return [
            (grads[t._meta.serial] if t._meta.serial in grads else ops.zeros(t.shape)) if need else None
            for t, need in zip(sources, needed, strict=True)
        ]

    return rule
