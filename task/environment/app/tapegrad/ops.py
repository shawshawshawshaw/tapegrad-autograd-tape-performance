"""The ops: what each one computes and how it passes a gradient on.

A rule gets the inputs and the result of its op, with the values they had when it was recorded, and
the gradient of the result. Rules are written with the ops themselves, which makes gradients
differentiable again when recording is on.
"""

from __future__ import annotations

import math
import numbers
import operator
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from tapegrad import device
from tapegrad.graph import Meta, Node, Rule, state
from tapegrad.tensor import Tensor

if TYPE_CHECKING:
    from typing_extensions import TypeIs

Shape = tuple[int, ...]


def is_number(x: object) -> TypeIs[float]:
    return isinstance(x, numbers.Real)


def is_operand(x: object) -> bool:
    return isinstance(x, Tensor | numbers.Real)


def record(buffer: device.Buffer, inputs: Sequence[Tensor], rule: Rule, once: bool = False) -> Tensor:
    """Wrap the value of an op, adding it to the graph if recording is on and an input needs a gradient."""
    if not (state.recording and any(x.requires_grad for x in inputs)):
        return Tensor._wrap(buffer)
    state.note(inputs)
    # The node keeps copies: inputs may be changed in place later on.
    saved = [x._copy() for x in inputs]
    node = Node(saved, Tensor._wrap(device.copy(buffer)), rule, once)
    return Tensor._wrap(buffer, Meta(True, node))


def zeros(shape: Shape) -> Tensor:
    return Tensor._wrap(device.full(shape, 0.0))


def _operand(x: Tensor | float) -> Tensor:
    return x if isinstance(x, Tensor) else Tensor._wrap(device.full((), float(x)))


# -- broadcasting ------------------------------------------------------------------------------


def unbroadcast(x: Tensor, shape: Shape) -> Tensor:
    """Sum ``x`` down to ``shape``."""
    return record(device.reduce_to(x._buffer, shape), [x], lambda i, y, g, *_: [expand(g, i[0].shape)])


def expand(x: Tensor, shape: Shape) -> Tensor:
    """Broadcast ``x`` to ``shape``."""
    return record(device.expand(x._buffer, shape), [x], lambda i, y, g, *_: [unbroadcast(g, i[0].shape)])


# -- arithmetic --------------------------------------------------------------------------------


def _binary(name: str, a: Tensor | float, b: Tensor | float, rule: Rule) -> Tensor:
    x, y = _operand(a), _operand(b)

    def reduced(
        i: Sequence[Tensor], out: Tensor, g: Tensor, needed: Sequence[bool], retain: bool
    ) -> Sequence[Tensor | None]:
        full = rule(i, out, g, needed, retain)
        return [None if c is None else unbroadcast(c, t.shape) for c, t in zip(full, i, strict=True)]

    return record(device.binary(name, x._buffer, y._buffer), [x, y], reduced)


def add(a: Tensor | float, b: Tensor | float) -> Tensor:
    return _binary("add", a, b, lambda i, y, g, *_: [g, g])


def sub(a: Tensor | float, b: Tensor | float) -> Tensor:
    return _binary("sub", a, b, lambda i, y, g, *_: [g, neg(g)])


def mul(a: Tensor | float, b: Tensor | float) -> Tensor:
    return _binary("mul", a, b, lambda i, y, g, *_: [mul(g, i[1]), mul(g, i[0])])


def div(a: Tensor | float, b: Tensor | float) -> Tensor:
    return _binary("div", a, b, lambda i, y, g, *_: [div(g, i[1]), neg(div(mul(g, y), i[1]))])


# -- element-wise ------------------------------------------------------------------------------


def _unary(name: str, x: Tensor, rule: Rule) -> Tensor:
    return record(device.unary(name, x._buffer), [x], rule)


def neg(x: Tensor) -> Tensor:
    return _unary("neg", x, lambda i, y, g, *_: [neg(g)])


def exp(x: Tensor) -> Tensor:
    return _unary("exp", x, lambda i, y, g, *_: [mul(g, y)])


def log(x: Tensor) -> Tensor:
    return _unary("log", x, lambda i, y, g, *_: [div(g, i[0])])


def sqrt(x: Tensor) -> Tensor:
    return _unary("sqrt", x, lambda i, y, g, *_: [div(g, mul(y, 2.0))])


def tanh(x: Tensor) -> Tensor:
    return _unary("tanh", x, lambda i, y, g, *_: [mul(g, sub(1.0, mul(y, y)))])


def _positive(x: Tensor) -> Tensor:
    return Tensor._wrap(device.unary("positive", x._buffer))


def relu(x: Tensor) -> Tensor:
    return _unary("relu", x, lambda i, y, g, *_: [mul(g, _positive(i[0]))])


def logsumexp(x: Tensor) -> Tensor:
    return record(device.logsumexp(x._buffer), [x], lambda i, y, g, *_: [mul(g, exp(sub(i[0], y)))])


# -- matrices ----------------------------------------------------------------------------------


def matmul(a: Tensor, b: Tensor, transpose_a: bool = False, transpose_b: bool = False) -> Tensor:
    if transpose_a:
        return matmul(transpose(a), b, False, transpose_b)
    if transpose_b:
        return matmul(a, transpose(b))
    return record(
        device.matmul(a._buffer, b._buffer),
        [a, b],
        lambda i, y, g, *_: [matmul(g, transpose(i[1])), matmul(transpose(i[0]), g)],
    )


def transpose(x: Tensor) -> Tensor:
    return record(device.transpose(x._buffer), [x], lambda i, y, g, *_: [transpose(g)])


# -- shapes ------------------------------------------------------------------------------------


def reshape(x: Tensor, shape: Sequence[int]) -> Tensor:
    wanted = tuple(operator.index(n) for n in shape)
    value = device.view(device.copy(x._buffer), wanted)
    return record(value, [x], lambda i, y, g, *_: [reshape(g, i[0].shape)])


def clone(x: Tensor) -> Tensor:
    return record(device.copy(x._buffer), [x], lambda i, y, g, *_: [g])


def _axes(axis: int | Sequence[int] | None, ndim: int) -> set[int]:
    if axis is None:
        return set(range(ndim))
    chosen = axis if isinstance(axis, tuple | list) else [axis]
    axes = {range(ndim)[operator.index(a)] for a in chosen}
    if len(axes) != len(chosen):
        raise ValueError("an axis is given twice")
    return axes


def total(x: Tensor, axis: int | Sequence[int] | None = None, keepdims: bool = False) -> Tensor:
    """``x.sum(axis, keepdims)``."""
    axes = _axes(axis, len(x.shape))
    result = unbroadcast(x, tuple(1 if i in axes else n for i, n in enumerate(x.shape)))
    if keepdims:
        return result
    return reshape(result, [n for i, n in enumerate(x.shape) if i not in axes])


def mean(x: Tensor, axis: int | Sequence[int] | None = None, keepdims: bool = False) -> Tensor:
    count = math.prod(x.shape[i] for i in _axes(axis, len(x.shape)))
    return div(total(x, axis, keepdims), count)


# -- rows --------------------------------------------------------------------------------------


def getitem(x: Tensor, index: Any) -> Tensor:
    if not x.shape:
        raise TypeError("a 0-d tensor cannot be indexed")
    if isinstance(index, slice):
        if index.step is not None:
            raise ValueError("slices with a step are not supported")
        return take(x, range(x.shape[0])[index])
    return reshape(take(x, [operator.index(index)]), x.shape[1:])


def take(x: Tensor, rows: Sequence[int]) -> Tensor:
    if not x.shape:
        raise TypeError("a 0-d tensor has no rows")
    length = range(x.shape[0])
    chosen = [length[operator.index(row)] for row in rows]
    return record(
        device.take_rows(x._buffer, chosen), [x], lambda i, y, g, *_: [scatter(g, chosen, i[0].shape)]
    )


def scatter(block: Tensor, rows: Sequence[int], shape: Shape) -> Tensor:
    """Zeros of ``shape`` with ``block[i]`` added to row ``rows[i]``: the transpose of ``take``."""
    value = device.full(shape, 0.0)
    device.add_rows(value, rows, block._buffer)
    return record(value, [block], lambda i, y, g, *_: [take(g, rows)])


def _concat_rule(
    inputs: Sequence[Tensor], out: Tensor, g: Tensor, needed: Sequence[bool], retain: bool
) -> Sequence[Tensor | None]:
    parts = []
    start = 0
    for x in inputs:
        parts.append(getitem(g, slice(start, start + x.shape[0])))
        start += x.shape[0]
    return parts


def concat(tensors: Sequence[Tensor]) -> Tensor:
    """Join tensors along axis 0."""
    parts = list(tensors)
    if not parts:
        raise ValueError("concat needs at least one tensor")
    return record(device.concat([part._buffer for part in parts]), parts, _concat_rule)
