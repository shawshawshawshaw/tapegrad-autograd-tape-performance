"""The ops: what each one computes, what it saves and how it passes a gradient on.

A rule is built by a factory that receives only what the rule may hold on to (shapes, numbers and
:class:`Saved` values), so that it cannot keep anything else alive. Rules are written with the ops
themselves, which makes gradients differentiable again when recording is on.
"""

from __future__ import annotations

import math
import numbers
import operator
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from tapegrad import device
from tapegrad.graph import Meta, Node, Ref, Rows, Rule, state
from tapegrad.tensor import Tensor

if TYPE_CHECKING:
    from typing_extensions import TypeIs

Shape = tuple[int, ...]


def is_number(x: object) -> TypeIs[float]:
    return isinstance(x, numbers.Real)


def is_operand(x: object) -> bool:
    return isinstance(x, Tensor | numbers.Real)


class Saved:
    """The value an input had when an op was recorded, and where its gradient goes."""

    __slots__ = ("meta", "ref")

    def __init__(self, tensor: Tensor) -> None:
        self.ref = tensor._ref.share()
        self.meta = tensor._meta

    def get(self) -> Tensor:
        return Tensor._wrap(self.ref.share(), self.meta)


def _restore(ref: Ref, meta: Meta) -> Tensor:
    """A saved result as a tensor. Only the value is saved: a node must not hold its result's meta."""
    return Tensor._wrap(ref.share(), meta)


def record(ref: Ref, metas: Sequence[Meta | None], make_rule: Callable[[], Rule]) -> Tensor:
    """Wrap the value of an op, adding it to the graph if recording is on and an input needs a gradient.

    ``metas`` has one entry per input: its meta if it requires a gradient, else ``None``.
    """
    shape = ref.buffer.shape
    if not (state.recording and any(meta is not None for meta in metas)):
        return Tensor._wrap(ref, Meta(shape))
    state.note(metas)
    node = Node(tuple(metas), make_rule()) if state.saving else Node((), None)
    return Tensor._wrap(ref, Meta(shape, True, node, metas))


def _apply(ref: Ref, inputs: Sequence[Tensor | float], make_rule: Callable[[Ref], Rule]) -> Tensor:
    """:func:`record` for tensor or number inputs; ``make_rule`` gets the result, to save it."""
    metas = [x._meta if isinstance(x, Tensor) and x.requires_grad else None for x in inputs]
    return record(ref, metas, lambda: make_rule(ref))


def _shape(x: Tensor | float) -> Shape:
    return x.shape if isinstance(x, Tensor) else ()


def _buffer(x: Tensor | float) -> device.Buffer | float:
    """The value as device sees it: a buffer for tensors, a plain number for literals (7.3)."""
    return x._ref.buffer if isinstance(x, Tensor) else x


def _wants_grad(x: Tensor | float) -> bool:
    return isinstance(x, Tensor) and x.requires_grad


def _binary(name: str, a: Tensor | float, b: Tensor | float) -> Ref:
    return Ref(device.binary(name, _buffer(a), _buffer(b)))


# -- broadcasting ------------------------------------------------------------------------------


def unbroadcast(x: Tensor, shape: Shape) -> Tensor:
    """Sum ``x`` down to ``shape``."""
    if x.shape == shape:
        return x
    source = x.shape
    ref = Ref(device.reduce_to(x._ref.buffer, shape))
    return _apply(ref, [x], lambda _: lambda g, out, needed, retain: [expand(g, source)])


def expand(x: Tensor, shape: Shape) -> Tensor:
    """Broadcast ``x`` to ``shape``."""
    if x.shape == shape:
        return x
    source = x.shape
    ref = Ref(device.expand(x._ref.buffer, shape))
    return _apply(ref, [x], lambda _: lambda g, out, needed, retain: [unbroadcast(g, source)])


# -- arithmetic --------------------------------------------------------------------------------


def _sum_rule(shape_a: Shape, shape_b: Shape, sign: int) -> Rule:
    def rule(g: Tensor, out: Meta, needed: Sequence[bool], retain: bool) -> list[Tensor | Rows | None]:
        first = unbroadcast(g, shape_a) if needed[0] else None
        second = None
        if needed[1]:
            second = unbroadcast(g, shape_b)
            if sign < 0:
                second = neg(second)
        return [first, second]

    return rule


def add(a: Tensor | float, b: Tensor | float) -> Tensor:
    return _apply(_binary("add", a, b), [a, b], lambda _: _sum_rule(_shape(a), _shape(b), 1))


def sub(a: Tensor | float, b: Tensor | float) -> Tensor:
    return _apply(_binary("sub", a, b), [a, b], lambda _: _sum_rule(_shape(a), _shape(b), -1))


def accumulate(total: Tensor, extra: Tensor) -> Tensor:
    """``total + extra``, written into the storage of ``total``, which must not be used afterwards."""
    device.add_scaled(total._ref.writable(), extra._ref.buffer)
    shape = total.shape
    metas = [t._meta if t.requires_grad else None for t in (total, extra)]
    return record(total._ref, metas, lambda: _sum_rule(shape, shape, 1))


def _mul_rule(shape_a: Shape, shape_b: Shape, a: Saved | None, b: Saved | None) -> Rule:
    def rule(g: Tensor, out: Meta, needed: Sequence[bool], retain: bool) -> list[Tensor | Rows | None]:
        return [
            unbroadcast(mul(g, b.get()), shape_a) if needed[0] and b is not None else None,
            unbroadcast(mul(g, a.get()), shape_b) if needed[1] and a is not None else None,
        ]

    return rule


def _scale_rule(factor: float) -> Rule:
    return lambda g, out, needed, retain: [mul(g, factor)]


def mul(a: Tensor | float, b: Tensor | float) -> Tensor:
    if is_number(a):
        a, b = b, a
    assert isinstance(a, Tensor)
    if is_number(b):
        factor = float(b)
        return _apply(Ref(device.scale(a._ref.buffer, factor)), [a], lambda _: _scale_rule(factor))
    x, y = a, b
    return _apply(
        _binary("mul", x, y),
        [x, y],
        lambda _: _mul_rule(
            x.shape, y.shape, Saved(x) if y.requires_grad else None, Saved(y) if x.requires_grad else None
        ),
    )


def _quotient_rule(number: float, shape: Shape) -> Rule:
    return lambda g, out, needed, retain: [unbroadcast(div(g, number), shape)]


def _div_rule(shape_a: Shape, shape_b: Shape, b: Saved, result: Ref | None) -> Rule:
    def rule(g: Tensor, out: Meta, needed: Sequence[bool], retain: bool) -> list[Tensor | Rows | None]:
        first = unbroadcast(div(g, b.get()), shape_a) if needed[0] else None
        second = None
        if needed[1]:
            assert result is not None
            second = neg(unbroadcast(div(mul(g, _restore(result, out)), b.get()), shape_b))
        return [first, second]

    return rule


def div(a: Tensor | float, b: Tensor | float) -> Tensor:
    ref = _binary("div", a, b)
    if isinstance(b, Tensor):
        divisor = b
        return _apply(
            ref,
            [a, b],
            lambda out: _div_rule(
                _shape(a), divisor.shape, Saved(divisor), out.share() if divisor.requires_grad else None
            ),
        )
    number = float(b)
    return _apply(ref, [a], lambda _: _quotient_rule(number, _shape(a)))


# -- element-wise ------------------------------------------------------------------------------


def _unary(name: str, x: Tensor, make_rule: Callable[[Ref], Rule]) -> Tensor:
    return _apply(Ref(device.unary(name, x._ref.buffer)), [x], make_rule)


def neg(x: Tensor) -> Tensor:
    return _unary("neg", x, lambda _: lambda g, out, needed, retain: [neg(g)])


def _exp_rule(result: Ref) -> Rule:
    return lambda g, out, needed, retain: [mul(g, _restore(result, out))]


def exp(x: Tensor) -> Tensor:
    return _unary("exp", x, lambda out: _exp_rule(out.share()))


def _log_rule(x: Saved) -> Rule:
    return lambda g, out, needed, retain: [div(g, x.get())]


def log(x: Tensor) -> Tensor:
    return _unary("log", x, lambda _: _log_rule(Saved(x)))


def _sqrt_rule(result: Ref) -> Rule:
    def rule(g: Tensor, out: Meta, needed: Sequence[bool], retain: bool) -> list[Tensor | Rows | None]:
        root = _restore(result, out)
        return [div(g, add(root, root))]

    return rule


def sqrt(x: Tensor) -> Tensor:
    return _unary("sqrt", x, lambda out: _sqrt_rule(out.share()))


def _tanh_rule(result: Ref) -> Rule:
    def rule(g: Tensor, out: Meta, needed: Sequence[bool], retain: bool) -> list[Tensor | Rows | None]:
        y = _restore(result, out)
        return [mul(g, sub(1.0, mul(y, y)))]

    return rule


def tanh(x: Tensor) -> Tensor:
    return _unary("tanh", x, lambda out: _tanh_rule(out.share()))


def _relu_rule(result: Ref) -> Rule:
    def rule(g: Tensor, out: Meta, needed: Sequence[bool], retain: bool) -> list[Tensor | Rows | None]:
        # The mask is a constant: its derivative is zero everywhere.
        positive = device.unary("positive", result.buffer)
        return [mul(g, Tensor._wrap(Ref(positive), Meta(positive.shape)))]

    return rule


def relu(x: Tensor) -> Tensor:
    return _unary("relu", x, lambda out: _relu_rule(out.share()))


def _logsumexp_rule(x: Saved, result: Ref) -> Rule:
    def rule(g: Tensor, out: Meta, needed: Sequence[bool], retain: bool) -> list[Tensor | Rows | None]:
        return [mul(g, exp(sub(x.get(), _restore(result, out))))]

    return rule


def logsumexp(x: Tensor) -> Tensor:
    ref = Ref(device.logsumexp(x._ref.buffer))
    return _apply(ref, [x], lambda out: _logsumexp_rule(Saved(x), out.share()))


# -- matrices ----------------------------------------------------------------------------------


def _matmul_rule(a: Saved | None, b: Saved | None, ta: bool, tb: bool) -> Rule:
    def rule(g: Tensor, out: Meta, needed: Sequence[bool], retain: bool) -> list[Tensor | Rows | None]:
        first = second = None
        if needed[0] and b is not None:
            first = matmul(b.get(), g, tb, True) if ta else matmul(g, b.get(), False, not tb)
        if needed[1] and a is not None:
            second = matmul(g, a.get(), True, ta) if tb else matmul(a.get(), g, not ta, False)
        return [first, second]

    return rule


def matmul(a: Tensor, b: Tensor, transpose_a: bool = False, transpose_b: bool = False) -> Tensor:
    ta, tb = bool(transpose_a), bool(transpose_b)
    ref = Ref(device.matmul(a._ref.buffer, b._ref.buffer, ta, tb))
    return _apply(
        ref,
        [a, b],
        lambda _: _matmul_rule(
            Saved(a) if b.requires_grad else None, Saved(b) if a.requires_grad else None, ta, tb
        ),
    )


def transpose(x: Tensor) -> Tensor:
    ref = Ref(device.transpose(x._ref.buffer))
    return _apply(ref, [x], lambda _: lambda g, out, needed, retain: [transpose(g)])


# -- shapes ------------------------------------------------------------------------------------


def _reshape_rule(shape: Shape) -> Rule:
    return lambda g, out, needed, retain: [reshape(g, shape)]


def reshape(x: Tensor, shape: Sequence[int]) -> Tensor:
    source = x.shape
    ref = x._ref.view(tuple(operator.index(n) for n in shape))
    return _apply(ref, [x], lambda _: _reshape_rule(source))


def clone(x: Tensor) -> Tensor:
    return _apply(x._ref.share(), [x], lambda _: lambda g, out, needed, retain: [g])


def _axes(axis: int | Sequence[int] | None, ndim: int) -> set[int]:
    if axis is None:
        return set(range(ndim))
    chosen = axis if isinstance(axis, tuple | list) else [axis]
    axes = {range(ndim)[operator.index(a)] for a in chosen}
    if len(axes) != len(chosen):
        raise ValueError("an axis is given twice")
    return axes


def _reduce(x: Tensor, axis: int | Sequence[int] | None) -> tuple[set[int], Shape, device.Buffer]:
    """The summed axes, the shape with those kept as 1 and the sum in that shape."""
    axes = _axes(axis, len(x.shape))
    kept = tuple(1 if i in axes else n for i, n in enumerate(x.shape))
    return axes, kept, device.reduce_to(x._ref.buffer, kept)


def _drop_axes(buffer: device.Buffer, axes: set[int], keepdims: bool) -> Ref:
    if keepdims:
        return Ref(buffer)
    return Ref(device.view(buffer, tuple(n for i, n in enumerate(buffer.shape) if i not in axes)))


def _reduction_rule(source: Shape, kept: Shape, count: float) -> Rule:
    def rule(g: Tensor, out: Meta, needed: Sequence[bool], retain: bool) -> list[Tensor | Rows | None]:
        if count != 1:
            g = div(g, count)
        if g.shape != kept:
            g = reshape(g, kept)
        return [expand(g, source)]

    return rule


def total(x: Tensor, axis: int | Sequence[int] | None = None, keepdims: bool = False) -> Tensor:
    """``x.sum(axis, keepdims)``."""
    axes, kept, buffer = _reduce(x, axis)
    source = x.shape
    ref = _drop_axes(buffer, axes, keepdims)
    return _apply(ref, [x], lambda _: _reduction_rule(source, kept, 1))


def mean(x: Tensor, axis: int | Sequence[int] | None = None, keepdims: bool = False) -> Tensor:
    axes, kept, buffer = _reduce(x, axis)
    source = x.shape
    count = math.prod(source[i] for i in axes)
    device.binary("div", buffer, count, out=buffer)
    ref = _drop_axes(buffer, axes, keepdims)
    return _apply(ref, [x], lambda _: _reduction_rule(source, kept, count))


# -- rows --------------------------------------------------------------------------------------


def _rows_rule(rows: Sequence[int], block: Shape) -> Rule:
    return lambda g, out, needed, retain: [Rows(rows, g if g.shape == block else reshape(g, block))]


def _select(x: Tensor, rows: Sequence[int], shape: Shape) -> Tensor:
    buffer = device.take_rows(x._ref.buffer, rows)
    block = buffer.shape
    if shape != block:
        buffer = device.view(buffer, shape)
    return _apply(Ref(buffer), [x], lambda _: _rows_rule(rows, block))


def getitem(x: Tensor, index: Any) -> Tensor:
    if not x.shape:
        raise TypeError("a 0-d tensor cannot be indexed")
    length = x.shape[0]
    if isinstance(index, slice):
        if index.step is not None:
            raise ValueError("slices with a step are not supported")
        selected = range(length)[index]
        return _select(x, selected, (len(selected), *x.shape[1:]))
    return _select(x, [range(length)[operator.index(index)]], x.shape[1:])


def take(x: Tensor, rows: Sequence[int]) -> Tensor:
    if not x.shape:
        raise TypeError("a 0-d tensor has no rows")
    length = range(x.shape[0])
    chosen = [length[operator.index(row)] for row in rows]
    return _select(x, chosen, (len(chosen), *x.shape[1:]))


def scatter(block: Tensor, rows: Sequence[int], shape: Shape) -> Tensor:
    """Zeros of ``shape`` with ``block[i]`` added to row ``rows[i]``: the transpose of ``take``."""
    buffer = device.full(shape, 0.0)
    device.add_rows(buffer, rows, block._ref.buffer)
    return _apply(Ref(buffer), [block], lambda _: lambda g, out, needed, retain: [take(g, rows)])


def _concat_rule(lengths: Sequence[int]) -> Rule:
    def rule(g: Tensor, out: Meta, needed: Sequence[bool], retain: bool) -> list[Tensor | Rows | None]:
        parts: list[Tensor | Rows | None] = []
        start = 0
        for length, wanted in zip(lengths, needed, strict=True):
            parts.append(getitem(g, slice(start, start + length)) if wanted else None)
            start += length
        return parts

    return rule


def concat(tensors: Sequence[Tensor]) -> Tensor:
    """Join tensors along axis 0."""
    parts = list(tensors)
    if not parts:
        raise ValueError("concat needs at least one tensor")
    ref = Ref(device.concat([part._ref.buffer for part in parts]))
    return _apply(ref, parts, lambda _: _concat_rule([part.shape[0] for part in parts]))
