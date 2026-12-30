"""Independent reference model of tapegrad, written from docs/CONTRACT.md only.

Plain Python on flat lists of floats. The module offers the public interface of the ``tapegrad``
package, so the same test code can drive the model and an implementation. Values are immutable
:class:`Arr` objects with an identity (``vid``); two holders *hold the same value* (7.1) exactly when
they carry the same ``vid``.

Besides behaviour (Part I) the module computes the limits of Part II:

* :func:`live_limit` -- the sum S of 7.5 (without the 64),
* ``last_call`` -- A and M of 9.2 and the live bounds of 9.3,
* :func:`sharing` -- whether an in-place change must / may allocate (7.2),
* ``Optimizer.last_step`` and ``last_clip`` -- the figures of section 10.

Readings chosen where the contract leaves room are marked with ``READING``.
"""

from __future__ import annotations

import contextlib
import itertools
import math
from collections.abc import Callable, Iterator, Sequence
from typing import Any

Shape = tuple[int, ...]


class GradError(RuntimeError):
    pass


# --------------------------------------------------------------------------------------------- values

_vids = itertools.count(1)
_serials = itertools.count(1)


class Arr:
    """An immutable value: shape, flat data and the identity used for sharing."""

    __slots__ = ("data", "shape", "vid")

    def __init__(self, shape: Shape, data: list[float], vid: int | None = None) -> None:
        self.shape = shape
        self.data = data
        self.vid = next(_vids) if vid is None else vid

    @property
    def size(self) -> int:
        return len(self.data)

    def reshaped(self, shape: Shape) -> Arr:
        if _cells(shape) != self.size:
            raise ValueError(f"cannot reshape {self.shape} to {shape}")
        return Arr(shape, self.data, self.vid)

    def fresh(self) -> Arr:
        return Arr(self.shape, list(self.data))


def _cells(shape: Sequence[int]) -> int:
    return math.prod(shape)


def _strides(shape: Shape) -> list[int]:
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return strides


def broadcast_shape(a: Shape, b: Shape) -> Shape:
    out = []
    for i in range(1, max(len(a), len(b)) + 1):
        m = a[-i] if i <= len(a) else 1
        n = b[-i] if i <= len(b) else 1
        if m != n and m != 1 and n != 1:
            raise ValueError(f"shapes {a} and {b} do not broadcast")
        out.append(n if m == 1 else m)
    return tuple(reversed(out))


def _positions(shape: Shape, out: Shape) -> list[int]:
    """For every cell of ``out``, the flat position in an array of ``shape`` that broadcasts to it."""
    lead = len(out) - len(shape)
    strides = _strides(shape)
    axes = []
    for i, n in enumerate(out):
        if i < lead or (shape[i - lead] == 1):
            axes.append([0] * n)
        else:
            axes.append([j * strides[i - lead] for j in range(n)])
    return [sum(parts) for parts in itertools.product(*axes)]


def _div(x: float, y: float) -> float:
    if y == 0.0:
        return math.nan if x == 0.0 else math.copysign(math.inf, x)
    return x / y


def _exp(x: float) -> float:
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


_BINARY: dict[str, Callable[[float, float], float]] = {
    "add": lambda x, y: x + y,
    "sub": lambda x, y: x - y,
    "mul": lambda x, y: x * y,
    "div": _div,
}
_UNARY: dict[str, Callable[[float], float]] = {
    "neg": lambda x: -x,
    "exp": _exp,
    "log": lambda x: math.log(x) if x > 0 else (-math.inf if x == 0 else math.nan),
    "sqrt": lambda x: math.sqrt(x) if x >= 0 else math.nan,
    "tanh": math.tanh,
    "relu": lambda x: x if x > 0.0 else 0.0,
    "positive": lambda x: 1.0 if x > 0.0 else 0.0,
}


def _binary(name: str, a: Arr, b: Arr) -> Arr:
    shape = broadcast_shape(a.shape, b.shape)
    f = _BINARY[name]
    if a.shape == b.shape:
        return Arr(shape, [f(x, y) for x, y in zip(a.data, b.data)])
    left = _positions(a.shape, shape)
    right = _positions(b.shape, shape)
    return Arr(shape, [f(a.data[i], b.data[j]) for i, j in zip(left, right)])


def _matrix(a: Arr, transposed: bool) -> list[list[float]]:
    rows, cols = a.shape
    matrix = [a.data[i * cols : (i + 1) * cols] for i in range(rows)]
    if transposed:
        return [[matrix[i][j] for i in range(rows)] for j in range(cols)]
    return matrix


def _matmul_shape(a: Shape, b: Shape, ta: bool, tb: bool) -> tuple[int, int, int]:
    if len(a) != 2 or len(b) != 2:
        raise ValueError("matmul needs two matrices")
    left = a[::-1] if ta else a
    right = b[::-1] if tb else b
    if left[1] != right[0]:
        raise ValueError(f"matmul: shapes {left} and {right} do not fit")
    return left[0], left[1], right[1]


def _matmul(a: Arr, b: Arr, ta: bool, tb: bool) -> Arr:
    rows, _, cols = _matmul_shape(a.shape, b.shape, ta, tb)
    left = _matrix(a, ta)
    right = _matrix(b, tb)
    columns = [[r[j] for r in right] for j in range(cols)]
    return Arr((rows, cols), [float(sum(x * y for x, y in zip(row, col))) for row in left for col in columns])


def _reduce_to(a: Arr, shape: Shape) -> Arr:
    data = [0.0] * _cells(shape)
    for x, i in zip(a.data, _positions(shape, a.shape)):
        data[i] += x
    return Arr(shape, data)


def _expand(a: Arr, shape: Shape) -> Arr:
    return Arr(shape, [a.data[i] for i in _positions(a.shape, shape)])


def _take(a: Arr, rows: Sequence[int]) -> Arr:
    width = _cells(a.shape[1:])
    data: list[float] = []
    for r in rows:
        data.extend(a.data[r * width : (r + 1) * width])
    return Arr((len(rows), *a.shape[1:]), data)


def _scatter(a: Arr, rows: Sequence[int], count: int) -> Arr:
    width = _cells(a.shape[1:])
    data = [0.0] * (count * width)
    for k, r in enumerate(rows):
        for j in range(width):
            data[r * width + j] += a.data[k * width + j]
    return Arr((count, *a.shape[1:]), data)


def _sum_shapes(shape: Shape, axis: int | None) -> tuple[Shape, Shape]:
    """The shape with and without the summed axes."""
    if axis is None:
        return (1,) * len(shape), ()
    if not -len(shape) <= axis < len(shape):
        raise ValueError(f"no axis {axis} in shape {shape}")
    k = axis % len(shape)
    return (*shape[:k], 1, *shape[k + 1 :]), (*shape[:k], *shape[k + 1 :])


def _logsumexp(a: Arr) -> Arr:
    if not a.shape:
        raise ValueError("logsumexp needs an axis")
    width = a.shape[-1]
    out = []
    for start in range(0, a.size, width):
        row = a.data[start : start + width]
        top = max(row)
        out.append(top + math.log(sum(math.exp(x - top) for x in row)))
    return Arr((*a.shape[:-1], 1), out)


def _forward(op: str, vals: list[Any], kw: dict[str, Any]) -> Arr:
    """The value of an op; ``vals`` holds Arr objects and plain numbers."""
    arrs = [v if isinstance(v, Arr) else Arr((), [float(v)]) for v in vals]
    a = arrs[0]
    if op in _BINARY:
        return _binary(op, a, arrs[1])
    if op in _UNARY:
        return Arr(a.shape, [_UNARY[op](x) for x in a.data])
    if op == "matmul":
        return _matmul(a, arrs[1], kw["ta"], kw["tb"])
    if op == "T":
        if len(a.shape) != 2:
            raise ValueError("T needs a matrix")
        flat = [x for row in _matrix(a, True) for x in row]
        return Arr((a.shape[1], a.shape[0]), flat)
    if op in ("reshape", "clone", "proxy"):
        return a.reshaped(kw["shape"]) if op == "reshape" else a.reshaped(a.shape)
    if op in ("sum", "mean"):
        keep, gone = _sum_shapes(a.shape, kw["axis"])
        total = _reduce_to(a, keep)
        if op == "mean":
            count = a.size // total.size
            total = Arr(keep, [x / count for x in total.data])
        return total.reshaped(keep if kw["keepdims"] else gone)
    if op == "logsumexp":
        return _logsumexp(a)
    if op in ("index", "slice", "take"):
        result = _take(a, kw["rows"])
        return result.reshaped(a.shape[1:]) if op == "index" else result
    if op == "concat":
        tails = {x.shape[1:] for x in arrs}
        if len(tails) != 1 or any(not x.shape for x in arrs):
            raise ValueError("concat: shapes do not fit")
        data = [x for part in arrs for x in part.data]
        return Arr((sum(x.shape[0] for x in arrs), *a.shape[1:]), data)
    if op == "reduce_to":
        return _reduce_to(a, kw["shape"])
    if op == "expand":
        return _expand(a, kw["shape"])
    if op == "scatter":
        return _scatter(a, kw["rows"], kw["count"])
    raise AssertionError(op)


# --------------------------------------------------------------------------------------------- state

_recording = True
_frames: list[_Frame] = []
_may_share: set[int] = set()  # vids that an implementation may, but need not, hold in shared storage
_in_call = 0
_in_create_graph = 0


def is_recording() -> bool:
    return _recording


@contextlib.contextmanager
def _record(on: bool) -> Iterator[None]:
    global _recording
    before = _recording
    _recording = on
    try:
        yield
    finally:
        _recording = before


def no_grad() -> contextlib.AbstractContextManager[None]:
    return _record(False)


def enable_grad() -> contextlib.AbstractContextManager[None]:
    return _record(True)


class Tracker:
    """Tells the model what the program holds: needed for the limits of Part II."""

    def __init__(self, roots: Callable[[], list[Any]], optimizers: Callable[[], list[Any]]) -> None:
        self.roots = roots
        self.optimizers = optimizers


tracker: Tracker | None = None


class CallStats:
    def __init__(self) -> None:
        self.A = 0
        self.M = 0
        self.peak = 0  # bound of 9.3 on live, meaningful without create_graph and retain_graph
        self.hook_bounds: list[int] = []  # the same bound at each hook invocation
        self.measurable = True
        self.started = False  # False if the call raised before doing anything
        self.used = 0


last_call: CallStats | None = None
last_clip: dict[str, int] = {}
last_checkpoint_alloc = 0  # what section 8 lets the last checkpoint() allocate


class _Frame:
    """What one run of a checkpoint function did."""

    def __init__(self) -> None:
        self.created: set[Tensor] = set()
        self.used: dict[Tensor, None] = {}  # ordered set of tensors used by ops
        self.sizes = [0, 0, 0]  # size without create_graph, size with it, product
        self.again = 0  # cells of the ops when they are computed again: results and all inputs
        self.alloc = 0  # section 8: the result of each op and 8 cells more


class _Node:
    __slots__ = (
        "captured",
        "consumed",
        "fn",
        "inputs",
        "internal",
        "kw",
        "op",
        "result",
        "result_val",
        "saved",
        "sizes",
        "vals",
    )

    def __init__(self, op: str, inputs: list[Any], vals: list[Any], kw: dict[str, Any]) -> None:
        self.op = op
        self.inputs = inputs
        self.vals = vals
        self.kw = kw
        self.consumed = False
        self.saved: list[Arr] = []
        self.sizes = (0, 0, 0)
        self.fn: Callable[..., Any] | None = None
        self.captured: list[Tensor] = []  # outer tensors the checkpoint function refers to
        self.internal = _in_create_graph > 0
        self.result: Tensor | None = None
        self.result_val: Arr | None = None

    def tensor_inputs(self) -> list[Tensor]:
        return [t for t in self.inputs if isinstance(t, Tensor)]


class _Grad:
    __slots__ = ("arr", "by_call", "history")

    def __init__(self, arr: Arr, by_call: bool, history: Tensor | None = None) -> None:
        self.arr = arr
        self.by_call = by_call
        self.history = history


# --------------------------------------------------------------------------------------------- tensor


def _flatten(data: Any) -> tuple[Shape, list[float]]:
    if isinstance(data, (int, float)):
        return (), [float(data)]
    parts = [_flatten(x) for x in data]
    shapes = {s for s, _ in parts}
    if len(shapes) > 1:
        raise ValueError("ragged data")
    inner = shapes.pop() if shapes else ()
    return (len(parts), *inner), [x for _, d in parts for x in d]


def _nest(shape: Shape, data: list[float]) -> Any:
    if not shape:
        return data[0]
    width = _cells(shape[1:])
    return [_nest(shape[1:], data[i * width : (i + 1) * width]) for i in range(shape[0])]


class HookHandle:
    def __init__(self, tensor: Tensor, key: int) -> None:
        self._tensor = tensor
        self._key = key

    def remove(self) -> None:
        self._tensor._hooks.pop(self._key, None)


class Tensor:
    def __init__(self, data: Any, requires_grad: bool = False) -> None:
        shape, flat = _flatten(data)
        self._init(Arr(shape, flat), bool(requires_grad), None)

    def _init(self, val: Arr, requires_grad: bool, node: _Node | None) -> None:
        self._val = val
        self._requires_grad = requires_grad
        self._node = node
        self._grad: _Grad | None = None
        self._retain = False
        self._hooks: dict[int, Callable[[Tensor], Any]] = {}
        self._hook_keys = 0
        self._serial = next(_serials)

    # --- reading

    shape = property(lambda self: self._val.shape)
    requires_grad = property(lambda self: self._requires_grad)
    is_leaf = property(lambda self: self._node is None)
    size = property(lambda self: self._val.size)

    def tolist(self) -> Any:
        return _nest(self._val.shape, self._val.data)

    def item(self) -> float:
        if self.size != 1:
            raise ValueError("item() needs one cell")
        return self._val.data[0]

    def __len__(self) -> int:
        if not self.shape:
            raise TypeError("a scalar has no length")
        return self.shape[0]

    def __repr__(self) -> str:
        return f"Tensor({self.tolist()})"

    # --- grad

    @property
    def grad(self) -> Tensor | None:
        if self._grad is None:
            return None
        if self._grad.history is not None:
            return self._grad.history
        return _constant(self._grad.arr)

    @grad.setter
    def grad(self, value: Tensor | None) -> None:
        if value is None:
            self._grad = None
            return
        if not self._requires_grad:
            raise GradError("tensor does not require a gradient")
        if value.shape != self.shape:
            raise ValueError("wrong shape for grad")
        old = self._grad
        # x.grad = x.grad is still the grad a call wrote, and goes on counting on its own (7.5)
        kept = old is not None and old.by_call and old.arr.vid == value._val.vid
        self._grad = _Grad(value._val, kept)

    def retain_grad(self) -> None:
        self._retain = True

    def register_hook(self, fn: Callable[[Tensor], Any]) -> HookHandle:
        if not self._requires_grad:
            raise GradError("tensor does not require a gradient")
        self._hook_keys += 1
        self._hooks[self._hook_keys] = fn
        return HookHandle(self, self._hook_keys)

    def backward(
        self, gradient: Tensor | None = None, retain_graph: bool | None = None, create_graph: bool = False
    ) -> None:
        seeds = None if gradient is None else [gradient]
        _differentiate([self], None, seeds, retain_graph, create_graph, False)

    # --- ops

    def __add__(self, other: Any) -> Tensor:
        return _apply("add", [self, other])

    def __radd__(self, other: Any) -> Tensor:
        return _apply("add", [other, self])

    def __sub__(self, other: Any) -> Tensor:
        return _apply("sub", [self, other])

    def __rsub__(self, other: Any) -> Tensor:
        return _apply("sub", [other, self])

    def __mul__(self, other: Any) -> Tensor:
        return _apply("mul", [self, other])

    def __rmul__(self, other: Any) -> Tensor:
        return _apply("mul", [other, self])

    def __truediv__(self, other: Any) -> Tensor:
        return _apply("div", [self, other])

    def __rtruediv__(self, other: Any) -> Tensor:
        return _apply("div", [other, self])

    def __neg__(self) -> Tensor:
        return _apply("neg", [self])

    def exp(self) -> Tensor:
        return _apply("exp", [self])

    def log(self) -> Tensor:
        return _apply("log", [self])

    def sqrt(self) -> Tensor:
        return _apply("sqrt", [self])

    def tanh(self) -> Tensor:
        return _apply("tanh", [self])

    def relu(self) -> Tensor:
        return _apply("relu", [self])

    def matmul(self, other: Tensor, transpose_a: bool = False, transpose_b: bool = False) -> Tensor:
        return _apply("matmul", [self, other], ta=bool(transpose_a), tb=bool(transpose_b))

    def __matmul__(self, other: Tensor) -> Tensor:
        return self.matmul(other)

    @property
    def T(self) -> Tensor:
        return _apply("T", [self])

    def reshape(self, *shape: Any) -> Tensor:
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        want = list(shape)
        if -1 in want:
            rest = _cells([n for n in want if n != -1])
            want[want.index(-1)] = self.size // rest
        return _apply("reshape", [self], shape=tuple(want))

    def clone(self) -> Tensor:
        return _apply("clone", [self])

    def detach(self) -> Tensor:
        return _constant(self._val)

    def sum(self, axis: int | None = None, keepdims: bool = False) -> Tensor:
        return _apply("sum", [self], axis=axis, keepdims=keepdims)

    def mean(self, axis: int | None = None, keepdims: bool = False) -> Tensor:
        return _apply("mean", [self], axis=axis, keepdims=keepdims)

    def logsumexp(self) -> Tensor:
        return _apply("logsumexp", [self])

    def __getitem__(self, key: int | slice) -> Tensor:
        if not self.shape:
            raise IndexError("a scalar has no rows")
        rows = range(self.shape[0])
        if isinstance(key, slice):
            return _apply("slice", [self], rows=list(rows[key]))
        return _apply("index", [self], rows=[rows[key]])

    def take(self, rows: Sequence[int]) -> Tensor:
        if not self.shape:
            raise IndexError("a scalar has no rows")
        known = range(self.shape[0])
        return _apply("take", [self], rows=[known[r] for r in rows])

    # --- in place (1.2): not recorded, only the value changes

    def _writable(self) -> None:
        if self._node is not None:
            raise GradError("in-place change of a tensor that is not a leaf")

    def _other(self, other: Tensor) -> Arr:
        if other.shape != self.shape:
            raise ValueError("in-place: wrong shape")
        return other._val

    def assign_(self, other: Tensor) -> Tensor:
        self._writable()
        self._val = self._other(other)
        return self

    def add_(self, other: Tensor, alpha: float = 1.0) -> Tensor:
        self._writable()
        value = self._other(other)
        self._val = Arr(self.shape, [x + alpha * y for x, y in zip(self._val.data, value.data)])
        return self

    def mul_(self, other: Any) -> Tensor:
        self._writable()
        if isinstance(other, (int, float)):
            self._val = Arr(self.shape, [x * other for x in self._val.data])
        else:
            value = self._other(other)
            self._val = Arr(self.shape, [x * y for x, y in zip(self._val.data, value.data)])
        return self

    def fill_(self, number: float) -> Tensor:
        self._writable()
        self._val = Arr(self.shape, [float(number)] * self.size)
        return self

    def zero_(self) -> Tensor:
        return self.fill_(0.0)


def _make(val: Arr, requires_grad: bool, node: _Node | None) -> Tensor:
    tensor = Tensor.__new__(Tensor)
    tensor._init(val, requires_grad, node)
    return tensor


def _constant(val: Arr) -> Tensor:
    return _make(val, False, None)


def concat(tensors: Sequence[Tensor]) -> Tensor:
    return _apply("concat", list(tensors))


# --------------------------------------------------------------------------------------------- recording

_SAVES_RESULT = ("exp", "sqrt", "tanh", "relu")
_ROW_OPS = ("index", "slice", "take")


def _saved(op: str, needs: list[bool], inputs: list[Any], vals: list[Any], result: Arr) -> list[Arr]:
    """The table of 7.3. Numbers, shapes and row lists are not cells."""
    saved: list[Any] = []
    if op in ("mul", "matmul"):
        saved += [vals[1]] if needs[0] else []
        saved += [vals[0]] if needs[1] else []
    elif op == "div":
        saved += [vals[1]] if needs[0] else []
        saved += [vals[1], result] if needs[1] else []
    elif op in _SAVES_RESULT and needs[0]:
        saved = [result]
    elif op == "log" and needs[0]:
        saved = [vals[0]]
    elif op == "logsumexp" and needs[0]:
        saved = [vals[0], result]
    return [a for a in saved if isinstance(a, Arr)]


def _product(op: str, vals: list[Any], kw: dict[str, Any]) -> int:
    if op != "matmul":
        return 0
    return _cells(_matmul_shape(vals[0].shape, vals[1].shape, kw["ta"], kw["tb"]))


def _sizes(node: _Node) -> tuple[int, int, int]:
    """Size of a used op (section 9) without and with create_graph, and its product."""
    reached = sum(t.size for t in node.tensor_inputs() if t.requires_grad)
    result = node.result_val.size  # type: ignore[union-attr]
    full = result + reached
    plain = result if node.op in _ROW_OPS else full
    return plain, full, _product(node.op, node.vals, node.kw)


def _apply(op: str, inputs: list[Any], **kw: Any) -> Tensor:
    vals = [t._val if isinstance(t, Tensor) else float(t) for t in inputs]
    value = _forward(op, vals, kw)
    if op not in ("reshape", "clone", "proxy"):
        # A result that happens to equal an input may or may not be a view of it.
        for v in vals:
            if isinstance(v, Arr) and v.data == value.data:
                _may_share.update((v.vid, value.vid))
    if _in_call:
        _may_share.add(value.vid)
    needs = [isinstance(t, Tensor) and t.requires_grad for t in inputs]
    record = _recording and any(needs)
    node = None
    if record:
        node = _Node(op, list(inputs), vals, kw)
        node.result_val = value
        node.saved = _saved(op, needs, inputs, vals, value)
        node.sizes = _sizes(node)
    result = _make(value, record, node)
    if node is not None:
        node.result = result
    if _frames:
        frame = _frames[-1]
        for t in inputs:
            if isinstance(t, Tensor):
                frame.used[t] = None
        frame.created.add(result)
        frame.alloc += 8 + (0 if op in ("reshape", "clone") else value.size)
        # "the totals for all ops in fn": also those that are not recorded run again with fn
        if node is not None:
            sizes = node.sizes
        else:
            sizes = (value.size, value.size, _product(op, vals, kw))
        for k in range(3):
            frame.sizes[k] += sizes[k]
        inputs_too = 0 if op in _ROW_OPS else sum(v.size for v in vals if isinstance(v, Arr))
        frame.again += value.size + inputs_too
    return result


def checkpoint(fn: Callable[..., Tensor], *args: Tensor) -> Tensor:
    frame = _Frame()
    placeholders = [_make(a._val, a.requires_grad and _recording, None) for a in args]
    frame.created.update(placeholders)
    _frames.append(frame)
    try:
        out = fn(*placeholders)
    finally:
        _frames.pop()
    outer = [t for t in frame.used if t not in frame.created]
    captured = [t for t in outer if t.requires_grad and t not in args]
    record = _recording and (any(a.requires_grad for a in args) or bool(captured))
    node = None
    if record:
        inputs = [*args, *captured]
        node = _Node("checkpoint", inputs, [t._val for t in inputs], {"nargs": len(args)})
        node.fn = fn
        node.captured = outer
        node.saved = [a._val for a in args]
        # "the totals for all ops in fn, and the ops in fn count once more", then with all their inputs
        node.sizes = (frame.sizes[0] + frame.again, frame.sizes[1] + frame.again, 2 * frame.sizes[2])
        node.result_val = out._val
    result = _make(out._val, record, node)
    if node is not None:
        node.result = result
    global last_checkpoint_alloc
    last_checkpoint_alloc = frame.alloc + 8
    if _frames:
        parent = _frames[-1]
        for t in [*args, *outer]:
            parent.used[t] = None
        parent.created.add(result)
        parent.alloc += frame.alloc + 8
        parent.again += frame.again if node is None else node.sizes[1]
        if node is not None:
            for k in range(3):
                parent.sizes[k] += node.sizes[k]
    return result


# --------------------------------------------------------------------------------------------- backward rules


def _contributions(node: _Node, g: Tensor, wanted: list[bool], create_graph: bool) -> list[Tensor | None]:
    """The usual derivative of one op, for the inputs that are wanted (9.1)."""

    def operand(i: int) -> Any:
        """Input i with the value it had at recording (1.3), connected to it if differentiable."""
        source = node.inputs[i]
        value = node.vals[i]
        if not isinstance(source, Tensor):
            return value
        if create_graph and source.requires_grad:
            with _record(True):
                proxy = _apply("proxy", [source])
            proxy._val = value
            proxy._node.vals = [value]  # type: ignore[union-attr]
            proxy._node.result_val = value  # type: ignore[union-attr]
            return proxy
        return _constant(value)

    def result() -> Tensor:
        return node.result if create_graph else _constant(node.result_val)  # type: ignore[return-value,arg-type]

    def reduced(value: Tensor, i: int) -> Tensor:
        shape = node.vals[i].shape
        return value if value.shape == shape else _apply("reduce_to", [value], shape=shape)

    op = node.op
    kw = node.kw
    if op == "checkpoint":
        return _checkpoint_contributions(node, g, wanted, create_graph)
    out: list[Tensor | None] = [None] * len(node.inputs)
    for i in [i for i, w in enumerate(wanted) if w]:
        if op == "add":
            c = reduced(g, i)
        elif op == "sub":
            c = reduced(g if i == 0 else -g, i)
        elif op == "mul":
            c = reduced(g * operand(1 - i), i)
        elif op == "div":
            c = reduced(g / operand(1) if i == 0 else -(g * result() / operand(1)), i)
        elif op == "neg":
            c = -g
        elif op == "exp":
            c = g * result()
        elif op == "log":
            c = g / operand(0)
        elif op == "sqrt":
            c = g / (result() * 2.0)
        elif op == "tanh":
            r = result()
            c = g * (1.0 - r * r)
        elif op == "relu":
            c = g * _constant(_forward("positive", [node.result_val], {}))
        elif op == "matmul":
            ta, tb = kw["ta"], kw["tb"]
            if i == 0:
                # d(op(A)) = G op(B)^T
                c = operand(1).matmul(g, tb, True) if ta else g.matmul(operand(1), False, not tb)
            else:
                # d(op(B)) = op(A)^T G
                c = g.matmul(operand(0), True, ta) if tb else operand(0).matmul(g, not ta, False)
        elif op == "T":
            c = g.T
        elif op == "reshape":
            c = g.reshape(node.vals[0].shape)
        elif op in ("clone", "proxy"):
            c = g
        elif op in ("sum", "mean"):
            shape = node.vals[0].shape
            keep, _ = _sum_shapes(shape, kw["axis"])
            c = _apply("expand", [g.reshape(keep)], shape=shape)
            if op == "mean":
                c = c / float(_cells(shape) // _cells(keep))
        elif op == "logsumexp":
            c = g * (operand(0) - result()).exp()
        elif op in _ROW_OPS:
            shape = node.vals[0].shape
            part = g.reshape((1, *shape[1:])) if op == "index" else g
            c = _apply("scatter", [part], rows=kw["rows"], count=shape[0])
        elif op == "concat":
            start = sum(v.shape[0] for v in node.vals[:i])
            c = _apply("take", [g], rows=list(range(start, start + node.vals[i].shape[0])))
        elif op == "reduce_to":
            c = _apply("expand", [g], shape=node.vals[0].shape)
        elif op == "expand":
            c = reduced(g, 0)
        elif op == "scatter":
            c = _apply("take", [g], rows=kw["rows"])
        else:
            raise AssertionError(op)
        out[i] = c
    return out


def _checkpoint_contributions(
    node: _Node, g: Tensor, wanted: list[bool], create_graph: bool
) -> list[Tensor | None]:
    """Call ``fn`` again (6.1), differentiate inside, stop at the inputs of the checkpoint."""
    global _in_call
    nargs = node.kw["nargs"]
    before = _in_call
    _in_call = 0
    try:
        with _record(True):
            placeholders = []
            for source, value in zip(node.inputs[:nargs], node.vals[:nargs]):
                if source.requires_grad:
                    proxy = _apply("proxy", [source])
                    proxy._val = value
                    proxy._node.vals = [value]  # type: ignore[union-attr]
                    proxy._node.result_val = value  # type: ignore[union-attr]
                else:
                    proxy = _constant(value)
                placeholders.append(proxy)
            out = node.fn(*placeholders)  # type: ignore[misc]
    finally:
        _in_call = before
    boundary = set(placeholders) | set(node.inputs)
    local = _collect([out], boundary)
    # as in 3.2: only the inner ops that lead to a wanted input are used
    leads = {t for i, w in enumerate(wanted) if w for t in (node.inputs[i], *placeholders[i : i + 1])}
    for t in sorted(local, key=lambda t: t._serial):
        if t not in boundary and t._node is not None:
            if any(x in leads for x in t._node.tensor_inputs()):
                leads.add(t)
    pending: dict[Tensor, Tensor] = {out: g}
    for t in sorted(local & leads, key=lambda t: t._serial, reverse=True):
        if t in boundary or t._node is None:
            continue
        inner = t._node
        need = [isinstance(x, Tensor) and x in leads for x in inner.inputs]
        for x, c in zip(inner.inputs, _contributions(inner, pending[t], need, create_graph)):
            if c is not None:
                pending[x] = pending[x] + c if x in pending else c
    result: list[Tensor | None] = [None] * len(node.inputs)
    for i, source in enumerate(node.inputs):
        if not wanted[i]:
            continue
        parts = []
        if i < nargs:
            if placeholders[i] in pending:
                parts.append(pending[placeholders[i]])
            # An argument that fn also reaches through its closure; counted for its first position.
            if source in pending and source not in node.inputs[:i]:
                parts.append(pending[source])
        elif source in pending:
            parts.append(pending[source])
        if not parts:
            # READING: an argument that fn does not use gets a zero contribution.
            parts.append(_constant(Arr(source.shape, [0.0] * source.size)))
        result[i] = parts[0] if len(parts) == 1 else parts[0] + parts[1]
    return result


# --------------------------------------------------------------------------------------------- engine


def _collect(outputs: list[Tensor], stop: set[Tensor]) -> set[Tensor]:
    """The tensors requiring a gradient that are found from ``outputs`` going from results to inputs."""
    seen: set[Tensor] = set()
    stack = [t for t in outputs if t.requires_grad]
    while stack:
        t = stack.pop()
        if t in seen:
            continue
        seen.add(t)
        if t._node is not None and t not in stop:
            stack.extend(x for x in t._node.tensor_inputs() if x.requires_grad)
    return seen


def grad(
    outputs: Any,
    inputs: Any,
    grad_outputs: Any = None,
    retain_graph: bool | None = None,
    create_graph: bool = False,
    allow_unused: bool = False,
) -> tuple[Tensor | None, ...]:
    outs = [outputs] if isinstance(outputs, Tensor) else list(outputs)
    ins = [inputs] if isinstance(inputs, Tensor) else list(inputs)
    if isinstance(grad_outputs, Tensor):
        grad_outputs = [grad_outputs]
    seeds = None if grad_outputs is None else list(grad_outputs)
    return _differentiate(outs, ins, seeds, retain_graph, create_graph, allow_unused)  # type: ignore[return-value]


def _differentiate(
    outputs: list[Tensor],
    inputs: list[Tensor] | None,
    seeds: list[Any] | None,
    retain_graph: bool | None,
    create_graph: bool,
    allow_unused: bool,
) -> tuple[Tensor | None, ...] | None:
    global last_call, _in_call, _in_create_graph
    stats = CallStats()
    last_call = stats
    retain = create_graph if retain_graph is None else retain_graph

    # everything that can be refused is refused before anything happens
    if any(not o.requires_grad for o in outputs):
        raise GradError("output does not require a gradient")
    if seeds is None:
        seeds = [None] * len(outputs)
    if len(seeds) != len(outputs):
        raise ValueError("one gradient per output")
    for o, s in zip(outputs, seeds):
        if s is None and o.size != 1:
            raise GradError("gradient required")
        if s is not None and s.shape != o.shape:
            raise ValueError("gradient has the wrong shape")
    found = _collect(outputs, set())
    if inputs is None:
        reached = found
    else:
        wanted = set(inputs)
        reached = set()
        for t in sorted(found, key=lambda t: t._serial):
            if t in wanted or (t._node is not None and any(x in reached for x in t._node.tensor_inputs())):
                reached.add(t)
        if not allow_unused and any(x not in reached for x in inputs):
            raise GradError("input is not reached")
    used: dict[Tensor, _Node] = {
        t: t._node
        for t in reached
        if t._node is not None and (inputs is None or any(x in reached for x in t._node.tensor_inputs()))
    }
    if any(node.consumed for node in used.values()):
        raise GradError("the graph has been used")

    order = sorted(reached, key=lambda t: t._serial, reverse=True)
    if inputs is None:
        destinations = {t for t in order if t._node is None or t._retain}
    else:
        listed = set(inputs)
        destinations = {t for t in order if t in listed}

    stats.started = True
    stats.used = len(used)
    stats.A = sum(t.size for t in reached)
    for node in used.values():
        stats.A += node.sizes[1 if create_graph else 0]
        stats.M += node.sizes[2]

    pending: dict[Tensor, Tensor] = {}
    alive: set[Tensor] = set()  # tensors whose gradient is pending in the sense of 9.3

    def bound(extra: int) -> int:
        if tracker is None:
            return 0
        held, measurable = live_limit([t for t, node in used.items() if not node.consumed])
        stats.measurable = stats.measurable and measurable
        return held + 64 + 64 + sum(t.size for t in alive) + extra

    before = _in_call
    _in_call += 1
    _in_create_graph += bool(create_graph)
    try:
        with _record(create_graph):
            for o, s in zip(outputs, seeds):
                if o not in reached:
                    continue
                if s is None:
                    seed = _constant(Arr(o.shape, [1.0]))
                elif create_graph and s.requires_grad:
                    seed = _apply("proxy", [s])
                else:
                    seed = _constant(s._val)
                _may_share.add(seed._val.vid)
                pending[o] = pending[o] + seed if o in pending else seed
                alive.add(o)
            stats.peak = bound(0)
            try:
                for t in order:
                    g = pending[t]
                    for hook in list(t._hooks.values()):
                        here = bound(0)
                        stats.hook_bounds.append(here)
                        stats.peak = max(stats.peak, here)
                        g = _run_hook(hook, g, create_graph)
                    pending[t] = g
                    node = used.get(t)
                    if node is not None:
                        need = [isinstance(x, Tensor) and x in reached for x in node.inputs]
                        for x, c in zip(node.inputs, _contributions(node, g, need, create_graph)):
                            if c is not None:
                                pending[x] = pending[x] + c if x in pending else c
                                alive.add(x)
                        stats.peak = max(stats.peak, bound(4 * node.sizes[1 if create_graph else 0]))
                        if not retain:
                            node.consumed = True
                    if t not in destinations:
                        alive.discard(t)
                    stats.peak = max(stats.peak, bound(0))
            except BaseException:
                if not retain:
                    for node in used.values():
                        node.consumed = True
                raise
            if inputs is None:
                for t in order:
                    if t in destinations:
                        _accumulate(t, pending[t], create_graph)
                        # the grad may be a new value (7.2) while the pending gradient still exists
                        stats.peak = max(stats.peak, bound(0))
                return None
            return tuple(_returned(pending[x], create_graph) if x in reached else None for x in inputs)
    finally:
        _in_call = before
        _in_create_graph -= bool(create_graph)
        last_call = stats


def _returned(g: Tensor, create_graph: bool) -> Tensor:
    if create_graph and g.requires_grad:
        return g
    value = g._val.fresh()  # READING: grads written by one call may, but need not, be separate storage
    _may_share.update((value.vid, g._val.vid))
    return _constant(value)


def _run_hook(hook: Callable[[Tensor], Any], g: Tensor, create_graph: bool) -> Tensor:
    global _in_call
    given = g if create_graph and g.requires_grad else _constant(g._val)
    before = _in_call
    _in_call = 0
    try:
        returned = hook(given)
    finally:
        _in_call = before
    if returned is None:
        return g
    if not isinstance(returned, Tensor):
        raise TypeError("a hook returns None or a tensor")
    if returned.shape != g.shape:
        raise ValueError("a hook returned another shape")
    _may_share.add(returned._val.vid)
    if create_graph and returned.requires_grad:
        return returned if returned is given else _apply("proxy", [returned])
    return _constant(returned._val)


def _accumulate(t: Tensor, g: Tensor, create_graph: bool) -> None:
    old = t._grad
    if create_graph:
        if old is None:
            total = g
        else:
            total = (_constant(old.arr) if old.history is None else old.history) + g
        value = total._val.fresh()
        history = total if total.requires_grad else None
    else:
        value = g._val.fresh() if old is None else _binary("add", old.arr, g._val)
        history = None
    _may_share.update((value.vid, g._val.vid))
    if history is not None:
        value = history._val
    t._grad = _Grad(value, True, history)


# --------------------------------------------------------------------------------------------- cost, Part II


def _walk(
    roots: list[Any], running: Sequence[Any] = ()
) -> tuple[list[tuple[tuple, Arr]], list[tuple[tuple, Arr]], bool]:
    """Everything that is held when the program holds ``roots``.

    ``running`` are tensors whose ops a running call has not released yet; their values are not held by
    that. Returns (holdings counted once per value, holdings counted separately, measurable).
    Each holding is (key, value).
    """
    once: list[tuple[tuple, Arr]] = []
    separate: list[tuple[tuple, Arr]] = []
    measurable = True
    seen: set[Tensor] = set()
    stack: list[Tensor] = []
    readable = set(roots)  # tensors whose grad the program can still read
    for t in roots:
        once.append((("tensor", t._serial), t._val))
        stack.append(t)
    stack.extend(running)
    # READING: 7.4 lets an op go only when no result computed from it can be reached. An op above a consumed
    # one may therefore still be there, or not: what it holds counts for the limit, but need not be held.
    above: list[Tensor] = []
    passed: set[Tensor] = set()
    hidden = ""
    while stack or above:
        if not stack:
            hidden = "hidden "
            t = above.pop()
            if t in seen or t in passed:
                continue
            passed.add(t)
            node = t._node
            if node is None:
                continue
            if node.consumed:
                above.extend(node.tensor_inputs())
                continue
            once.extend(((hidden + "saved", t._serial, k), a) for k, a in enumerate(node.saved))
            stack.extend(node.tensor_inputs())
            once.extend(((hidden + "tensor", c._serial), c._val) for c in node.captured)
            stack.extend(node.captured)
            measurable = measurable and not node.internal
            continue
        t = stack.pop()
        if t in seen:
            continue
        seen.add(t)
        if t._grad is not None:
            # READING: a grad written by a call always counts on its own (the lenient reading of 7.5).
            kind = "grad" if t in readable and not hidden else "hidden grad"
            (separate if t._grad.by_call else once).append(((kind, t._serial), t._grad.arr))
            if t._grad.history is not None:
                measurable = False  # what the ops that compute a gradient save is not specified
        node = t._node
        if node is None:
            continue
        if node.consumed:
            above.extend(node.tensor_inputs())
            continue
        if node.internal:
            measurable = False
        once.extend(((hidden + "saved", t._serial, k), a) for k, a in enumerate(node.saved))
        stack.extend(node.tensor_inputs())
        for c in node.captured:  # referred to by fn, hence alive as long as the op
            readable.add(c)
            once.append(((hidden + "tensor", c._serial), c._val))
            stack.append(c)
    return once, separate, measurable


def _state_holdings(optimizers: list[Any]) -> list[tuple[tuple, Arr]]:
    out = []
    for opt in optimizers:
        for i, state in enumerate(opt._state):
            for key, value in state.items():
                if isinstance(value, Arr):
                    out.append((("state", id(opt), i, key), value))
    return out


def live_limit(running: Sequence[Any] = ()) -> tuple[int, bool]:
    """S of 7.5 (without the 64) for what the tracker reports, and whether it is well defined."""
    assert tracker is not None
    once, separate, measurable = _walk(tracker.roots(), running)
    values = {a.vid: a.size for _, a in once}
    separate = separate + _state_holdings(tracker.optimizers())
    return sum(values.values()) + sum(a.size for _, a in separate), measurable


def sharing(value: Arr, own: tuple) -> tuple[bool, bool]:
    """(must allocate, may allocate) when the holder ``own`` changes ``value`` in place (7.2)."""
    assert tracker is not None
    once, separate, _ = _walk(tracker.roots())
    must = False
    may = False
    for key, a in [*once, *separate, *_state_holdings(tracker.optimizers())]:
        if key == own:
            continue
        if a.vid == value.vid and key[0].startswith("hidden "):
            may = True  # READING: what the program cannot reach any more need not be preserved
        elif a.vid == value.vid:
            must = may = True
        elif a.vid in _may_share and value.vid in _may_share:
            may = True
    return must, may


# --------------------------------------------------------------------------------------------- optimizers, 4


def _unique(params: Sequence[Tensor]) -> list[Tensor]:
    return list(dict.fromkeys(params))


class _Optimizer:
    def __init__(self, params: Sequence[Tensor], lr: float, weight_decay: float) -> None:
        self.params = _unique(params)
        self.lr = lr
        self.weight_decay = weight_decay
        self._state: list[dict[str, Any]] = [{} for _ in self.params]
        self.last_step: dict[str, int] = {}

    def zero_grad(self) -> None:
        for p in self.params:
            p._grad = None

    def state_dict(self) -> dict[str, Any]:
        state = [
            {k: _constant(v) if isinstance(v, Arr) else v for k, v in entry.items()} for entry in self._state
        ]
        return {"lr": self.lr, "state": state}

    def load_state_dict(self, loaded: dict[str, Any]) -> None:
        if len(loaded["state"]) != len(self.params):
            raise ValueError("state for another number of parameters")
        self.lr = loaded["lr"]
        self._state = [
            {k: v._val if isinstance(v, Tensor) else v for k, v in entry.items()} for entry in loaded["state"]
        ]

    def step(self) -> None:
        with_grad = [(i, p) for i, p in enumerate(self.params) if p._grad is not None]
        if tracker is not None:
            allow = 0
            for i, p in with_grad:
                if sharing(p._val, ("tensor", p._serial))[1]:
                    allow += p.size
                for key, value in self._state[i].items():
                    if isinstance(value, Arr) and sharing(value, ("state", id(self), i, key))[1]:
                        allow += value.size
                if not self._state[i]:
                    allow += p.size * self._new_states()
            self.last_step = {
                "P": sum(p.size for _, p in with_grad),
                "L": max((p.size for _, p in with_grad), default=0),
                "allow": allow,
            }
        for i, p in with_grad:
            d = [g + self.weight_decay * x for g, x in zip(p._grad.arr.data, p._val.data)]  # type: ignore[union-attr]
            self._update(i, p, d)

    def _new_states(self) -> int:
        raise NotImplementedError

    def _update(self, i: int, p: Tensor, d: list[float]) -> None:
        raise NotImplementedError


class SGD(_Optimizer):
    def __init__(
        self,
        params: Sequence[Tensor],
        lr: float,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        nesterov: bool = False,
    ) -> None:
        super().__init__(params, lr, weight_decay)
        self.momentum = momentum
        self.nesterov = nesterov

    def _new_states(self) -> int:
        return 1 if self.momentum else 0

    def _update(self, i: int, p: Tensor, d: list[float]) -> None:
        step = d
        if self.momentum:
            if "v" in self._state[i]:
                v = [self.momentum * v + x for v, x in zip(self._state[i]["v"].data, d)]
            else:
                v = d
            state = Arr(p.shape, list(v))
            if v is d and not self.weight_decay:
                # READING: v = d is the value of the grad, so a state may hold it together with the grad (7.2).
                _may_share.update((state.vid, p._grad.arr.vid))  # type: ignore[union-attr]
            self._state[i] = {"v": state}
            step = [x + self.momentum * y for x, y in zip(d, v)] if self.nesterov else v
        p._val = Arr(p.shape, [x - self.lr * s for x, s in zip(p._val.data, step)])


class Adam(_Optimizer):
    def __init__(
        self,
        params: Sequence[Tensor],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(params, lr, weight_decay)
        self.betas = betas
        self.eps = eps

    def _new_states(self) -> int:
        return 2

    def _update(self, i: int, p: Tensor, d: list[float]) -> None:
        b1, b2 = self.betas
        state = self._state[i]
        t = state.get("t", 0) + 1
        m0 = state["m"].data if state else [0.0] * p.size
        v0 = state["v"].data if state else [0.0] * p.size
        m = [b1 * a + (1 - b1) * x for a, x in zip(m0, d)]
        v = [b2 * a + (1 - b2) * x * x for a, x in zip(v0, d)]
        self._state[i] = {"t": t, "m": Arr(p.shape, m), "v": Arr(p.shape, v)}
        c1 = 1 - b1**t
        c2 = 1 - b2**t
        new = [x - self.lr * (a / c1) / (math.sqrt(b / c2) + self.eps) for x, a, b in zip(p._val.data, m, v)]
        p._val = Arr(p.shape, new)


def clip_grad_norm_(params: Sequence[Tensor], max_norm: float) -> float:
    global last_clip
    having = [p for p in _unique(params) if p._grad is not None]
    norm = math.sqrt(sum(x * x for p in having for x in p._grad.arr.data))  # type: ignore[union-attr]
    if tracker is not None:
        allow = 0
        if norm > max_norm:
            allow = sum(p.size for p in having if sharing(p._grad.arr, ("grad", p._serial))[1])  # type: ignore[union-attr]
        last_clip = {"P": sum(p.size for p in having), "allow": allow}
    if norm > max_norm:
        factor = max_norm / norm
        for p in having:
            old = p._grad
            value = Arr(p.shape, [x * factor for x in old.arr.data])  # type: ignore[union-attr]
            p._grad = _Grad(value, old.by_call)  # type: ignore[union-attr]
    return norm


# --------------------------------------------------------------------------------------------- device stub


class _FakeMeter:
    work = 0
    allocated = 0
    live = 0
    peak = 0

    def reset(self) -> None:
        pass


class _FakeDevice:
    """Lets test code that reads the meter run on the model; every cost is zero."""

    FAKE = True
    meter = _FakeMeter()

    @staticmethod
    @contextlib.contextmanager
    def budget(work: int) -> Iterator[_FakeMeter]:
        yield _FakeDevice.meter


device = _FakeDevice
