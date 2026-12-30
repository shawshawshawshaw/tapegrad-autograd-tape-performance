"""The Tensor class: a value holder plus a graph identity."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from tapegrad import device
from tapegrad.graph import GradError, Hook, HookHandle, Meta, Ref, next_serial


class Tensor:
    """An array of 64-bit floats that can take part in automatic differentiation."""

    __slots__ = ("_meta", "_ref")

    # Makes numpy scalars leave ``scalar * tensor`` to the tensor instead of iterating over its rows.
    __array_ufunc__ = None

    _meta: Meta
    _ref: Ref

    def __init__(self, data: Any, requires_grad: bool = False) -> None:
        if isinstance(data, Tensor):
            raise TypeError("data must be a number or nested lists of numbers")
        buffer = device.array(data)
        self._attach(Ref(buffer), Meta(buffer.shape, bool(requires_grad)))

    @classmethod
    def _wrap(cls, ref: Ref, meta: Meta) -> Tensor:
        tensor = object.__new__(cls)
        tensor._attach(ref, meta)
        return tensor

    def _attach(self, ref: Ref, meta: Meta) -> None:
        self._ref = ref
        self._meta = meta
        meta.wrappers += 1

    def __del__(self) -> None:
        meta = getattr(self, "_meta", None)
        if meta is not None:
            meta.wrappers -= 1
            if not meta.wrappers:
                meta.grad = None

    def _view(self) -> Tensor:
        """The same tensor as a new object, so that in-place changes of one do not show in the other."""
        return Tensor._wrap(self._ref.share(), self._meta)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._ref.buffer.shape

    @property
    def size(self) -> int:
        return self._ref.buffer.size

    @property
    def requires_grad(self) -> bool:
        return self._meta.requires_grad

    @property
    def is_leaf(self) -> bool:
        return self._meta.node is None

    def tolist(self) -> Any:
        return device.tolist(self._ref.buffer)

    def item(self) -> float:
        if self.size != 1:
            raise ValueError(f"item: shape {self.shape} does not have exactly one cell")
        return float(device.tolist(device.view(self._ref.buffer, ())))

    def __len__(self) -> int:
        if not self.shape:
            raise TypeError("len() of a 0-d tensor")
        return self.shape[0]

    def __repr__(self) -> str:
        flag = ", requires_grad=True" if self.requires_grad else ""
        return f"Tensor({self.tolist()}{flag})"

    # -- differentiation -----------------------------------------------------------------------

    @property
    def grad(self) -> Tensor | None:
        grad = self._meta.grad
        return None if grad is None else grad._view()

    @grad.setter
    def grad(self, value: Tensor | None) -> None:
        if value is None:
            self._meta.grad = None
            return
        if not self.requires_grad:
            raise GradError("only a tensor that requires a gradient can have a grad")
        if not isinstance(value, Tensor):
            raise TypeError("grad must be a tensor or None")
        if value.shape != self.shape:
            raise ValueError(f"grad of shape {value.shape} for a tensor of shape {self.shape}")
        self._meta.grad = value.detach()

    def backward(
        self,
        gradient: Tensor | None = None,
        retain_graph: bool | None = None,
        create_graph: bool = False,
    ) -> None:
        engine.backward(self, gradient, retain_graph, create_graph)

    def register_hook(self, hook: Hook) -> HookHandle:
        if not self.requires_grad:
            raise GradError("cannot add a hook to a tensor that does not require a gradient")
        if self._meta.hooks is None:
            self._meta.hooks = {}
        key = next_serial()
        self._meta.hooks[key] = hook
        return HookHandle(self._meta.hooks, key)

    def retain_grad(self) -> None:
        if not self.requires_grad:
            raise GradError("cannot retain the grad of a tensor that does not require a gradient")
        self._meta.retain = True

    def detach(self) -> Tensor:
        return Tensor._wrap(self._ref.share(), Meta(self.shape))

    # -- ops -----------------------------------------------------------------------------------

    def clone(self) -> Tensor:
        return ops.clone(self)

    def reshape(self, *shape: Any) -> Tensor:
        if len(shape) == 1 and isinstance(shape[0], tuple | list):
            shape = tuple(shape[0])
        return ops.reshape(self, shape)

    @property
    def T(self) -> Tensor:
        return ops.transpose(self)

    def matmul(self, other: Tensor, transpose_a: bool = False, transpose_b: bool = False) -> Tensor:
        return ops.matmul(self, other, transpose_a, transpose_b)

    def __matmul__(self, other: Tensor) -> Tensor:
        if not isinstance(other, Tensor):
            return NotImplemented
        return ops.matmul(self, other)

    def __add__(self, other: Tensor | float) -> Tensor:
        return ops.add(self, other) if ops.is_operand(other) else NotImplemented

    def __radd__(self, other: float) -> Tensor:
        return ops.add(self, other) if ops.is_operand(other) else NotImplemented

    def __sub__(self, other: Tensor | float) -> Tensor:
        return ops.sub(self, other) if ops.is_operand(other) else NotImplemented

    def __rsub__(self, other: float) -> Tensor:
        return ops.sub(other, self) if ops.is_operand(other) else NotImplemented

    def __mul__(self, other: Tensor | float) -> Tensor:
        return ops.mul(self, other) if ops.is_operand(other) else NotImplemented

    def __rmul__(self, other: float) -> Tensor:
        return ops.mul(self, other) if ops.is_operand(other) else NotImplemented

    def __truediv__(self, other: Tensor | float) -> Tensor:
        return ops.div(self, other) if ops.is_operand(other) else NotImplemented

    def __rtruediv__(self, other: float) -> Tensor:
        return ops.div(other, self) if ops.is_operand(other) else NotImplemented

    def __neg__(self) -> Tensor:
        return ops.neg(self)

    def exp(self) -> Tensor:
        return ops.exp(self)

    def log(self) -> Tensor:
        return ops.log(self)

    def sqrt(self) -> Tensor:
        return ops.sqrt(self)

    def tanh(self) -> Tensor:
        return ops.tanh(self)

    def relu(self) -> Tensor:
        return ops.relu(self)

    def logsumexp(self) -> Tensor:
        return ops.logsumexp(self)

    def sum(self, axis: int | Sequence[int] | None = None, keepdims: bool = False) -> Tensor:
        return ops.total(self, axis, keepdims)

    def mean(self, axis: int | Sequence[int] | None = None, keepdims: bool = False) -> Tensor:
        return ops.mean(self, axis, keepdims)

    def __getitem__(self, index: int | slice) -> Tensor:
        return ops.getitem(self, index)

    def take(self, rows: Sequence[int]) -> Tensor:
        return ops.take(self, rows)

    # -- in place ------------------------------------------------------------------------------

    def _check_in_place(self, other: Tensor | None = None) -> None:
        if not self.is_leaf:
            raise GradError("in-place changes are only allowed on leaves")
        if other is not None:
            if not isinstance(other, Tensor):
                raise TypeError("expected a tensor")
            if other.shape != self.shape:
                raise ValueError(f"shape {other.shape} does not match {self.shape}")

    def assign_(self, other: Tensor) -> Tensor:
        self._check_in_place(other)
        self._ref = other._ref.share()
        return self

    def add_(self, other: Tensor, alpha: float = 1.0) -> Tensor:
        self._check_in_place(other)
        device.add_scaled(self._ref.writable(), other._ref.buffer, alpha)
        return self

    def mul_(self, other: Tensor | float) -> Tensor:
        if ops.is_number(other):
            self._check_in_place()
            buffer = self._ref.writable()
            device.scale(buffer, other, out=buffer)
        else:
            self._check_in_place(other)
            buffer = self._ref.writable()
            device.binary("mul", buffer, other._ref.buffer, out=buffer)
        return self

    def fill_(self, number: float) -> Tensor:
        self._check_in_place()
        if self._ref.shared:
            self._ref.replace(device.full(self.shape, number))
        else:
            device.fill(self._ref.buffer, number)
        return self

    def zero_(self) -> Tensor:
        return self.fill_(0.0)


# The ops and the engine build tensors, so they are imported after the class exists.
from tapegrad import engine, ops  # noqa: E402
