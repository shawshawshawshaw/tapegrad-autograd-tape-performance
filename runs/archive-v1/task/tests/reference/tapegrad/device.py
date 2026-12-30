"""The array device: the only module that touches numpy, and the meter that counts its work.

Every number of the framework lives in a :class:`Buffer`, and every calculation on one goes
through a function of this module. A buffer is opaque: its shape is public, its contents are
reached only through :func:`array`, :func:`tolist` and the kernels below. All arrays hold
64-bit floats; one number is one *cell*.

The meter counts

* ``work``: cells processed (see each kernel),
* ``allocated``: cells of new storage,
* ``live`` and ``peak``: cells of storage that exist now, and the maximum since ``reset``.

Storage is freed when the last buffer on it is garbage. ``view`` makes a second buffer on the
same storage. Kernels with ``out`` write into an existing buffer and allocate nothing.

This file is part of the measuring equipment and must not be changed.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

Shape = tuple[int, ...]


class BudgetError(RuntimeError):
    """The work limit set with :func:`budget` was exceeded."""


class Meter:
    """Counters of the device; see the module description."""

    def __init__(self) -> None:
        self.work = 0
        self.allocated = 0
        self.live = 0
        self.peak = 0
        self.limit: int | None = None

    def reset(self) -> None:
        """Start counting again; ``peak`` restarts at what is live now."""
        self.work = 0
        self.allocated = 0
        self.peak = self.live

    def add_work(self, cells: int) -> None:
        self.work += cells
        if self.limit is not None and self.work > self.limit:
            raise BudgetError(f"more than {self.limit} cells of work")


meter = Meter()


@contextlib.contextmanager
def budget(work: int) -> Iterator[Meter]:
    """Reset the meter and raise :class:`BudgetError` once ``work`` cells are exceeded."""
    previous = meter.limit
    meter.reset()
    meter.limit = work
    try:
        yield meter
    finally:
        meter.limit = previous


class _Storage:
    __slots__ = ("array", "cells")

    def __init__(self, array: Any) -> None:
        self.array = array
        self.cells = int(array.size)
        meter.allocated += self.cells
        meter.live += self.cells
        meter.peak = max(meter.peak, meter.live)

    def __del__(self) -> None:
        meter.live -= self.cells


class Buffer:
    """An opaque block of cells with a shape."""

    __slots__ = ("__weakref__", "_array", "_storage", "shape")

    def __init__(self, storage: _Storage, array: Any) -> None:
        self._storage = storage
        self._array = array
        self.shape: Shape = tuple(int(n) for n in array.shape)

    @property
    def size(self) -> int:
        return int(self._array.size)


def _new(array: Any) -> Buffer:
    owned = np.array(array, dtype=np.float64, copy=True, order="C")
    return Buffer(_Storage(owned), owned)


def _store(array: Any, out: Buffer | None) -> Buffer:
    if out is None:
        return _new(array)
    if out.shape != np.shape(array):
        raise ValueError(f"cannot store shape {np.shape(array)} in {out.shape}")
    out._array[...] = array
    return out


def array(values: Any) -> Buffer:
    """Copy (nested) Python numbers to the device. Work: the cells copied."""
    source = np.asarray(values, dtype=np.float64)
    meter.add_work(int(source.size))
    return _new(source)


def tolist(a: Buffer) -> Any:
    """Copy a buffer back to (nested) Python floats. Work: the cells copied."""
    meter.add_work(a.size)
    return a._array.tolist()


def full(shape: Shape, value: float) -> Buffer:
    """A new buffer with every cell set to ``value``. Work: its cells."""
    result = np.full(shape, value, dtype=np.float64)
    meter.add_work(int(result.size))
    return _new(result)


def copy(a: Buffer) -> Buffer:
    """A new buffer on new storage. Work: its cells."""
    meter.add_work(a.size)
    return _new(a._array)


def view(a: Buffer, shape: Shape) -> Buffer:
    """Another buffer on the *same* storage with a shape of as many cells. No work."""
    return Buffer(a._storage, a._array.reshape(shape))


def fill(a: Buffer, value: float) -> None:
    """Set every cell of ``a``. Work: its cells."""
    meter.add_work(a.size)
    a._array[...] = value


_UNARY: dict[str, Any] = {
    "copy": lambda x: x,
    "neg": np.negative,
    "exp": np.exp,
    "log": np.log,
    "sqrt": np.sqrt,
    "tanh": np.tanh,
    "relu": lambda x: np.where(x > 0.0, x, 0.0),
    "positive": lambda x: np.where(x > 0.0, 1.0, 0.0),
    "square": np.square,
}
_BINARY: dict[str, Any] = {
    "add": np.add,
    "sub": np.subtract,
    "mul": np.multiply,
    "div": np.divide,
}


def unary(name: str, a: Buffer, out: Buffer | None = None) -> Buffer:
    """copy, neg, exp, log, sqrt, tanh, relu, positive (1 where a > 0) or square. Work: cells of a."""
    meter.add_work(a.size)
    with np.errstate(all="ignore"):
        return _store(_UNARY[name](a._array), out)


def binary(name: str, a: Buffer | float, b: Buffer | float, out: Buffer | None = None) -> Buffer:
    """add, sub, mul or div with broadcasting; a side may be a plain number. Work: cells of the result."""
    left = a._array if isinstance(a, Buffer) else float(a)
    right = b._array if isinstance(b, Buffer) else float(b)
    shape_a = a.shape if isinstance(a, Buffer) else ()
    shape_b = b.shape if isinstance(b, Buffer) else ()
    with np.errstate(all="ignore"):
        shape = np.broadcast_shapes(shape_a, shape_b)
        meter.add_work(int(np.prod(shape, dtype=np.int64)))
        return _store(_BINARY[name](left, right), out)


def scale(a: Buffer, factor: float, out: Buffer | None = None) -> Buffer:
    """``a * factor``. Work: cells of a."""
    meter.add_work(a.size)
    with np.errstate(all="ignore"):
        return _store(a._array * float(factor), out)


def add_scaled(y: Buffer, x: Buffer, factor: float = 1.0) -> None:
    """``y += factor * x`` in place, for equal shapes. Work: cells of y."""
    if y.shape != x.shape:
        raise ValueError(f"add_scaled: shapes {y.shape} and {x.shape} differ")
    meter.add_work(y.size)
    with np.errstate(all="ignore"):
        y._array[...] += x._array if factor == 1.0 else float(factor) * x._array


def matmul(a: Buffer, b: Buffer, ta: bool = False, tb: bool = False) -> Buffer:
    """Product of two matrices, either one optionally transposed. Work: rows * inner * columns."""
    left = a._array.T if ta else a._array
    right = b._array.T if tb else b._array
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[0]:
        raise ValueError(f"matmul: shapes {left.shape} and {right.shape} do not fit")
    meter.add_work(int(left.shape[0] * left.shape[1] * right.shape[1]))
    return _new(np.einsum("ij,jk->ik", left, right))


def transpose(a: Buffer) -> Buffer:
    """A new buffer with the rows and columns of a matrix exchanged. Work: its cells."""
    if len(a.shape) != 2:
        raise ValueError(f"transpose: shape {a.shape} is not a matrix")
    meter.add_work(a.size)
    return _new(a._array.T)


def reduce_to(a: Buffer, shape: Shape) -> Buffer:
    """Sum ``a`` down to ``shape``, which must broadcast to ``a.shape``. Work: cells of a."""
    if np.broadcast_shapes(a.shape, shape) != a.shape:
        raise ValueError(f"reduce_to: {shape} does not broadcast to {a.shape}")
    meter.add_work(a.size)
    lead = len(a.shape) - len(shape)
    axes = [i for i in range(len(a.shape)) if i < lead or (shape[i - lead] == 1 != a.shape[i])]
    return _new(a._array.sum(axis=tuple(axes), keepdims=True).reshape(shape))


def expand(a: Buffer, shape: Shape) -> Buffer:
    """Broadcast ``a`` to ``shape`` on new storage. Work: cells of the result."""
    result = np.broadcast_to(a._array, shape)
    meter.add_work(int(result.size))
    return _new(result)


def logsumexp(a: Buffer) -> Buffer:
    """log(sum(exp(a))) over the last axis, which is kept with length 1. Work: cells of a."""
    meter.add_work(a.size)
    top = a._array.max(axis=-1, keepdims=True)
    return _new(top + np.log(np.exp(a._array - top).sum(axis=-1, keepdims=True)))


def take_rows(a: Buffer, rows: Sequence[int]) -> Buffer:
    """The given rows (entries along axis 0) in the given order. Work: cells of the result."""
    result = a._array[np.asarray(rows, dtype=np.int64)]
    meter.add_work(int(result.size))
    return _new(result)


def add_rows(y: Buffer, rows: Sequence[int], x: Buffer) -> None:
    """``y[rows[i]] += x[i]`` for every i, in place; rows may repeat. Work: cells of x."""
    if x.shape != (len(rows), *y.shape[1:]):
        raise ValueError(f"add_rows: shape {x.shape} does not fit {len(rows)} rows of {y.shape}")
    meter.add_work(x.size)
    np.add.at(y._array, np.asarray(rows, dtype=np.int64), x._array)


def concat(parts: Sequence[Buffer]) -> Buffer:
    """Join buffers along axis 0. Work: cells of the result."""
    result = np.concatenate([part._array for part in parts], axis=0)
    meter.add_work(int(result.size))
    return _new(result)


def dot(a: Buffer, b: Buffer) -> float:
    """Sum of the products of corresponding cells. Work: cells of a."""
    if a.shape != b.shape:
        raise ValueError(f"dot: shapes {a.shape} and {b.shape} differ")
    meter.add_work(a.size)
    return float((a._array * b._array).sum())
