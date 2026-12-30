"""Modules and losses, put together from the ops."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from typing import Any

from tapegrad.tensor import Tensor


class Module:
    """Base class: parameters are the leaf tensors requiring a gradient found in the attributes."""

    forward: Callable[..., Any]

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)

    def parameters(self) -> list[Tensor]:
        found: dict[Tensor, None] = {}
        seen: set[int] = set()
        stack: list[Any] = [self]
        while stack:
            item = stack.pop()
            if isinstance(item, Tensor):
                if item.requires_grad and item.is_leaf:
                    found[item] = None
                continue
            if id(item) in seen:
                continue
            seen.add(id(item))
            if isinstance(item, Module):
                stack.extend(reversed(list(vars(item).values())))
            elif isinstance(item, dict):
                stack.extend(reversed(list(item.values())))
            elif isinstance(item, list | tuple):
                stack.extend(reversed(item))
        return list(found)


def _uniform(rng: random.Random, shape: tuple[int, ...], bound: float) -> Tensor:
    def fill(dims: tuple[int, ...]) -> Any:
        if not dims:
            return rng.uniform(-bound, bound)
        return [fill(dims[1:]) for _ in range(dims[0])]

    return Tensor(fill(shape), requires_grad=True)


class Linear(Module):
    def __init__(self, inputs: int, outputs: int, bias: bool = True, seed: int = 0) -> None:
        rng = random.Random(seed)
        bound = 1 / math.sqrt(max(inputs, 1))
        self.weight = _uniform(rng, (inputs, outputs), bound)
        self.bias = _uniform(rng, (outputs,), bound) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        y = x @ self.weight
        return y if self.bias is None else y + self.bias


class Embedding(Module):
    def __init__(self, rows: int, width: int, seed: int = 0) -> None:
        rng = random.Random(seed)
        values = [[rng.gauss(0.0, 1.0) for _ in range(width)] for _ in range(rows)]
        self.weight = Tensor(values, requires_grad=True)

    def forward(self, rows: Sequence[int]) -> Tensor:
        return self.weight.take(rows)


class RNNCell(Module):
    def __init__(self, inputs: int, width: int, seed: int = 0) -> None:
        rng = random.Random(seed)
        self.wx = _uniform(rng, (inputs, width), 1 / math.sqrt(max(inputs, 1)))
        self.wh = _uniform(rng, (width, width), 1 / math.sqrt(max(width, 1)))
        self.b = _uniform(rng, (width,), 1 / math.sqrt(max(width, 1)))

    def forward(self, x: Tensor, h: Tensor) -> Tensor:
        return (x @ self.wx + h @ self.wh + self.b).tanh()


class Sequential(Module):
    def __init__(self, *layers: Callable[..., Any]) -> None:
        self.layers = layers

    def forward(self, x: Any) -> Any:
        for layer in self.layers:
            x = layer(x)
        return x


def mse_loss(prediction: Tensor, target: Tensor) -> Tensor:
    difference = prediction - target
    return (difference * difference).mean()


def cross_entropy(logits: Tensor, labels: Sequence[int]) -> Tensor:
    """The mean over the rows of ``logits`` of minus the log-probability of the row's label."""
    if len(logits.shape) != 2 or len(labels) != logits.shape[0]:
        raise ValueError("cross_entropy needs a matrix of logits and one label per row")
    rows, classes = logits.shape
    cells = [i * classes + range(classes)[label] for i, label in enumerate(labels)]
    chosen = logits.reshape(rows * classes).take(cells)
    return (logits.logsumexp().reshape(rows) - chosen).mean()
