"""Optimizers and gradient clipping. They record nothing."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

from tapegrad import device, ops
from tapegrad.graph import no_grad
from tapegrad.tensor import Tensor

_State = dict[str, Any]  # "t" is an int, "m" and "v" are tensors


def _copied(state: _State) -> _State:
    return {key: value.detach() if isinstance(value, Tensor) else value for key, value in state.items()}


class _Optimizer:
    def __init__(self, params: Iterable[Tensor], lr: float, weight_decay: float) -> None:
        self.params = list(dict.fromkeys(params))
        self.lr = lr
        self.weight_decay = weight_decay
        self._states: list[_State] = [{} for _ in self.params]

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    def step(self) -> None:
        with no_grad():
            for p, state in zip(self.params, self._states, strict=True):
                if p.grad is not None:
                    p.assign_(p - self.lr * self._direction(p, p.grad + self.weight_decay * p, state))

    def _direction(self, p: Tensor, d: Tensor, state: _State) -> Tensor:
        """Update the state of ``p``; returns what is to be subtracted, before scaling with ``lr``."""
        raise NotImplementedError

    def state_dict(self) -> dict[str, Any]:
        return {"lr": self.lr, "state": [_copied(state) for state in self._states]}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        entries = state_dict["state"]
        if len(entries) != len(self.params):
            raise ValueError("the state has a different number of parameters")
        for p, entry in zip(self.params, entries, strict=True):
            for value in entry.values():
                if isinstance(value, Tensor) and value.shape != p.shape:
                    raise ValueError(f"state of shape {value.shape} for shape {p.shape}")
        self.lr = state_dict["lr"]
        self._states = [_copied(entry) for entry in entries]


class SGD(_Optimizer):
    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        nesterov: bool = False,
    ) -> None:
        super().__init__(params, lr, weight_decay)
        self.momentum = momentum
        self.nesterov = nesterov

    def _direction(self, p: Tensor, d: Tensor, state: _State) -> Tensor:
        if not self.momentum:
            return d
        v: Tensor = self.momentum * state["v"] + d if "v" in state else d.detach()
        state["v"] = v
        return d + self.momentum * v if self.nesterov else v


class Adam(_Optimizer):
    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(params, lr, weight_decay)
        self.betas = betas
        self.eps = eps

    def _direction(self, p: Tensor, d: Tensor, state: _State) -> Tensor:
        b1, b2 = self.betas
        if not state:
            state.update(t=0, m=ops.zeros(p.shape), v=ops.zeros(p.shape))
        state["t"] += 1
        state["m"] = b1 * state["m"] + (1 - b1) * d
        state["v"] = b2 * state["v"] + (1 - b2) * d * d
        m: Tensor = state["m"] / (1 - b1 ** state["t"])
        v: Tensor = state["v"] / (1 - b2 ** state["t"])
        return m / (v.sqrt() + self.eps)


def clip_grad_norm_(params: Iterable[Tensor], max_norm: float) -> float:
    """Scale all grads so that their joint norm is at most ``max_norm``; returns the norm before."""
    chosen = [p for p in dict.fromkeys(params) if p.grad is not None]
    squares = 0.0
    for p in chosen:
        assert p.grad is not None
        squares += device.dot(p.grad._buffer, p.grad._buffer)
    norm = math.sqrt(squares)
    if norm > max_norm:
        with no_grad():
            for p in chosen:
                assert p.grad is not None
                p.grad = p.grad * (max_norm / norm)
    return norm
