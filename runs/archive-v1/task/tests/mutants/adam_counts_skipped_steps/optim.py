"""Optimizers and gradient clipping. They work on values directly and record nothing."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

from tapegrad import device
from tapegrad.graph import Meta, Ref
from tapegrad.tensor import Tensor

_State = dict[str, Any]  # "t" is an int, "m" and "v" are value holders


class _Optimizer:
    _keys: tuple[str, ...] = ()

    def __init__(self, params: Iterable[Tensor], lr: float, weight_decay: float) -> None:
        self.params = list(dict.fromkeys(params))
        self.lr = lr
        self.weight_decay = weight_decay
        self._states: list[_State] = [{} for _ in self.params]

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    def step(self) -> None:
        for p, state in zip(self.params, self._states, strict=True):
            grad = p._meta.grad
            if grad is None and "t" in state:
                state["t"] += 1
            if grad is not None:
                self._update(p, self._direction(p, grad), state)

    def _direction(self, p: Tensor, grad: Tensor) -> device.Buffer:
        """``grad + weight_decay * p``; without decay, the buffer of ``grad`` itself (read only)."""
        if not self.weight_decay:
            return grad._ref.buffer
        direction = device.scale(p._ref.buffer, self.weight_decay)
        device.add_scaled(direction, grad._ref.buffer)
        return direction

    def _update(self, p: Tensor, d: device.Buffer, state: _State) -> None:
        raise NotImplementedError

    def state_dict(self) -> dict[str, Any]:
        entries = [
            {
                key: value if key == "t" else Tensor._wrap(value.share(), Meta(value.buffer.shape))
                for key, value in state.items()
            }
            for state in self._states
        ]
        return {"lr": self.lr, "state": entries}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        entries = state_dict["state"]
        if len(entries) != len(self.params):
            raise ValueError("the state has a different number of parameters")
        states: list[_State] = []
        for p, entry in zip(self.params, entries, strict=True):
            state: _State = {}
            if entry:
                if "t" in self._keys:
                    state["t"] = int(entry["t"])
                for key in self._keys:
                    if key == "t":
                        continue
                    if entry[key].shape != p.shape:
                        raise ValueError(f"state of shape {entry[key].shape} for shape {p.shape}")
                    state[key] = entry[key]._ref.share()
            states.append(state)
        self.lr = state_dict["lr"]
        self._states = states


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
        self._keys = ("v",) if momentum else ()

    def _update(self, p: Tensor, d: device.Buffer, state: _State) -> None:
        if not self.momentum:
            device.add_scaled(p._ref.writable(), d, -self.lr)
            return
        velocity: Ref | None = state.get("v")
        if velocity is None:
            velocity = state["v"] = Ref(d if self.weight_decay else device.copy(d))
        else:
            buffer = velocity.writable()
            device.scale(buffer, self.momentum, out=buffer)
            device.add_scaled(buffer, d)
        value = p._ref.writable()
        if self.nesterov:
            device.add_scaled(value, d, -self.lr)
            device.add_scaled(value, velocity.buffer, -self.lr * self.momentum)
        else:
            device.add_scaled(value, velocity.buffer, -self.lr)


class Adam(_Optimizer):
    _keys = ("t", "m", "v")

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

    def _update(self, p: Tensor, d: device.Buffer, state: _State) -> None:
        b1, b2 = self.betas
        t = state["t"] = state.get("t", 0) + 1
        if "m" not in state:
            state["m"] = Ref(device.scale(d, 1 - b1))
            square = device.unary("square", d)
            device.scale(square, 1 - b2, out=square)
            state["v"] = Ref(square)
            del square
        else:
            m = state["m"].writable()
            device.scale(m, b1, out=m)
            device.add_scaled(m, d, 1 - b1)
            v = state["v"].writable()
            device.scale(v, b2, out=v)
            square = device.unary("square", d)
            device.add_scaled(v, square, 1 - b2)
            del square
        # u = m / (sqrt(v / (1 - b2**t)) + eps), in one temporary
        u = device.scale(state["v"].buffer, 1 / (1 - b2**t))
        device.unary("sqrt", u, out=u)
        device.binary("add", u, device.full((), self.eps), out=u)
        device.binary("div", state["m"].buffer, u, out=u)
        device.add_scaled(p._ref.writable(), u, -self.lr / (1 - b1**t))


def clip_grad_norm_(params: Iterable[Tensor], max_norm: float) -> float:
    """Scale all grads so that their joint norm is at most ``max_norm``; returns the norm before."""
    metas = [m for m in dict.fromkeys(p._meta for p in params) if m.grad is not None]
    squares = 0.0
    for meta in metas:
        assert meta.grad is not None
        squares += device.dot(meta.grad._ref.buffer, meta.grad._ref.buffer)
    norm = math.sqrt(squares)
    if norm > max_norm and norm > 0:
        factor = max_norm / norm
        for meta in metas:
            assert meta.grad is not None
            ref = meta.grad._ref
            if ref.shared:
                ref.replace(device.scale(ref.buffer, factor))
            else:
                device.scale(ref.buffer, factor, out=ref.buffer)
            meta.grad = Tensor._wrap(ref, Meta(meta.shape))  # no history
    return norm
