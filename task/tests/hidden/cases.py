"""Directed cases for tapegrad, written from docs/CONTRACT.md only.

Every ``case_xxx(tg)`` takes the package under test; its docstring starts with the clauses it rests on.
``GROUPS`` maps the fourteen group names to their cases. Cost assertions read ``tg.device.meter``;
on the model (``tg = model``) the meter is a stub and only the behaviour is checked.

    python cases.py --package PATH_WITH_TAPEGRAD [--group SUBSTRING]    (no --package: the model)
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import importlib
import math
import os
import sys
import time
import traceback
from collections.abc import Callable, Iterator
from typing import Any

import model
import programs

# -------------------------------------------------------------------------------------------- helpers


class Boom(Exception):
    pass


def real(tg: Any) -> bool:
    return not getattr(tg.device, "FAKE", False)


def live(tg: Any) -> int:
    return tg.device.meter.live


class Cost:
    work = 0
    alloc = 0
    peak = 0  # highest live during the block, above the live at its start
    live = 0  # change of live


@contextlib.contextmanager
def cost(tg: Any) -> Iterator[Cost]:
    meter = tg.device.meter
    meter.reset()
    start = meter.live
    out = Cost()
    yield out
    out.work, out.alloc = meter.work, meter.allocated
    out.peak, out.live = meter.peak - start, meter.live - start


def held(tg: Any, base: int, cells: int) -> None:
    """7.5: live is at most 64 cells more than the sum of the held values."""
    assert live(tg) - base <= cells + 64, f"live {live(tg) - base} > {cells} + 64"


def bounded(c: Cost, a: int, m: int = 0) -> None:
    """9.2: at most 4A+64 allocated and 8(A+M)+64 work."""
    assert c.alloc <= 4 * a + 64, f"allocated {c.alloc} > 4*{a}+64"
    assert c.work <= 8 * (a + m) + 64, f"work {c.work} > 8*({a}+{m})+64"


def free(c: Cost) -> None:
    """7.1: no work, no allocation."""
    assert c.alloc == 0 and c.work == 0, f"allocated {c.alloc}, work {c.work}"


def grad(tg: Any, outputs: Any, inputs: Any, seeds: Any = None, **options: Any) -> tuple:
    """tg.grad with lists: the contract does not say that a bare tensor is accepted."""

    def listed(value: Any) -> Any:
        return [value] if isinstance(value, tg.Tensor) else value

    return tg.grad(listed(outputs), listed(inputs), listed(seeds), **options)


def raises(error: type[BaseException], fn: Callable[[], Any]) -> None:
    try:
        fn()
    except error:
        return
    raise AssertionError(f"{error.__name__} expected")


def flat(value: Any) -> list[float]:
    if isinstance(value, (int, float)):
        return [value]
    return [x for part in value for x in flat(part)]


def same(tensor_or_list: Any, expected: Any) -> None:
    value = tensor_or_list.tolist() if hasattr(tensor_or_list, "tolist") else tensor_or_list
    got, want = flat(value), flat(expected)
    assert len(got) == len(want), f"{str(value)[:200]} != {str(expected)[:200]}"
    for x, y in zip(got, want):
        assert math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12), f"{str(value)[:200]} != {str(expected)[:200]}"


def full(tg: Any, shape: tuple[int, ...], value: float = 1.0, rg: bool = False) -> Any:
    data: Any = value
    for n in reversed(shape):
        data = [data] * n
    return tg.Tensor(data, requires_grad=rg)


def leaf(tg: Any, data: Any) -> Any:
    return tg.Tensor(data, requires_grad=True)


def spy(log: list) -> Callable[[Any], None]:
    """A hook that records the values it is given."""

    def hook(g: Any) -> None:
        log.append(g.tolist())

    return hook


def bomb(g: Any) -> Any:
    raise Boom


# -------------------------------------------------------------------------- 1 shared subgraphs


def case_diamond_values(tg: Any) -> None:
    """3.3: a gradient is the sum of one contribution per use; here z = 2 x^4."""
    x = leaf(tg, [1, 2, 3])
    y = x * x
    out = ((y + y) * y).sum()
    with cost(tg) as c:
        out.backward()
    same(x.grad, [8, 64, 216])
    # mul x*x 3+6, add 3+6, mul 3+6, sum 1+3; reached x, y, y+y, product, sum
    bounded(c, 9 + 9 + 9 + 4 + 13)


def case_same_input_twice(tg: Any) -> None:
    """3.3: each time an op has a tensor as an input gives one contribution."""
    a = leaf(tg, [[1, 2], [3, 4]])
    a.matmul(a).sum().backward()
    same(a.grad, [[7, 11], [9, 13]])
    b, d, e = leaf(tg, [3, 5]), leaf(tg, [3, 5]), leaf(tg, [3, 5])
    (b - b).sum().backward()
    (d / d).sum().backward()
    tg.concat([e, e * 2, e]).sum().backward()
    same(b.grad, [0, 0])
    same(d.grad, [0, 0])
    same(e.grad, [4, 4])


def case_doubling_paths(tg: Any) -> None:
    """9.1, 9.2: 2^30 paths, but every op passes on once: work stays linear."""
    n, depth = 10, 30
    x = full(tg, (n,), 1.0, True)
    y = x
    for _ in range(depth):
        y = y + y
    a = depth * 3 * n + (depth + 1) * n
    with tg.device.budget(8 * a + 64):
        y.backward(full(tg, (n,)))
    same(x.grad, [2**depth] * n)


def case_squaring_paths(tg: Any) -> None:
    """9.1, 9.2: a chain y = y*y has 2^30 paths."""
    n, depth = 10, 30
    x = full(tg, (n,), 1.0, True)
    y = x
    for _ in range(depth):
        y = y * y
    a = depth * 3 * n + (depth + 1) * n
    seed = full(tg, (n,))
    with cost(tg) as c:
        y.backward(seed)
    same(x.grad, [2**depth] * n)
    bounded(c, a)


def case_nested_diamonds(tg: Any) -> None:
    """3.3, 9.1: diamonds in a row keep the gradient and the cost of one pass."""
    x = leaf(tg, [2, 3])
    y = x
    for _ in range(50):
        y = (y * 1 - y * 1) + y
    out = y.sum()
    with tg.device.budget(8 * (50 * (4 + 4 + 6 + 6) + 3 + 50 * 8 + 3) + 64):
        out.backward()
    same(x.grad, [1, 1])


def case_fan_out(tg: Any) -> None:
    """3.3, 9.2: a hundred uses of one tensor, linear work and allocation."""
    n, k = 200, 100
    x = full(tg, (n,), 1.0, True)
    total = x.sum()
    for _ in range(k - 1):
        total = total + x.sum()
    with cost(tg) as c:
        total.backward()
    same(x.grad, [k] * n)
    bounded(c, k * (1 + n) + (k - 1) * 3 + n + 2 * k - 1)


def case_shared_matmul(tg: Any) -> None:
    """3.3, 9.1, 9.2: a product used four times is differentiated once."""
    rows, inner, cols = 6, 30, 6
    a = full(tg, (rows, inner), 1.0, True)
    b = full(tg, (inner, cols), 1.0, True)
    calls: list = []
    m = a.matmul(b)
    m.register_hook(spy(calls))
    out = (m + m).sum() + (m * m).sum()
    with cost(tg) as c:
        out.backward()
    cells = rows * cols
    same(calls, [[[2 + 2 * inner] * cols] * rows])
    same(a.grad, [[cols * (2 + 2 * inner)] * inner] * rows)
    same(b.grad, [[rows * (2 + 2 * inner)] * cols] * inner)
    size = (cells + 2 * rows * inner) + 2 * 3 * cells + 2 * (1 + cells) + 3
    reached = 2 * rows * inner + 3 * cells + 3
    bounded(c, size + reached, rows * inner * cols)


def case_two_outputs_shared(tg: Any) -> None:
    """3.1, 3.3: two outputs over a shared subgraph add up; each op is used once."""
    x = leaf(tg, [1, 2])
    log: list = []
    y = x * 3
    y.register_hook(spy(log))
    a, b = y * 2, y * y
    ga, gb = full(tg, (2,)), full(tg, (2,))
    (g,) = grad(tg, [a, b, a], [x], [ga, gb, ga])
    same(g, [3 * (4 + 6), 3 * (4 + 12)])
    assert len(log) == 1
    same(log[0], [10, 16])


# ----------------------------------------------------------------------------- 2 only used ops


def case_unused_branch_not_computed(tg: Any) -> None:
    """3.2, 9.2: ops that lead to no input of grad() are not used and cost nothing."""
    x = full(tg, (10,), 1.0, True)
    w = full(tg, (1000,), 0.0, True)
    heavy = w
    for _ in range(30):
        heavy = heavy.tanh()
    out = (x * 2).sum() + heavy.sum()
    with cost(tg) as c:
        (g,) = grad(tg, out, [x])
    same(g, [2] * 10)
    bounded(c, 20 + 11 + 2 + 22)


def case_unused_branch_not_consumed(tg: Any) -> None:
    """3.2, 3.7: grad() consumes only the ops it uses."""
    x, w = leaf(tg, [1, 2]), leaf(tg, [3, 4])
    other = (w * w).sum()
    out = (x * x).sum() + other
    (g,) = grad(tg, out, [x])
    same(g, [2, 4])
    other.backward()
    same(w.grad, [6, 8])
    assert x.grad is None


def case_ops_below_inputs(tg: Any) -> None:
    """3.2: an op none of whose inputs is reached is not used, so it is not consumed."""
    x = leaf(tg, [1, 2])
    y = x * 3
    z = (y * y).sum()
    (g,) = grad(tg, z, [y])
    same(g, [6, 12])
    raises(tg.GradError, lambda: grad(tg, z, [y]))
    y.sum().backward()
    same(x.grad, [3, 3])


def case_unreached_input(tg: Any) -> None:
    """3.6: an unreached input gives None with allow_unused, else GradError before anything else."""
    x, w = leaf(tg, [1, 2]), leaf(tg, [1, 2])
    log: list = []
    y = x * 2
    y.register_hook(spy(log))
    s = y.sum()
    raises(tg.GradError, lambda: grad(tg, s, [x, w]))
    assert log == [] and x.grad is None
    g, h = grad(tg, s, [x, w], allow_unused=True)
    assert h is None
    same(g, [2, 2])


def case_unreached_hooks_silent(tg: Any) -> None:
    """3.2: tensors that are not reached take no part: their hooks are not called."""
    x, w = leaf(tg, [1.0]), leaf(tg, [1.0])
    seen: list = []
    c = w * 2
    y = x * c
    for name, t in (("w", w), ("c", c), ("x", x), ("y", y)):
        t.register_hook(lambda g, name=name: seen.append(name))
    grad(tg, y, [x])
    assert seen == ["y", "x"], seen
    seen.clear()
    c.sum().backward()
    assert seen == ["c", "w"], seen


def case_one_sided_matmul(tg: Any) -> None:
    """3.2, 9.1: only the reached side of a matmul gets a contribution."""
    a, b = full(tg, (2, 50), 1.0, True), full(tg, (50, 40), 2.0, True)
    seen: list = []
    b.register_hook(spy(seen))
    s = a.matmul(b).sum()
    with cost(tg) as c:
        (g,) = grad(tg, s, [a])
    same(g, [[80] * 50] * 2)
    assert seen == []
    bounded(c, (80 + 100) + (1 + 80) + 181, 2 * 50 * 40)
    raises(tg.GradError, lambda: grad(tg, s, [b]))


def case_grad_leaves_x_grad(tg: Any) -> None:
    """3.6: grad() changes no x.grad."""
    x, w = leaf(tg, [1, 2]), leaf(tg, [1, 2])
    x.grad = tg.Tensor([7, 7])
    y = x * w
    y.retain_grad()
    grad(tg, y.sum(), [x, w])
    same(x.grad, [7, 7])
    assert w.grad is None and y.grad is None


def case_same_input_listed_twice(tg: Any) -> None:
    """3.6, 1.1: the same tensor may be listed twice; each result has a value of its own."""
    x = leaf(tg, [1, 2])
    a, b = grad(tg, (x * x).sum(), [x, x])
    same(a, [2, 4])
    same(b, [2, 4])
    a.zero_()
    same(b, [2, 4])


def case_output_is_input(tg: Any) -> None:
    """3.3: the gradient of an output includes its seed."""
    x = leaf(tg, [1, 2])
    y = x * 5
    seed = tg.Tensor([3, 4])
    gy, gx = grad(tg, [y], [y, x], [seed])
    same(gy, [3, 4])
    same(gx, [15, 20])
    (own,) = grad(tg, x, x, seed)
    same(own, [3, 4])


def case_irrelevant_output(tg: Any) -> None:
    """3.2: an output that leads to no input is not reached: no hooks, nothing consumed."""
    a, b = leaf(tg, [1]), leaf(tg, [1])
    seen: list = []
    y, z = a * 2, b * 3
    z.register_hook(spy(seen))
    (g,) = grad(tg, [y, z], [a])
    same(g, [2])
    assert seen == []
    z.backward()
    same(b.grad, [3])


def case_consumed_op_that_is_not_used(tg: Any) -> None:
    """3.2, 3.7: a consumed op none of whose inputs leads to an input of grad() is not used by it."""
    w, x = leaf(tg, [0, 0]), leaf(tg, [5, 6])
    b = w.exp()
    b.sum().backward()
    y = (x * b).sum()
    (g,) = grad(tg, y, [x])
    same(g, [1, 1])


def case_constants_and_recording(tg: Any) -> None:
    """2.2: recorded iff recording is on and an input requires a gradient; all else are leaves."""
    x, c = leaf(tg, [1, 2]), tg.Tensor([3, 4])
    assert tg.is_recording()
    assert (c * 2).is_leaf and not (c * 2).requires_grad
    y = x * c
    assert y.requires_grad and not y.is_leaf
    assert x.detach().is_leaf and not x.detach().requires_grad
    with tg.no_grad():
        assert not tg.is_recording()
        z = x * 2
        with tg.enable_grad():
            w = x * 2
        assert not tg.is_recording()
    assert z.is_leaf and not z.requires_grad and w.requires_grad and tg.is_recording()
    y.sum().backward()
    same(x.grad, [3, 4])
    assert c.grad is None
    with cost(tg) as used:
        with tg.no_grad():
            u = x * c
    assert used.alloc <= u.size + 8


# ------------------------------------------------------------------- 3 handling order and hooks


def case_order_last_created_first(tg: Any) -> None:
    """3.4: reached tensors are handled, the one created last first."""
    seen: list = []
    a, b = leaf(tg, [1]), leaf(tg, [2])
    p = a * 2
    q = b * 3
    r = p * 5
    s = q + r
    for name, t in (("a", a), ("s", s), ("p", p), ("b", b), ("r", r), ("q", q)):
        t.register_hook(lambda g, name=name: seen.append(name))
    s.backward()
    assert seen == ["s", "r", "q", "p", "b", "a"], seen


def case_hooks_chain(tg: Any) -> None:
    """3.5: hooks run in registration order; each gets the replacement of the one before."""
    x = leaf(tg, [1, 2])
    log: list = []
    x.register_hook(lambda g: g * 2)
    x.register_hook(spy(log))
    x.register_hook(lambda g: g + 1)
    x.register_hook(spy(log))
    x.sum().backward()
    same(log, [[2, 2], [3, 3]])
    same(x.grad, [3, 3])


def case_hook_once_per_call_total(tg: Any) -> None:
    """3.5: a hook runs once per call with the complete gradient."""
    x = leaf(tg, [1, 2])
    log: list = []
    x.register_hook(spy(log))
    s = (x * 2 + x * 3 + x).sum()
    s.backward(retain_graph=True)
    s.backward()
    same(log, [[6, 6], [6, 6]])
    same(x.grad, [12, 12])


def case_replacement_reaches_everything(tg: Any) -> None:
    """3.5: the op of x, x.grad and the result of grad get the replacement."""
    x = leaf(tg, [1, 2])
    y = x * 3
    y.retain_grad()
    y.register_hook(lambda g: g * 5)
    y.sum().backward()
    same(y.grad, [5, 5])
    same(x.grad, [15, 15])
    w = leaf(tg, [1])
    w.register_hook(lambda g: g + 10)
    (g,) = grad(tg, w * 2, [w])
    same(g, [12])


def case_hook_on_output_sees_seed(tg: Any) -> None:
    """3.3, 3.5: the complete gradient of an output is its seeds plus contributions."""
    x = leaf(tg, [1])
    y = x * 2
    z = y * 3
    log: list = []
    y.register_hook(spy(log))
    grad(tg, [y, z], [x])
    same(log, [[4]])


def case_hook_bad_returns(tg: Any) -> None:
    """3.5: TypeError for a non-tensor, ValueError for another shape, None keeps the gradient."""
    for value, error in ((3, TypeError), ([1, 2], TypeError), (tg.Tensor([1]), ValueError)):
        x = leaf(tg, [1, 2])
        x.register_hook(lambda g, value=value: value)
        raises(error, lambda x=x: x.sum().backward())
        assert x.grad is None
    x = leaf(tg, [1, 2])
    x.register_hook(lambda g: None)
    x.sum().backward()
    same(x.grad, [1, 1])


def case_hook_argument_state(tg: Any) -> None:
    """3.5, 3.9: without create_graph hooks run unrecorded on a tensor that needs no gradient."""
    x = leaf(tg, [1, 2])
    seen: list = []

    def hook(g: Any) -> None:
        seen.append((tg.is_recording(), g.requires_grad))

    x.register_hook(hook)
    (x * x).sum().backward()
    with tg.enable_grad():
        (x * x).sum().backward()
    assert seen == [(False, False), (False, False)], seen
    seen.clear()
    grad(tg, (x * x).sum(), x, create_graph=True)
    assert seen == [(True, True)], seen


def case_hook_mutating_argument(tg: Any) -> None:
    """1.1, 3.5: changing the argument in place and returning None leaves the gradient as it is."""
    x = leaf(tg, [1, 2])
    y = x * 3
    y.retain_grad()
    log: list = []

    def scribble(g: Any) -> None:
        g.mul_(100)

    y.register_hook(scribble)
    y.register_hook(spy(log))
    seed = tg.Tensor([4, 5])
    y.backward(seed)
    same(log, [[4, 5]])
    same(y.grad, [4, 5])
    same(x.grad, [12, 15])
    same(seed, [4, 5])


def case_saved_hook_argument(tg: Any) -> None:
    """1.1: a tensor a hook keeps does not change with later calls or other changes."""
    x = leaf(tg, [1, 2])
    kept: list = []
    x.register_hook(lambda g: kept.append(g))
    (x * 2).sum().backward()
    (x * 3).sum().backward()
    same(kept[0], [2, 2])
    same(kept[1], [3, 3])
    same(x.grad, [5, 5])
    kept[0].fill_(9)
    same(x.grad, [5, 5])
    same(kept[1], [3, 3])


def case_hook_returns_own_tensor(tg: Any) -> None:
    """1.1: a returned tensor is used with its value of that moment and is never changed."""
    n = 200
    x = full(tg, (n,), 1.0, True)
    mine = full(tg, (n,), 7.0)
    x.register_hook(lambda g: mine)
    x.sum().backward()
    x.sum().backward()
    same(mine, [7] * n)
    same(x.grad, [14] * n)
    mine.zero_()
    same(x.grad, [14] * n)


def case_hook_starts_other_call(tg: Any) -> None:
    """3.5: a hook may start calls on a graph that does not take part."""
    x, w = leaf(tg, [1, 2]), leaf(tg, [3, 4])
    got: list = []

    def hook(g: Any) -> Any:
        with tg.enable_grad():
            (inner,) = grad(tg, (w * w).sum(), [w])
        got.append(inner.tolist())
        return g + inner

    x.register_hook(hook)
    x.sum().backward()
    same(got, [[6, 8]])
    same(x.grad, [7, 9])
    assert w.grad is None


def case_handles(tg: Any) -> None:
    """3.5: remove() takes one hook away; a tensor without gradient refuses hooks."""
    x = leaf(tg, [1])
    seen: list = []
    first = x.register_hook(lambda g: seen.append(1))
    x.register_hook(lambda g: seen.append(2))
    first.remove()
    x.sum().backward()
    assert seen == [2], seen
    raises(tg.GradError, lambda: tg.Tensor([1]).register_hook(lambda g: None))
    raises(tg.GradError, lambda: x.detach().register_hook(lambda g: None))


def case_hook_of_dropped_tensor(tg: Any) -> None:
    """3.2, 3.4: an intermediate the program no longer holds is still reached and its hooks run."""
    n = 300
    base = live(tg)
    x = full(tg, (n,), 1.0, True)
    log: list = []
    y = x * 2
    y.register_hook(lambda g: log.append(g.sum().item()))
    out = y.sum()
    del y
    held(tg, base, n + 1)
    out.backward()
    assert log == [n]
    held(tg, base, 2 * n + 1)


# ---------------------------------------------------------------------- 4 consume and failure


def case_second_backward(tg: Any) -> None:
    """3.7: a consumed op makes the call fail before anything happens."""
    x = leaf(tg, [1, 2])
    log: list = []
    y = x * x
    y.register_hook(spy(log))
    x.register_hook(spy(log))
    s = y.sum()
    s.backward()
    log.clear()
    raises(tg.GradError, lambda: s.backward())
    raises(tg.GradError, lambda: grad(tg, s, [x]))
    raises(tg.GradError, lambda: grad(tg, s, [x], allow_unused=True))
    assert log == []
    same(x.grad, [2, 4])


def case_retain_graph(tg: Any) -> None:
    """3.7: retain_graph keeps the graph; its default is create_graph."""
    x = leaf(tg, [1, 2])
    s = (x * x).sum()
    s.backward(retain_graph=True)
    s.backward(retain_graph=True)
    s.backward()
    same(x.grad, [6, 12])
    raises(tg.GradError, lambda: s.backward())
    t = (x * x).sum()
    grad(tg, t, x, create_graph=True)
    grad(tg, t, x, create_graph=True, retain_graph=False)
    raises(tg.GradError, lambda: grad(tg, t, x))


def case_partly_consumed(tg: Any) -> None:
    """3.7: a call that meets one consumed op consumes nothing and calls no hook."""
    x, w = leaf(tg, [1, 2]), leaf(tg, [3, 4])
    a, b = x * 2, w * 2
    a.sum().backward()
    log: list = []
    b.register_hook(spy(log))
    total = tg.concat([a, b]).sum()
    total.register_hook(spy(log))
    raises(tg.GradError, lambda: total.backward())
    assert log == [] and w.grad is None
    same(x.grad, [2, 2])
    b.sum().backward()
    same(w.grad, [2, 2])


def case_consumed_without_saved_values(tg: Any) -> None:
    """3.7: ops that need nothing but the gradient are consumed like the others."""
    for op in (lambda x: x + 1, lambda x: x.reshape(2), lambda x: x.clone(), lambda x: -x):
        x = leaf(tg, [1, 2])
        y = op(x)
        y.sum().backward()
        raises(tg.GradError, lambda y=y: y.backward(tg.Tensor([1, 1])))


def case_hook_raises(tg: Any) -> None:
    """3.8: a raising hook changes no grad and consumes all ops of the call."""
    x = leaf(tg, [1, 2])
    w = leaf(tg, [3, 4])
    x.grad = tg.Tensor([5, 5])
    y = x * w
    y.retain_grad()
    s = y.sum()
    x.register_hook(bomb)
    raises(Boom, lambda: s.backward())
    same(x.grad, [5, 5])
    assert w.grad is None and y.grad is None
    raises(tg.GradError, lambda: s.backward())
    raises(tg.GradError, lambda: y.backward(tg.Tensor([1, 1])))


def case_hook_raises_retained(tg: Any) -> None:
    """3.8: with retain_graph the graph can be used as before."""
    x, w = leaf(tg, [1, 2]), leaf(tg, [3, 4])
    s = (x * w).sum()
    handle = x.register_hook(bomb)
    raises(Boom, lambda: s.backward(retain_graph=True))
    assert x.grad is None and w.grad is None
    handle.remove()
    s.backward()
    same(x.grad, [3, 4])
    same(w.grad, [1, 2])


def case_bad_return_consumes(tg: Any) -> None:
    """3.8: a return value that is not allowed fails like an exception."""
    x = leaf(tg, [1, 2])
    s = (x * x).sum()
    handle = x.register_hook(lambda g: 0)
    raises(TypeError, lambda: s.backward())
    handle.remove()
    raises(tg.GradError, lambda: s.backward())
    assert x.grad is None


def case_failure_releases(tg: Any) -> None:
    """7.4: when a call fails, all its ops are released before the exception reaches the caller."""
    n = 1000
    base = live(tg)
    x, w = full(tg, (n,), 1.0, True), full(tg, (n,), 2.0, True)
    y = x * w
    s = y.sum()
    s.register_hook(bomb)
    del x, w
    held(tg, base, 3 * n + 1)
    try:
        s.backward()
    except Boom:
        held(tg, base, n + 1)
    else:
        raise AssertionError("the hook did not raise")


def case_release_before_next_tensor(tg: Any) -> None:
    """7.4, 9.3: a consumed op releases what it saved before the next tensor is handled."""
    n = 1000
    base = live(tg)
    x = full(tg, (n,), 0.0, True)
    y = x.exp()
    s = y.sum()
    del y
    seen: list = []
    x.register_hook(lambda g: seen.append(live(tg) - base))
    s.backward()
    if real(tg):
        assert seen[0] <= (n + 1) + 128 + n, seen
    same(x.grad, [1] * n)


def case_consumed_op_releases_inputs(tg: Any) -> None:
    """7.4, 7.5: after consumption the op no longer holds its inputs, so their grads go with them."""
    n = 1000
    base = live(tg)
    x = full(tg, (n,), 1.0, True)
    y = x * 2
    y.backward(full(tg, (n,)))
    held(tg, base, 3 * n)  # x, y, x.grad
    del x
    held(tg, base, n)


def case_seed_errors(tg: Any) -> None:
    """3.1: GradError for an output without gradient or a missing seed, ValueError for a wrong shape."""
    x = leaf(tg, [1, 2])
    y = x * 2
    raises(tg.GradError, lambda: tg.Tensor(1.0).backward())
    raises(tg.GradError, lambda: y.detach().backward(tg.Tensor([1, 1])))
    raises(tg.GradError, lambda: grad(tg, tg.Tensor(1.0), [x]))
    raises(tg.GradError, lambda: y.backward())
    raises(tg.GradError, lambda: grad(tg, y, [x]))
    raises(ValueError, lambda: y.backward(tg.Tensor([1, 1, 1])))
    raises(ValueError, lambda: grad(tg, y, [x], tg.Tensor([[1, 1]])))
    with cost(tg) as c:
        y.backward(tg.Tensor([1, 3]))
    same(x.grad, [2, 6])
    assert c.work <= 2 + 8 * (4 + 4) + 64
    one = leaf(tg, [[5]]) * 2
    one.backward()


# --------------------------------------------------------------------- 5 values are independent


def case_detach_independent(tg: Any) -> None:
    """1.1, 7.1: detach shares the value for free and neither side sees the other change."""
    n = 300
    x = full(tg, (n,), 1.0, True)
    base = live(tg)
    with cost(tg) as c:
        d = x.detach()
    free(c)
    held(tg, base, 0)
    d.fill_(5)
    same(x, [1] * n)
    e = x.detach()
    x.fill_(3)
    same(e, [1] * n)
    same(d, [5] * n)


def case_clone_independent(tg: Any) -> None:
    """1.1, 7.1: clone does no work, recorded or not."""
    n = 300
    x = full(tg, (n,), 1.0, True)
    c0 = full(tg, (n,), 2.0)
    with cost(tg) as c:
        a, b = x.clone(), c0.clone()
    free(c)
    assert not a.is_leaf and b.is_leaf
    x.fill_(4)
    b.fill_(6)
    same(a, [1] * n)
    same(c0, [2] * n)
    a.sum().backward()
    same(x.grad, [1] * n)


def case_reshape_independent(tg: Any) -> None:
    """1.1, 7.1: reshape does no work and allocates nothing; the values are separate."""
    x = tg.Tensor([[1, 2], [3, 4]])
    with cost(tg) as c:
        r = x.reshape(4)
    free(c)
    r.add_(tg.Tensor([1, 1, 1, 1]))
    same(x, [[1, 2], [3, 4]])
    x.fill_(0)
    same(r, [2, 3, 4, 5])
    w = leaf(tg, [1, 2])
    v = w.reshape(2, 1)
    w.zero_()
    same(v, [[1], [2]])


def case_grad_attribute_independent(tg: Any) -> None:
    """1.1, 7.1: reading and setting x.grad is free; copies change independently."""
    n = 300
    x = full(tg, (n,), 1.0, True)
    g = full(tg, (n,), 2.0)
    with cost(tg) as c:
        x.grad = g
        r = x.grad
    free(c)
    g.fill_(9)
    same(x.grad, [2] * n)
    r.fill_(8)
    same(x.grad, [2] * n)
    same(g, [9] * n)
    held_value = x.grad
    x.sum().backward()
    same(held_value, [2] * n)
    same(x.grad, [3] * n)


def case_grad_results_independent(tg: Any) -> None:
    """1.1: results of grad and the seed have values of their own."""
    a, b = leaf(tg, [1, 2]), leaf(tg, [1, 2])
    seed = tg.Tensor([3, 4])
    ga, gb = grad(tg, a + b, [a, b], seed)
    ga.zero_()
    same(gb, [3, 4])
    same(seed, [3, 4])
    gb.fill_(1)
    same(seed, [3, 4])


def case_grads_of_one_call_independent(tg: Any) -> None:
    """1.1: two grads written by one call accumulate and change separately."""
    a, b = leaf(tg, [1, 2]), leaf(tg, [1, 2])
    (a + b).backward(tg.Tensor([3, 4]))
    (a * 2).sum().backward()
    same(a.grad, [5, 6])
    same(b.grad, [3, 4])
    tg.clip_grad_norm_([a], 1.0)
    same(b.grad, [3, 4])


def case_seed_changed_afterwards(tg: Any) -> None:
    """1.1, 7.1: the seed is used with the value it has at the call."""
    x = leaf(tg, [1, 2])
    seed = tg.Tensor([3, 4])
    x.backward(seed)
    seed.fill_(0)
    same(x.grad, [3, 4])
    y = x * 1
    seed2 = tg.Tensor([1, 1])
    y.backward(seed2)
    same(seed2, [1, 1])
    seed2.fill_(100)
    same(x.grad, [4, 5])


def case_state_dict_independent(tg: Any) -> None:
    """1.1, 4.2: state_dict entries and load_state_dict sources are not tied to the optimizer."""
    p = leaf(tg, [1, 2])
    p.grad = tg.Tensor([1, 1])
    opt = tg.SGD([p], 1.0, momentum=0.5)
    opt.step()
    sd = opt.state_dict()
    sd["state"][0]["v"].fill_(100)
    same(opt.state_dict()["state"][0]["v"], [1, 1])
    opt.load_state_dict(sd)
    sd["state"][0]["v"].fill_(7)
    same(opt.state_dict()["state"][0]["v"], [100, 100])
    opt.step()
    same(p, [0 - 51, 1 - 51])
    same(sd["state"][0]["v"], [7, 7])


def case_assign(tg: Any) -> None:
    """1.1, 1.2, 7.1: assign_ shares for free, returns the tensor, later changes stay local."""
    n = 300
    a, b = full(tg, (n,), 1.0, True), full(tg, (n,), 2.0)
    base = live(tg)
    with cost(tg) as c:
        out = a.assign_(b)
    free(c)
    assert out is a and a.requires_grad and a.is_leaf
    if real(tg):
        assert live(tg) - base <= -n + 64
    b.fill_(3)
    same(a, [2] * n)
    a.add_(b)
    same(b, [3] * n)


def case_recorded_values_kept(tg: Any) -> None:
    """1.3: ops keep the values their inputs had; the gradient still goes to the input."""
    x, w = leaf(tg, [1, 2]), leaf(tg, [3, 4])
    a = leaf(tg, [[1, 2]])
    b = leaf(tg, [[3], [4]])
    s = (x * w).sum() + a.matmul(b).sum() + x.log().sum()
    for t in (x, w, a, b):
        t.fill_(50)
    s.backward()
    same(x.grad, [3 + 1, 4 + 0.5])
    same(w.grad, [1, 2])
    same(a.grad, [[3, 4]])
    same(b.grad, [[1], [2]])


def case_recorded_constants_kept(tg: Any) -> None:
    """1.3: a constant input changed afterwards does not change the gradient."""
    x = leaf(tg, [1, 2])
    c = tg.Tensor([3, 4])
    d = tg.Tensor([2, 4])
    s = (x * c + x / d).sum()
    c.zero_()
    d.fill_(1)
    s.backward()
    same(x.grad, [3.5, 4.25])


def case_in_place_rules(tg: Any) -> None:
    """1.2: in place only on leaves (GradError), same shape (ValueError), returns self, not recorded."""
    x = leaf(tg, [1, 2])
    y = x * 2
    for change in (
        lambda: y.zero_(),
        lambda: y.fill_(1),
        lambda: y.mul_(2),
        lambda: y.add_(tg.Tensor([1, 1])),
        lambda: y.assign_(tg.Tensor([1, 1])),
    ):
        raises(tg.GradError, change)
    raises(ValueError, lambda: x.add_(tg.Tensor([1])))
    raises(ValueError, lambda: x.assign_(tg.Tensor([[1, 2]])))
    raises(ValueError, lambda: x.mul_(tg.Tensor(2.0)))
    assert x.add_(tg.Tensor([1, 1]), alpha=3) is x
    same(x, [4, 5])
    assert x.mul_(2) is x and x.mul_(x.detach()) is x
    same(x, [64, 100])
    assert x.fill_(2) is x and x.is_leaf and x.requires_grad
    x.add_(x)
    same(x, [4, 4])
    assert x.zero_() is x
    same(y, [2, 4])


def case_grad_setter_rules(tg: Any) -> None:
    """3.6: x.grad takes only the value; ValueError for another shape, GradError without gradient."""
    x = leaf(tg, [1, 2])
    assert x.grad is None
    raises(ValueError, lambda: setattr(x, "grad", tg.Tensor([1])))
    raises(tg.GradError, lambda: setattr(tg.Tensor([1]), "grad", tg.Tensor([1])))
    source = x * 3
    x.grad = source
    assert x.grad.is_leaf
    same(x.grad, [3, 6])
    x.grad = None
    assert x.grad is None


# -------------------------------------------------------------------------- 6 in-place storage

N = 500


def _changes(tg: Any, x: Any) -> list:
    other = full(tg, (N,), 1.0)
    return [
        lambda: x.add_(other),
        lambda: x.add_(other, alpha=2),
        lambda: x.mul_(2),
        lambda: x.mul_(other),
        lambda: x.fill_(1),
        lambda: x.zero_(),
    ]


def _in_place(tg: Any, change: Callable[[], Any]) -> None:
    with cost(tg) as c:
        change()
    assert c.alloc < N and c.live <= 0, f"sole holder, yet allocated {c.alloc}"


def _copies(tg: Any, change: Callable[[], Any]) -> None:
    with cost(tg) as c:
        change()
    if real(tg):
        assert N <= c.alloc < 2 * N and c.live >= N, f"held elsewhere: allocated {c.alloc}, live {c.live}"


def case_sole_holder(tg: Any) -> None:
    """7.2: with one holder every in-place method writes into the storage that is there."""
    x = full(tg, (N,), 1.0, True)
    for change in _changes(tg, x):
        _in_place(tg, change)


def case_held_by_detach(tg: Any) -> None:
    """7.2: another live tensor forces one new value; when it is gone, nothing again."""
    x = full(tg, (N,), 1.0, True)
    for change in _changes(tg, x):
        d = x.detach()
        before = d.tolist()
        _copies(tg, change)
        assert d.tolist() == before
        _in_place(tg, change)
        del d


def case_holder_gives_up(tg: Any) -> None:
    """7.2: what held the value earlier, but no longer does, does not count."""
    x = full(tg, (N,), 1.0, True)
    d = x.detach()
    _copies(tg, lambda: d.fill_(2))
    _in_place(tg, lambda: x.fill_(3))
    _in_place(tg, lambda: d.fill_(4))
    same(x, [3] * N)
    same(d, [4] * N)
    e = x.detach()
    del e
    _in_place(tg, lambda: x.fill_(5))


def case_held_by_reshape_and_clone(tg: Any) -> None:
    """7.1, 7.2: reshape and clone hold the same value, so a change on either side copies once."""
    x = full(tg, (N,), 1.0, True)
    r = x.reshape(N // 2, 2)
    _copies(tg, lambda: x.fill_(2))
    same(r, [[1, 1]] * (N // 2))
    del r
    q = x.clone()
    _copies(tg, lambda: x.fill_(3))
    same(q, [2] * N)
    del q
    y = full(tg, (N,), 1.0)
    view = y.reshape(N // 2, 2)
    _copies(tg, lambda: view.fill_(7))
    same(y, [1] * N)
    _in_place(tg, lambda: view.fill_(8))
    _in_place(tg, lambda: y.fill_(9))


def case_held_by_grad(tg: Any) -> None:
    """7.1, 7.2: a grad that holds the value counts as a holder."""
    x = full(tg, (N,), 1.0, True)
    x.grad = x
    _copies(tg, lambda: x.fill_(2))
    same(x.grad, [1] * N)
    w = full(tg, (N,), 3.0, True)
    g = full(tg, (N,), 4.0)
    w.grad = g
    _copies(tg, lambda: g.fill_(0))
    same(w.grad, [4] * N)


def case_saved_by_op(tg: Any) -> None:
    """7.2, 7.3: an op that saved the value counts until it is consumed."""
    x, w = full(tg, (N,), 2.0, True), full(tg, (N,), 3.0, True)
    s = (x * w).sum()
    _copies(tg, lambda: x.fill_(10))
    _in_place(tg, lambda: x.fill_(11))
    _copies(tg, lambda: w.fill_(12))
    s.backward()
    same(x.grad, [3] * N)
    same(w.grad, [2] * N)


def case_released_by_consumption(tg: Any) -> None:
    """7.2, 7.4: a consumed op no longer holds what it saved; a retained one does."""
    x = full(tg, (N,), 2.0, True)
    s = (x * x).sum()
    s.backward(retain_graph=True)
    _copies(tg, lambda: x.fill_(3))
    s.backward()
    same(x.grad, [8] * N)
    t = (x * x).sum()
    t.backward()
    _in_place(tg, lambda: x.fill_(4))


def case_released_by_dropping(tg: Any) -> None:
    """7.2, 7.4: an op whose result can no longer be reached is released at once."""
    x, w = full(tg, (N,), 2.0, True), full(tg, (N,), 3.0, True)
    y = x * w
    s = y.sum()
    del y
    _copies(tg, lambda: x.fill_(1))
    _in_place(tg, lambda: x.fill_(2))
    s.backward(retain_graph=True)
    v = x * w
    del s
    del v
    _in_place(tg, lambda: x.fill_(5))
    _in_place(tg, lambda: w.fill_(6))


def case_not_saved_by_op(tg: Any) -> None:
    """7.3, 7.2: ops that save nothing for any input leave the storage to the leaf."""
    x, w = full(tg, (N,), 2.0, True), full(tg, (N,), 3.0, True)
    keep = [x + w, x - 1, x * 2, x / 2, -x, x.sum(), x.mean(), x.take([0]), x[1], tg.concat([x, w])]
    for change in _changes(tg, x):
        _in_place(tg, change)
    _in_place(tg, lambda: w.fill_(1))
    del keep


def case_one_sided_saves(tg: Any) -> None:
    """7.3: only the operand the other gradient needs is saved."""
    x = full(tg, (N,), 2.0, True)
    const = full(tg, (N,), 3.0)
    y = x * const
    z = x / const
    u = x.exp()
    _in_place(tg, lambda: x.fill_(1))
    _copies(tg, lambda: const.fill_(1))
    grad(tg, (y + z + u).sum(), x)
    m = full(tg, (2, N // 2), 1.0, True)
    k = full(tg, (N // 2, 2), 1.0)
    v = m.matmul(k)
    _in_place(tg, lambda: m.fill_(2))
    del v


def case_accumulate_in_place(tg: Any) -> None:
    """7.2: adding to an existing x.grad writes into it unless something else holds its value."""
    x = full(tg, (N,), 1.0, True)
    seed = full(tg, (N,), 1.0)
    x.backward(seed)
    x.backward(seed)
    base = live(tg)
    x.backward(seed)
    held(tg, base, 0)
    same(x.grad, [3] * N)
    kept = x.grad
    with cost(tg) as c:
        x.backward(seed)
    if real(tg):
        assert c.live >= N - 64
    assert c.live <= N + 64
    same(kept, [3] * N)
    same(x.grad, [4] * N)
    del kept
    base = live(tg)
    x.backward(seed)
    held(tg, base, 0)


# ------------------------------------------------------------------------------ 7 what ops save


def _saves(
    tg: Any,
    op: Callable[..., Any],
    inputs: list[tuple],
    cells: int,
    grads: list,
    result: float,
) -> None:
    """Make the inputs (shape, value, requires_grad), record op, drop the inputs, and count.

    ``cells`` is what 7.5 allows to be held: the result and the saved values, each once. The gradients
    that reach the inputs (given as one constant each, None for no gradient) show the saved values work.
    """
    base = live(tg)
    tensors = [full(tg, shape, value, rg) for shape, value, rg in inputs]
    logs: list[list] = [[] for _ in tensors]
    for t, log in zip(tensors, logs):
        if t.requires_grad:
            t.register_hook(spy(log))
    with cost(tg) as made:
        out = op(*tensors)
    assert made.alloc <= out.size + 8, f"op allocated {made.alloc} for {out.size} cells"
    del tensors, t
    held(tg, base, cells)
    assert set(flat(out.tolist())) == {result}, out.tolist()[:3]
    if out.requires_grad:
        out.backward(full(tg, out.shape))
    for log, expected in zip(logs, grads):
        if expected is None:
            assert log == []
        else:
            assert len(log) == 1
            same(sorted(set(flat(log[0]))), expected)


def case_saves_mul_div(tg: Any) -> None:
    """7.3: a*b saves the other operand; a/b saves b, and for b also the result."""
    n = 400
    a, b = ((n,), 8.0, True), ((n,), 2.0, True)
    ca, cb = ((n,), 8.0, False), ((n,), 2.0, False)
    _saves(tg, lambda x, y: x * y, [a, b], 3 * n, [[2], [8]], 16)
    _saves(tg, lambda x, y: x * y, [a, cb], 2 * n, [[2], None], 16)
    _saves(tg, lambda x, y: x * y, [ca, b], 2 * n, [None, [8]], 16)
    _saves(tg, lambda x, y: x / y, [a, b], 2 * n, [[0.5], [-2]], 4)
    _saves(tg, lambda x, y: x / y, [a, cb], 2 * n, [[0.5], None], 4)
    _saves(tg, lambda x, y: x / y, [ca, b], 2 * n, [None, [-2]], 4)


def case_saves_matmul(tg: Any) -> None:
    """7.3: matmul saves the other factor, for each side that needs a gradient."""
    a, b = ((20, 30), 1.0, True), ((30, 10), 1.0, True)
    ca, cb = ((20, 30), 1.0, False), ((30, 10), 1.0, False)
    _saves(tg, lambda x, y: x.matmul(y), [a, b], 200 + 600 + 300, [[10], [20]], 30)
    _saves(tg, lambda x, y: x.matmul(y), [a, cb], 200 + 300, [[10], None], 30)
    _saves(tg, lambda x, y: x.matmul(y), [ca, b], 200 + 600, [None, [20]], 30)
    flipped = ((30, 20), 1.0, True)
    _saves(tg, lambda x, y: x.matmul(y, transpose_a=True), [flipped, b], 200 + 600 + 300, [[10], [20]], 30)


def case_saves_result(tg: Any) -> None:
    """7.3: exp, sqrt, tanh and relu save the result only; the input value is released."""
    n = 500
    _saves(tg, lambda x: x.exp(), [((n,), 0.0, True)], n, [[1]], 1)
    _saves(tg, lambda x: x.sqrt(), [((n,), 4.0, True)], n, [[0.25]], 2)
    _saves(tg, lambda x: x.tanh(), [((n,), 0.0, True)], n, [[1]], 0)
    _saves(tg, lambda x: x.relu(), [((n,), 3.0, True)], n, [[1]], 3)


def case_saves_result_of_dropped(tg: Any) -> None:
    """7.3, 7.5: the saved result stays when the program drops the tensor."""
    n = 500
    base = live(tg)
    x = full(tg, (n,), 0.0, True)
    y = x.exp()
    s = y.sum()
    del y, x
    held(tg, base, n + 1)
    s.backward()
    held(tg, base, 1)


def case_saves_log_logsumexp(tg: Any) -> None:
    """7.3: log saves the input, logsumexp the input and the result."""
    n = 500
    _saves(tg, lambda x: x.log(), [((n,), 1.0, True)], 2 * n, [[1]], 0)
    _saves(tg, lambda x: x.logsumexp(), [((20, 4), 0.0, True)], 80 + 20, [[0.25]], math.log(4))


def case_saves_nothing_arithmetic(tg: Any) -> None:
    """7.3: + - neg and ops with a number save nothing of those inputs."""
    n = 500
    a, b = ((n,), 8.0, True), ((n,), 2.0, True)
    _saves(tg, lambda x, y: x + y, [a, b], n, [[1], [1]], 10)
    _saves(tg, lambda x, y: x - y, [a, b], n, [[1], [-1]], 6)
    _saves(tg, lambda x: -x, [a], n, [[-1]], -8)
    _saves(tg, lambda x: x * 3, [a], n, [[3]], 24)
    _saves(tg, lambda x: 3 - x, [a], n, [[-1]], -5)
    _saves(tg, lambda x: x / 2, [a], n, [[0.5]], 4)


def case_saves_nothing_shapes(tg: Any) -> None:
    """7.3, 7.1: sum, mean, reshape, clone and T save nothing."""
    a = ((20, 30), 2.0, True)
    _saves(tg, lambda x: x.sum(), [a], 1, [[1]], 1200)
    _saves(tg, lambda x: x.sum(axis=0), [a], 30, [[1]], 40)
    _saves(tg, lambda x: x.mean(), [a], 1, [[1 / 600]], 2)
    _saves(tg, lambda x: x.mean(axis=1), [a], 20, [[1 / 30]], 2)
    _saves(tg, lambda x: x.reshape(600), [a], 600, [[1]], 2)
    _saves(tg, lambda x: x.clone(), [a], 600, [[1]], 2)
    _saves(tg, lambda x: x.T, [a], 600, [[1]], 2)


def case_saves_nothing_rows(tg: Any) -> None:
    """7.3, 7.5: indexing, slicing, take and concat save nothing; row lists are not cells."""
    a = ((20, 30), 2.0, True)
    _saves(tg, lambda x: x[3], [a], 30, [[0, 1]], 2)
    _saves(tg, lambda x: x[2:4], [a], 60, [[0, 1]], 2)
    _saves(tg, lambda x: x.take([1, 1]), [a], 60, [[0, 2]], 2)
    _saves(tg, lambda x, y: tg.concat([x, y]), [a, a], 1200, [[1], [1]], 2)


def case_saves_chain(tg: Any) -> None:
    """7.3, 7.5: a chain of ops that save nothing holds its last value only."""
    n = 500
    base = live(tg)
    y = full(tg, (n,), 0.0, True)
    for _ in range(50):
        y = y + 1
    held(tg, base, n)
    y = y.sum()
    held(tg, base, 1)


def case_saves_nothing_unrecorded(tg: Any) -> None:
    """2.2, 7.3: unrecorded ops keep nothing of their inputs."""
    n = 500
    base = live(tg)
    x = full(tg, (n,), 0.0)
    y = x.exp()
    z = y * x
    del x, y
    held(tg, base, n)
    w = full(tg, (n,), 0.0, True)
    with tg.no_grad():
        u = w.exp() * w
    del w
    held(tg, base, 2 * n)
    assert z.is_leaf and u.is_leaf


# ------------------------------------------------------------------------ 8 release during call


def case_release_step_by_step(tg: Any) -> None:
    """9.3, 7.4: while hooks run, only unreleased saves and pending gradients are held."""
    n, k = 200, 8
    base = live(tg)
    x = full(tg, (n,), 0.0, True)
    seen: list = []
    chain = [x]
    for _ in range(k):
        chain.append(chain[-1].tanh())
    for i, t in enumerate(chain):
        t.register_hook(lambda g, i=i: seen.append((i, live(tg) - base)))
    s = chain[-1].sum()
    del chain, t
    held(tg, base, (k + 1) * n + 1)
    s.backward()
    assert [i for i, _ in seen] == list(range(k, -1, -1))
    for i, cells in seen:
        allowed = (n + 1 + i * n) + 128 + n
        assert cells <= allowed, f"at tensor {i}: live {cells} > {allowed}"
    held(tg, base, 2 * n + 1)


def case_peak_of_long_chain(tg: Any) -> None:
    """9.3: gradients of handled tensors are not kept; the peak is bounded by one op."""
    n = 1000
    x = full(tg, (n,), 0.0, True)
    base = live(tg) - n
    y = x
    for _ in range(40):
        y = y + 1
    s = y.sum()
    del y
    before = live(tg)
    with cost(tg) as c:
        s.backward()
    assert before - base + c.peak <= (n + 1) + 128 + 2 * n + 4 * 2 * n, c.peak
    same(x.grad, [1] * n)


def case_pending_freed_before_leaf(tg: Any) -> None:
    """9.3: at the last hook only the destination's gradient is pending."""
    n = 1000
    base = live(tg)
    x = full(tg, (n,), 0.0, True)
    y = x
    for _ in range(20):
        y = (y * 2) * 0.5
    s = y.sum()
    del y
    seen: list = []
    x.register_hook(lambda g: seen.append(live(tg) - base))
    s.backward()
    assert seen[0] <= (n + 1) + 128 + n, seen
    same(x.grad, [1] * n)


def case_peak_with_saved_constants(tg: Any) -> None:
    """9.3, 7.5: a constant saved by many ops counts once; gradients do not pile up."""
    n, k = 500, 30
    base = live(tg)
    x = full(tg, (n,), 1.0, True)
    one = full(tg, (n,), 1.0)
    y = x
    for _ in range(k):
        y = y * one
    s = y.sum()
    del y
    held(tg, base, 2 * n + 1)
    before = live(tg)
    with cost(tg) as c:
        s.backward()
    assert before - base + c.peak <= (2 * n + 1) + 128 + 2 * n + 4 * 2 * n, c.peak
    same(x.grad, [1] * n)


def case_retained_grads_end(tg: Any) -> None:
    """7.5, 9.3: a retained grad lasts while its tensor or an unreleased op using it does."""
    n = 500
    base = live(tg)
    x = full(tg, (n,), 1.0, True)
    y = x * 2
    y.retain_grad()
    s = (y * 3).sum()
    s.backward()
    held(tg, base, 4 * n + 1)  # x, y, x.grad, y.grad
    del y
    held(tg, base, 2 * n + 1)


def case_grad_holds_results_only(tg: Any) -> None:
    """7.5, 3.6: after grad() only the program's tensors and the results remain."""
    n = 500
    base = live(tg)
    x = full(tg, (n,), 0.0, True)
    s = x.tanh().exp().sum()
    (g,) = grad(tg, s, [x])
    held(tg, base, 2 * n + 1)
    del g
    held(tg, base, n + 1)


def case_dropped_graph_freed(tg: Any) -> None:
    """7.4, 7.5: dropping a graph frees it by reference counting alone."""
    n = 500
    base = live(tg)
    x = full(tg, (n,), 1.0, True)
    a = x.exp()
    b = a.sqrt().tanh().relu()
    c = b / x
    d = c.log() * c
    e = d.reshape(20, 25).logsumexp()
    held(tg, base, 12 * n)
    del a, b, c, d, e
    held(tg, base, n)
    del x
    held(tg, base, 0)


def case_hook_on_graph_freed(tg: Any) -> None:
    """7.4: hooks do not keep a dropped graph or its saved values alive."""
    n = 500
    base = live(tg)
    x = full(tg, (n,), 0.0, True)
    y = x.exp()
    y.register_hook(lambda g: None)
    x.register_hook(lambda g: None)
    z = y.exp()
    z.register_hook(lambda g: None)
    del y
    held(tg, base, 3 * n)
    del z
    held(tg, base, n)


def case_matmul_chain_release(tg: Any) -> None:
    """9.3, 7.4: saved factors go as soon as their product has been differentiated."""
    k = 20
    base = live(tg)
    x = full(tg, (k, k), 0.0, True)
    a = x.exp()
    b = a.matmul(a)
    c = b.matmul(b)
    s = c.sum()
    del a, b, c
    seen: list = []
    x.register_hook(lambda g: seen.append(live(tg) - base))
    s.backward()
    assert seen[0] <= (k * k + 1) + 128 + k * k, seen


def case_replaced_gradient_not_kept(tg: Any) -> None:
    """9.3, 3.5: once a hook has replaced a gradient, only the replacement is pending."""
    n = 500
    base = live(tg)
    x = full(tg, (n,), 1.0, True)
    s = x.sum()
    seen: list = []
    x.register_hook(lambda g: g * 2)
    x.register_hook(lambda g: seen.append(live(tg) - base))
    s.backward()
    assert seen[0] <= (n + 1) + 128 + n, seen
    same(x.grad, [2] * n)


# -------------------------------------------------------------------------- 9 rows and slices


def case_rows_in_a_loop(tg: Any) -> None:
    """9.2, 9.3: indexing row by row costs the rows, not the whole tensor each time."""
    n, w = 100, 20
    base = live(tg)
    x = full(tg, (n, w), 1.0, True)
    total = x[0].sum()
    for i in range(1, n):
        total = total + x[i].sum()
    with cost(tg) as c:
        total.backward()
    a = n * w + n * (1 + w) + (n - 1) * 3 + 2 * n * w + 2 * n
    bounded(c, a)
    assert c.peak <= 2 * n * w + 500, c.peak
    same(x.grad, [[1] * w] * n)
    held(tg, base, 2 * n * w + 1)


def case_slices_sliding(tg: Any) -> None:
    """9.2, 2.1: overlapping slices add up and stay linear."""
    n, w = 100, 10
    x = full(tg, (n, w), 1.0, True)
    total = x[0:2].sum()
    for i in range(1, n - 1):
        total = total + x[i : i + 2].sum()
    k = n - 1
    with cost(tg) as c:
        total.backward()
    bounded(c, k * 2 * w + k * (1 + 2 * w) + (k - 1) * 3 + n * w + k * 2 * w + 2 * k)
    same(x.grad, [[1] * w] + [[2] * w] * (n - 2) + [[1] * w])


def case_take_in_a_loop(tg: Any) -> None:
    """9.2, 3.3: repeated rows count each time; take costs its result."""
    n, w = 100, 20
    x = full(tg, (n, w), 1.0, True)
    total = x.take([0, 0]).sum()
    for i in range(1, n):
        total = total + x.take([i, i]).sum()
    with cost(tg) as c:
        total.backward()
    bounded(c, n * 2 * w + n * (1 + 2 * w) + (n - 1) * 3 + n * w + n * 2 * w + 2 * n)
    same(x.grad, [[2] * w] * n)


def case_take_repeated(tg: Any) -> None:
    """2.1, 3.3: take with repeated and negative rows."""
    x = leaf(tg, [[1, 2], [3, 4], [5, 6]])
    y = x.take([1, 1, -1, 1])
    same(y, [[3, 4], [3, 4], [5, 6], [3, 4]])
    y.backward(tg.Tensor([[1, 2], [3, 4], [5, 6], [7, 8]]))
    same(x.grad, [[0, 0], [11, 14], [5, 6]])


def case_rows_mixed_with_dense(tg: Any) -> None:
    """3.3, 1.1: rows and whole contributions add up without touching other gradients."""
    for first in (True, False):
        x, a = leaf(tg, [[1], [2], [3]]), leaf(tg, [[0], [0], [0]])
        if first:
            dense = (x + a).sum()
            rows = x[1].sum() + x.take([1, 2]).sum()
        else:
            rows = x[1].sum() + x.take([1, 2]).sum()
            dense = (x + a).sum()
        (dense + rows).backward()
        same(x.grad, [[1], [3], [2]])
        same(a.grad, [[1], [1], [1]])


def case_rows_with_seed(tg: Any) -> None:
    """1.1, 3.3: a seed that becomes a gradient is not changed by rows added to it."""
    n = 200
    x = full(tg, (n,), 1.0, True)
    seed, one = full(tg, (n,), 5.0), tg.Tensor(1.0)
    first = x[0]
    for outputs, seeds in (([x, first], [seed, one]), ([first, x], [one, seed])):
        (g,) = grad(tg, outputs, [x], seeds, retain_graph=True)
        same(g, [6] + [5] * (n - 1))
        same(seed, [5] * n)


def case_rows_hook_complete(tg: Any) -> None:
    """3.5: the hook of a sliced tensor runs once, after all rows arrived."""
    x = leaf(tg, [1, 2, 3])
    log: list = []
    x.register_hook(spy(log))
    (x[0] + x[1] * 2 + x[2] * 3 + x[0:2].sum()).backward()
    same(log, [[2, 3, 3]])


def case_rows_of_non_leaf(tg: Any) -> None:
    """9.2, 3.6: rows of an intermediate stay linear; retain_grad sees the sum."""
    n, w = 100, 10
    p = full(tg, (n, w), 1.0, True)
    h = p * 2
    h.retain_grad()
    total = h[0].sum()
    for i in range(1, n):
        total = total + h[i].sum()
    with cost(tg) as c:
        total.backward()
    bounded(c, 2 * n * w + n * w + n * (1 + w) + (n - 1) * 3 + 2 * n * w + n * w + 2 * n)
    same(h.grad, [[1] * w] * n)
    same(p.grad, [[2] * w] * n)


def case_index_semantics(tg: Any) -> None:
    """2.1: indices, slices and rows mean what they mean for a Python sequence."""
    x = leaf(tg, [1, 2, 3, 4])
    same(x[-1], 4)
    assert x[0].shape == () and x[1:-1].shape == (2,)
    same(x[1:-1], [2, 3])
    same(x[-10:2], [1, 2])
    same(x[2:], [3, 4])
    same(x.take([-4, 3]), [1, 4])
    for bad in (lambda: x[4], lambda: x[-5], lambda: x.take([4]), lambda: x.take([0, -5])):
        raises(IndexError, bad)
    x[1:][1:][-1].backward()
    same(x.grad, [0, 0, 0, 1])


def case_concat_of_rows(tg: Any) -> None:
    """2.1, 3.3, 9.2: rows put together again give the same value and gradient."""
    n, w = 60, 5
    x = full(tg, (n, w), 1.0, True)
    y = tg.concat([x[i : i + 1] for i in range(n)])
    assert y.shape == (n, w)
    seed = full(tg, (n, w), 3.0)
    with cost(tg) as c:
        y.backward(seed)
    bounded(c, n * w + 2 * n * w + 2 * n * w + n * w)
    same(x.grad, [[3] * w] * n)


# ------------------------------------------------------------------------------- 10 higher order


def case_cubic_three_orders(tg: Any) -> None:
    """3.9: gradients can be differentiated again, to any order."""
    x = leaf(tg, [1, 2, 3])
    (g,) = grad(tg, (x * x * x).sum(), [x], create_graph=True)
    same(g, [3, 12, 27])
    assert g.requires_grad and not g.is_leaf
    (h,) = grad(tg, g.sum(), [x], create_graph=True)
    same(h, [6, 12, 18])
    (k,) = grad(tg, h.sum(), [x])
    same(k, [6, 6, 6])


def case_second_exp_tanh(tg: Any) -> None:
    """3.9, 3.3: second derivatives of exp and tanh."""
    x = leaf(tg, [0.5, -1.0])
    (g,) = grad(tg, x.exp().sum(), [x], create_graph=True)
    (h,) = grad(tg, g.sum(), [x])
    same(h, [math.exp(0.5), math.exp(-1.0)])
    (g,) = grad(tg, x.tanh().sum(), [x], create_graph=True)
    (h,) = grad(tg, g.sum(), [x])
    same(h, [-2 * math.tanh(v) * (1 - math.tanh(v) ** 2) for v in (0.5, -1.0)])


def case_second_log_div_sqrt(tg: Any) -> None:
    """3.9, 3.3: second derivatives of log, division and sqrt."""
    x = leaf(tg, [2.0, 4.0])
    for f, expected in (
        (lambda t: t.log(), [-0.25, -1 / 16]),
        (lambda t: 1 / t, [0.25, 1 / 32]),
        (lambda t: t.sqrt(), [-0.25 * 2**-1.5, -0.25 * 4**-1.5]),
    ):
        (g,) = grad(tg, f(x).sum(), [x], create_graph=True)
        (h,) = grad(tg, g.sum(), [x])
        same(h, expected)


def case_second_logsumexp_matmul(tg: Any) -> None:
    """3.9: Hessian-vector products through logsumexp and matmul."""
    x = leaf(tg, [[0.0, 0.0]])
    (g,) = grad(tg, x.logsumexp().sum(), [x], create_graph=True)
    (h,) = grad(tg, (g * tg.Tensor([[1, 0]])).sum(), [x])
    same(h, [[0.25, -0.25]])
    a = tg.Tensor([[1, 2], [3, 4]])
    v = leaf(tg, [[1], [1]])
    y = a.matmul(v)
    (g,) = grad(tg, (y * y).sum(), [v], create_graph=True)
    same(g, [[48], [68]])
    (h,) = grad(tg, (g * tg.Tensor([[1], [0]])).sum(), [v])
    same(h, [[20], [28]])


def case_second_shape_ops(tg: Any) -> None:
    """3.9: second derivatives through rows, concat, reshape, sum, mean and T."""
    x = leaf(tg, [[1, 2], [3, 4]])
    y = tg.concat([x[0:1], x.take([1, 1])]).T.reshape(6)
    f = (y * y).sum() + x[1].sum() * x[1].sum() + x.mean() * x.mean() * 16
    (g,) = grad(tg, f, [x], create_graph=True)
    same(g, [[2 + 20, 4 + 20], [12 + 14 + 20, 16 + 14 + 20]])
    (h,) = grad(tg, g[1:].sum(), [x])
    same(h, [[4, 4], [4 + 4 + 4, 4 + 4 + 4]])


def case_backward_accumulates_history(tg: Any) -> None:
    """3.9: adding to an existing x.grad under create_graph is recorded."""
    x = leaf(tg, [1, 2])
    x.grad = tg.Tensor([100, 100])
    (x * x * x).sum().backward(create_graph=True)
    same(x.grad, [103, 112])
    (x * x).sum().backward(create_graph=True)
    same(x.grad, [105, 116])
    total = x.grad
    (h,) = grad(tg, total.sum(), [x])
    same(h, [6 + 2, 12 + 2])
    x.grad = None


def case_history_dropped_without_create_graph(tg: Any) -> None:
    """3.9, 1.1: without create_graph an x.grad that is added to has no history afterwards."""
    x = leaf(tg, [1, 2])
    (x * x).sum().backward(create_graph=True)
    first = x.grad
    assert not first.is_leaf
    (x * 3).sum().backward()
    assert x.grad.is_leaf
    same(x.grad, [5, 7])
    same(first, [2, 4])
    (h,) = grad(tg, first.sum(), [x])
    same(h, [2, 2])


def case_create_graph_under_no_grad(tg: Any) -> None:
    """3.9: with create_graph recording is on during the call."""
    x = leaf(tg, [1, 2])
    s = (x * x * x).sum()
    with tg.no_grad():
        (g,) = grad(tg, s, [x], create_graph=True)
        assert not tg.is_recording()
    assert g.requires_grad
    (h,) = grad(tg, g.sum(), [x])
    same(h, [6, 12])


def case_hook_under_create_graph(tg: Any) -> None:
    """3.5, 3.9: a replacement computed in a hook is part of the history."""
    x = leaf(tg, [1, 2])
    handle = x.register_hook(lambda g: g * x)
    (g,) = grad(tg, (x * x).sum(), [x], create_graph=True)
    handle.remove()
    same(g, [2, 8])
    (h,) = grad(tg, g.sum(), [x])
    same(h, [4, 8])


def case_seed_with_history(tg: Any) -> None:
    """3.1, 3.9: the seed is the given tensor, so a gradient can be differentiated in it."""
    x = leaf(tg, [1, 2])
    v = leaf(tg, [3, 4])
    (g,) = grad(tg, x * x, [x], v, create_graph=True)
    same(g, [6, 16])
    gx, gv = grad(tg, g.sum(), [x, v])
    same(gx, [6, 8])
    same(gv, [2, 4])


def case_create_graph_cost_and_release(tg: Any) -> None:
    """9.2, 7.4: with create_graph rows include their input; dropping the gradient frees it."""
    n, w = 20, 10
    x = full(tg, (n, w), 1.0, True)
    base = live(tg)
    total = x[0].sum()
    for i in range(1, n):
        total = total + x[i].sum()
    with cost(tg) as c:
        (g,) = grad(tg, total, [x], create_graph=True)
    a = n * (w + n * w) + n * (1 + w) + (n - 1) * 3 + n * w + n * w + 2 * n
    bounded(c, a)
    same(g, [[1] * w] * n)
    del g, total
    held(tg, base, 0)


def case_history_in_grad_is_freed(tg: Any) -> None:
    """7.4, 7.5: an x.grad with history does not keep a graph alive once everything is dropped."""
    n = 300
    base = live(tg)
    x = full(tg, (n,), 1.0, True)
    s = (x * x * x).sum()
    s.backward(create_graph=True)
    same(x.grad, [3] * n)
    del x, s
    held(tg, base, 0)


def case_second_through_consumed(tg: Any) -> None:
    """3.7, 7.3: a gradient of exp leads back into exp's op; consumed, it raises."""
    x = leaf(tg, [1, 2])
    (g,) = grad(tg, x.exp().sum(), [x], create_graph=True, retain_graph=False)
    raises(tg.GradError, lambda: grad(tg, g.sum(), [x]))


# -------------------------------------------------------------------------------- 11 checkpoint


def _counting(fn: Callable[..., Any], calls: list, name: str = "") -> Callable[..., Any]:
    def wrapped(*args: Any) -> Any:
        calls.append(name)
        return fn(*args)

    return wrapped


def case_checkpoint_equals_direct(tg: Any) -> None:
    """6.1: values and gradients are those of calling fn directly."""

    def fn(a: Any, b: Any) -> Any:
        h = a.matmul(b).tanh()
        return h * h + h.logsumexp() + h[0:1] / 2 + h.take([1, 0]).exp() + tg.concat([h[:1], h[1:]]).T

    results = []
    for call in (fn, lambda a, b: tg.checkpoint(fn, a, b)):
        a, b = leaf(tg, [[0.5, -0.2], [0.1, 0.3]]), leaf(tg, [[1.0, 0.5], [-0.5, 0.25]])
        out = call(a, b)
        out.backward(tg.Tensor([[1, 2], [3, 4]]))
        results.append((out.tolist(), a.grad.tolist(), b.grad.tolist()))
    for direct, saved in zip(*results):
        same(saved, direct)


def case_checkpoint_call_counts(tg: Any) -> None:
    """6.1, 3.2: fn runs once in checkpoint and once in each call that uses the op."""
    calls: list = []
    x, w = leaf(tg, [1, 2]), leaf(tg, [1, 2])
    y = tg.checkpoint(_counting(lambda a: a * a, calls), x)
    assert len(calls) == 1
    s = (y + w).sum()
    grad(tg, s, [w], retain_graph=True)
    assert len(calls) == 1
    grad(tg, s, [x], retain_graph=True)
    assert len(calls) == 2
    s.backward()
    assert len(calls) == 3
    same(x.grad, [2, 4])
    raises(tg.GradError, lambda: s.backward())
    assert len(calls) == 3


def case_checkpoint_nested_counts(tg: Any) -> None:
    """6.1: an inner fn runs in each call of the outer fn and once more for its own contributions."""
    calls: list = []
    inner = _counting(lambda a: a * a, calls, "inner")
    middle = _counting(lambda a: tg.checkpoint(inner, a) * 2, calls, "middle")
    outer = _counting(lambda a: tg.checkpoint(middle, a) + 1, calls, "outer")
    x = leaf(tg, [1, 2])
    y = tg.checkpoint(outer, x)
    assert [calls.count(n) for n in ("outer", "middle", "inner")] == [1, 1, 1]
    calls.clear()
    y.sum().backward()
    assert [calls.count(n) for n in ("outer", "middle", "inner")] == [1, 2, 3], calls
    same(y, [3, 9])
    same(x.grad, [4, 8])


def case_checkpoint_captured(tg: Any) -> None:
    """6, 6.1: captured tensors, leaf or not and ancestors of args or their descendants, get gradients."""
    x, w = leaf(tg, [1, 2]), leaf(tg, [3, 4])
    h = x * 2
    k = h * w
    y = tg.checkpoint(lambda a: a * h + w * k, k)
    same(y, [2 * 6 + 3 * 6, 4 * 16 + 4 * 16])
    y.sum().backward()
    # y = 4 x^2 w + 2 x w^2
    same(x.grad, [8 * 1 * 3 + 2 * 9, 8 * 2 * 4 + 2 * 16])
    same(w.grad, [4 * 1 + 4 * 3, 4 * 4 + 4 * 2 * 4])


def case_checkpoint_argument_by_closure(tg: Any) -> None:
    """6.1: an argument fn also reaches by its closure gets both parts of the gradient."""
    x = leaf(tg, [1, 2])
    y = tg.checkpoint(lambda a: a * x, x)
    y.sum().backward()
    same(x.grad, [2, 4])
    z = tg.checkpoint(lambda a, b: a * b * b, x, x)
    (g,) = grad(tg, z.sum(), [x])
    same(g, [3, 12])


def case_checkpoint_hooks(tg: Any) -> None:
    """6.2, 3.4, 3.5: hooks of args and captured run once each, complete, in their turn."""
    seen: list = []
    x = leaf(tg, [1])
    c = leaf(tg, [2])
    y = tg.checkpoint(lambda a: a * c + a * c, x)
    z = y * x
    for name, t in (("x", x), ("c", c), ("y", y), ("z", z)):
        t.register_hook(lambda g, name=name: seen.append((name, g.item())))
    z.backward()
    assert seen == [("z", 1), ("y", 1), ("c", 2), ("x", 8)], seen
    same(x.grad, [8])


def case_checkpoint_replacement_into_fn(tg: Any) -> None:
    """6.2, 3.5: a replacement at the result is what the op passes on."""
    x = leaf(tg, [1, 2])
    y = tg.checkpoint(lambda a: a * 3, x)
    y.register_hook(lambda g: g * 10)
    y.sum().backward()
    same(x.grad, [30, 30])


def case_checkpoint_partial_inputs(tg: Any) -> None:
    """9.1, 3.2: grad() of one side calls only the hooks that are reached."""
    x, c = leaf(tg, [1, 2]), leaf(tg, [3, 4])
    seen: list = []
    x.register_hook(lambda g: seen.append("x"))
    c.register_hook(lambda g: seen.append("c"))
    y = tg.checkpoint(lambda a: a * c, x)
    (g,) = grad(tg, y.sum(), [x], retain_graph=True)
    same(g, [3, 4])
    assert seen == ["x"]
    seen.clear()
    (g,) = grad(tg, y.sum(), [c])
    same(g, [1, 2])
    assert seen == ["c"]


def case_checkpoint_args_saved(tg: Any) -> None:
    """6.3, 1.3, 7.3: all args are saved, so changing an argument later does not matter."""
    x = leaf(tg, [1, 2])
    k = tg.Tensor([5, 7])
    y = tg.checkpoint(lambda a, b: a * a * b, x, k)
    x.fill_(100)
    k.zero_()
    y.sum().backward()
    same(x.grad, [10, 28])


def case_checkpoint_recording_rules(tg: Any) -> None:
    """6, 2.2: the result is recorded only if recording is on and an arg or captured needs it."""
    c = leaf(tg, [2, 3])
    k = tg.Tensor([4, 5])
    calls: list = []
    y = tg.checkpoint(_counting(lambda a: a * c, calls), k)
    assert y.requires_grad and not y.is_leaf
    y.sum().backward()
    same(c.grad, [4, 5])
    assert len(calls) == 2
    z = tg.checkpoint(lambda a: a * 2, k)
    assert z.is_leaf and not z.requires_grad
    with tg.no_grad():
        u = tg.checkpoint(_counting(lambda a: a * c, calls), k)
    assert u.is_leaf and not u.requires_grad and len(calls) == 3
    same(u, [8, 15])


def case_checkpoint_second_order(tg: Any) -> None:
    """6.1: values and gradients to any order."""
    c = leaf(tg, [2, 3])
    x = leaf(tg, [1, 2])
    y = tg.checkpoint(lambda a: a * a * a * c, x)
    (g,) = grad(tg, y.sum(), [x], create_graph=True)
    same(g, [6, 36])
    hx, hc = grad(tg, g.sum(), [x, c], create_graph=True)
    same(hx, [12, 36])
    same(hc, [3, 12])
    (k,) = grad(tg, hx.sum(), [x])
    same(k, [12, 18])


def case_checkpoint_storage(tg: Any) -> None:
    """6.1, 7.3, 7.5: after checkpoint only the args and the result are held."""
    n = 500

    def fn(a: Any) -> Any:
        h = a
        for _ in range(20):
            h = h.tanh()
        return h

    base = live(tg)
    x = full(tg, (n,), 0.0, True)
    with cost(tg) as c:
        y = tg.checkpoint(fn, x)
    assert c.alloc <= 20 * (n + 8) + 8, c.alloc
    del x
    held(tg, base, 2 * n)
    s = y.sum()
    del y
    held(tg, base, n + 1)
    s.backward()
    held(tg, base, 1)


def case_checkpoint_first_call_saves_nothing(tg: Any) -> None:
    """7.6: while checkpoint calls fn, the ops in fn save nothing."""
    n = 500
    base = live(tg)
    seen: list = []

    def fn(a: Any) -> Any:
        h = a
        for _ in range(20):
            h = h.tanh()
        seen.append(live(tg) - base)
        return h

    x = full(tg, (n,), 0.0, True)
    tg.checkpoint(fn, x)
    assert seen[0] <= 2 * n + 64, seen


def case_checkpoint_release_after_call(tg: Any) -> None:
    """7.4: a consumed checkpoint lets go of its args and of what fn captured."""
    n = 500

    def times(c: Any) -> Callable[[Any], Any]:
        return lambda a: a * c

    base = live(tg)
    x, c = full(tg, (n,), 2.0, True), full(tg, (n,), 3.0, True)
    y = tg.checkpoint(times(c), x)
    s = y.sum()
    del x, c, y
    held(tg, base, 2 * n + 1)
    s.backward()
    held(tg, base, 1)


def case_checkpoint_in_place_after(tg: Any) -> None:
    """7.2, 7.3: the saved args, also constant ones, count until the op is consumed."""
    x, k = full(tg, (N,), 1.0, True), full(tg, (N,), 2.0)
    s = tg.checkpoint(lambda a, b: a + b, x, k).sum()
    _copies(tg, lambda: x.fill_(3))
    _copies(tg, lambda: k.fill_(4))
    s.backward()
    s2 = tg.checkpoint(lambda a, b: a + b, x, k).sum()
    s2.backward()
    _in_place(tg, lambda: x.fill_(5))
    _in_place(tg, lambda: k.fill_(6))


def case_checkpoint_cost(tg: Any) -> None:
    """9: for a checkpoint the size is that of all ops in fn, which count once more."""
    k = 20
    a, b = full(tg, (k, k), 1.0, True), full(tg, (k, k), 1.0, True)
    s = tg.checkpoint(lambda p, q: p.matmul(q).tanh(), a, b).sum()
    with cost(tg) as c:
        s.backward()
    cells = k * k
    inner = 3 * cells + 2 * cells
    bounded(c, 2 * inner + (1 + cells) + 3 * cells + 1, 2 * k * k * k)


def case_checkpoint_unused_inner_not_called(tg: Any) -> None:
    """3.2, 6.1: an inner checkpoint that leads to no input of grad() passes nothing on."""
    calls: list = []
    c, d = leaf(tg, [2, 3]), leaf(tg, [4, 5])
    first = _counting(lambda a: a * c, calls, "first")
    second = _counting(lambda a: a * d, calls, "second")
    outer = _counting(lambda a: tg.checkpoint(first, a) + tg.checkpoint(second, a), calls, "outer")
    k = tg.Tensor([1, 1])
    y = tg.checkpoint(outer, k)
    calls.clear()
    (g,) = grad(tg, y.sum(), [d])
    same(g, [1, 1])
    assert [calls.count(name) for name in ("outer", "first", "second")] == [1, 1, 2], calls


# -------------------------------------------------------------------------------- 12 optimizers


def case_sgd_plain_and_decay(tg: Any) -> None:
    """4.1: p -= lr * (grad + wd * p); no momentum, no state."""
    p, q = leaf(tg, [1, 2]), leaf(tg, [4])
    p.grad = tg.Tensor([1, -1])
    opt = tg.SGD([p, q], 0.5, weight_decay=1.0)
    opt.step()
    same(p, [1 - 0.5 * 2, 2 - 0.5 * 1])
    same(q, [4])
    same(p.grad, [1, -1])
    assert p.is_leaf and p.requires_grad
    sd = opt.state_dict()
    assert sd["lr"] == 0.5 and sd["state"] == [{}, {}], sd


def case_sgd_momentum(tg: Any) -> None:
    """4.1: v = d first, then momentum*v + d; nesterov uses d + momentum*v."""
    for nesterov in (False, True):
        p = leaf(tg, [10.0])
        opt = tg.SGD([p], 1.0, momentum=0.5, nesterov=nesterov)
        value, v = 10.0, None
        for d in (2.0, 4.0, -1.0):
            p.grad = tg.Tensor([d])
            opt.step()
            v = d if v is None else 0.5 * v + d
            value -= (d + 0.5 * v) if nesterov else v
            same(p, [value])
            same(opt.state_dict()["state"][0]["v"], [v])


def case_adam_formulas(tg: Any) -> None:
    """4.1: the Adam update with weight decay, t counted per parameter."""
    p = leaf(tg, [1.0, -2.0])
    opt = tg.Adam([p], lr=0.1, betas=(0.8, 0.9), eps=1e-6, weight_decay=0.5)
    value, m, v = [1.0, -2.0], [0.0, 0.0], [0.0, 0.0]
    for t, g in enumerate(([1.0, 3.0], [-2.0, 0.5], [0.0, 1.0]), 1):
        p.grad = tg.Tensor(g)
        opt.step()
        for i in range(2):
            d = g[i] + 0.5 * value[i]
            m[i] = 0.8 * m[i] + 0.2 * d
            v[i] = 0.9 * v[i] + 0.1 * d * d
            value[i] -= 0.1 * (m[i] / (1 - 0.8**t)) / (math.sqrt(v[i] / (1 - 0.9**t)) + 1e-6)
        same(p, value)
    state = opt.state_dict()["state"][0]
    assert state["t"] == 3
    same(state["m"], m)
    same(state["v"], v)


def case_adam_skips_without_grad(tg: Any) -> None:
    """4.1, 4.2: a step without grad does not count and creates no state."""
    p, q = leaf(tg, [1.0]), leaf(tg, [1.0])
    opt = tg.Adam([p, q], lr=1.0)
    p.grad = tg.Tensor([1.0])
    opt.step()
    opt.step()
    assert opt.state_dict()["state"][1] == {}
    q.grad = tg.Tensor([1.0])
    p.grad = None
    opt.step()
    state = opt.state_dict()["state"]
    assert state[0]["t"] == 2 and state[1]["t"] == 1
    same(q, [1 - 1 / (1 + 1e-8)])


def case_lr_and_duplicates(tg: Any) -> None:
    """4: lr can change between steps; a tensor listed twice counts once."""
    p, q = leaf(tg, [8.0]), leaf(tg, [8.0])
    p.grad = q.grad = tg.Tensor([1.0])
    opt = tg.SGD([p, q, p], 1.0, momentum=1.0)
    opt.step()
    same(p, [7])
    opt.lr = 0.5
    assert opt.state_dict()["lr"] == 0.5 and len(opt.state_dict()["state"]) == 2
    opt.step()
    same(p, [6])
    same(q, [6])


def case_step_uses_current_values(tg: Any) -> None:
    """4.1, 1.3: a step records nothing and earlier ops keep the values they were recorded with."""
    p = leaf(tg, [2.0, 3.0])
    s = (p * p).sum()
    p.grad = p
    tg.SGD([p], 1.0).step()
    same(p, [0, 0])
    same(p.grad, [2, 3])
    assert p.is_leaf
    p.grad = None
    s.backward()
    same(p.grad, [4, 6])


def _params(tg: Any, sizes: tuple[int, ...]) -> list:
    ps = []
    for n in sizes:
        p = full(tg, (n,), 1.0, True)
        p.grad = full(tg, (n,), 1.0)
        ps.append(p)
    return ps


def case_step_storage_and_work(tg: Any) -> None:
    """10, 7.2: at most 16P+64 work, 2L+64 temporary cells; only new states stay."""
    sizes = (1000, 500, 500, 500)
    total, largest = sum(sizes), max(sizes)
    for make, states in (
        (lambda ps: tg.SGD(ps, 0.1, weight_decay=0.5), 0),
        (lambda ps: tg.SGD(ps, 0.1, momentum=0.5, nesterov=True, weight_decay=0.5), 1),
        (lambda ps: tg.Adam(ps, weight_decay=0.5), 2),
    ):
        ps = _params(tg, sizes)
        opt = make(ps)
        for first in (True, False, False):
            new = states * total if first else 0
            with cost(tg) as c:
                opt.step()
            assert c.work <= 16 * total + 64, c.work
            assert c.peak <= 2 * largest + 64 + new, c.peak
            assert c.live <= 64 + new, c.live


def case_step_copies_shared(tg: Any) -> None:
    """7.2, 10: a parameter or state held elsewhere gets one new value; the holder keeps the old."""
    ps = _params(tg, (N,))
    opt = tg.SGD(ps, 1.0, momentum=0.5)
    opt.step()
    weights = ps[0].detach()
    with cost(tg) as c:
        snapshot = opt.state_dict()
    free(c)
    with cost(tg) as c:
        opt.step()
    assert c.live <= 2 * N + 64, c.live
    if real(tg):
        assert c.live >= 2 * N - 64, c.live
    same(weights, [0] * N)
    same(snapshot["state"][0]["v"], [1] * N)
    same(ps[0], [-1.5] * N)
    del weights, snapshot
    with cost(tg) as c:
        opt.step()
    assert c.live <= 64 and c.peak <= 2 * N + 64, (c.live, c.peak)


def case_state_round_trip(tg: Any) -> None:
    """4.2, 7.1: state_dict and load_state_dict are free and restore lr, t, m and v."""
    p = leaf(tg, [1.0, 2.0])
    p.grad = tg.Tensor([1.0, -1.0])
    opt = tg.Adam([p], lr=0.5)
    opt.step()
    start = p.detach()
    with cost(tg) as c:
        saved = opt.state_dict()
    free(c)
    opt.step()
    after = p.tolist()
    opt.lr = 9.0
    opt.step()
    p.assign_(start)
    with cost(tg) as c:
        opt.load_state_dict(saved)
    free(c)
    assert opt.lr == 0.5 and saved["state"][0]["t"] == 1
    opt.step()
    same(p, after)


def case_zero_grad_and_state_release(tg: Any) -> None:
    """4.2, 7.1, 7.5: zero_grad is free and sets None; optimizer states end with the optimizer."""
    n = 500
    base = live(tg)
    ps = _params(tg, (n, n))
    opt = tg.Adam(ps)
    opt.step()
    held(tg, base, 8 * n)
    with cost(tg) as c:
        opt.zero_grad()
    free(c)
    assert ps[0].grad is None and ps[1].grad is None
    held(tg, base, 6 * n)
    del opt
    held(tg, base, 2 * n)


def case_clip(tg: Any) -> None:
    """4.3, 10: the norm over all grads, scaled only above max_norm; at most 4P+64 work."""
    p, q, r = leaf(tg, [0, 0]), leaf(tg, [0]), leaf(tg, [1])
    p.grad = tg.Tensor([2, 3])
    q.grad = tg.Tensor([6])
    assert tg.clip_grad_norm_([p, q, r, p], 7.0) == 7.0
    same(p.grad, [2, 3])
    assert tg.clip_grad_norm_([p, q, r, p], 3.5) == 7.0
    same(p.grad, [1, 1.5])
    same(q.grad, [3])
    assert r.grad is None
    ps = _params(tg, (400, 500))
    with cost(tg) as c:
        norm = tg.clip_grad_norm_(ps, 1.0)
    same([norm], [30.0])
    assert c.work <= 4 * 900 + 64 and c.alloc <= 64, (c.work, c.alloc)


def case_clip_shared_grads(tg: Any) -> None:
    """1.1, 4.3, 7.2: grads that share a value are each scaled once; the source is untouched."""
    n = 500
    g = full(tg, (n,), 1.0)
    p, q = full(tg, (n,), 0.0, True), full(tg, (n,), 0.0, True)
    p.grad = g
    q.grad = g
    norm = math.sqrt(2 * n)
    same([tg.clip_grad_norm_([p, q], norm / 2)], [norm])
    same(p.grad, [0.5] * n)
    same(q.grad, [0.5] * n)
    same(g, [1] * n)


def case_clip_drops_history(tg: Any) -> None:
    """4.3, 3.9: clip records nothing; a grad it changes has no history."""
    x = leaf(tg, [3.0, 4.0])
    (x * x).sum().backward(create_graph=True)
    tg.clip_grad_norm_([x], 1.0)
    assert x.grad.is_leaf
    same(x.grad, [0.6, 0.8])
    x.grad = None


# ---------------------------------------------------------------------------- 13 depth and width


def _chain(tg: Any, length: int) -> tuple[Any, Any]:
    x = leaf(tg, [1.0])
    y = x
    for _ in range(length):
        y = y + 1
    return x, y


def case_deep_chain(tg: Any) -> None:
    """5: 20000 ops can be recorded, differentiated and dropped."""
    x, y = _chain(tg, 20000)
    y.backward()
    same(x.grad, [1])
    x, y = _chain(tg, 20000)
    (g,) = grad(tg, y, x, retain_graph=True)
    same(g, [1])
    del y
    x, y = _chain(tg, 100000)
    del x, y


def case_deep_drop_frees(tg: Any) -> None:
    """5, 7.4: a deep graph is freed without recursion and without the collector."""
    base = live(tg)
    x = full(tg, (10,), 0.0, True)
    y = x
    for _ in range(30000):
        y = y.tanh()
    del y
    held(tg, base, 10)


def case_wide_fan_out(tg: Any) -> None:
    """5: a tensor used many times."""
    x = leaf(tg, [1.0])
    total = x * 1
    for _ in range(5000):
        total = total + x
    total.backward()
    same(x.grad, [5001])
    many = tg.concat([x] * 5000)
    (g,) = grad(tg, many.sum(), x)
    same(g, [5000])


def case_deep_second_order(tg: Any) -> None:
    """5, 3.9: second derivatives of a long chain."""
    x = leaf(tg, [1.0])
    y = x
    for _ in range(3000):
        y = y * 1.0
    (g,) = grad(tg, (y * y).sum(), x, create_graph=True)
    (h,) = grad(tg, g.sum(), x)
    same(h, [2])
    del g, h, y


def case_deep_inside_checkpoint(tg: Any) -> None:
    """5, 6: a checkpoint over a long chain."""

    def fn(a: Any) -> Any:
        for _ in range(20000):
            a = a + 1
        return a

    x = leaf(tg, [1.0])
    tg.checkpoint(fn, x).backward()
    same(x.grad, [1])


def _scales(tg: Any, build: Callable[[int], Callable[[], Any]], size: int) -> None:
    """9.4: four times the ops take less than nine times as long (linear is four) in one of three attempts."""
    seen = []
    for _ in range(3):
        best = []
        for n in (size, 4 * size):
            times = []
            for _ in range(3):
                run = build(n)
                start = time.process_time()
                run()
                times.append(time.process_time() - start)
                del run
            best.append(min(times))
        if best[1] < 9 * best[0] + 0.01 or not real(tg):  # the model is not meant to be fast
            return
        seen.append(f"{best[0]:.4f}s for {size}, {best[1]:.4f}s for {4 * size}")
    raise AssertionError("; ".join(seen))


def case_time_chain(tg: Any) -> None:
    """9.4: backward over a chain is linear."""

    def build(n: int) -> Callable[[], Any]:
        x, y = _chain(tg, n)
        return lambda: y.backward()

    _scales(tg, build, 3000)


def case_time_fan_out(tg: Any) -> None:
    """9.4: many uses of one tensor and many hooks on the way are linear."""

    def build(n: int) -> Callable[[], Any]:
        x = leaf(tg, [1.0])
        total = x * 1
        for _ in range(n):
            total = total + x * 1
            total.register_hook(lambda g: None)
        return lambda: total.backward()

    _scales(tg, build, 1500)


def case_time_many_inputs(tg: Any) -> None:
    """9.4: many inputs and outputs of one call, and an op with many inputs."""

    def build(n: int) -> Callable[[], Any]:
        xs = [leaf(tg, [1.0]) for _ in range(n)]
        whole = tg.concat(xs)
        outputs = [x * 2 for x in xs] + [whole.sum()]
        return lambda: grad(tg, outputs, xs)

    _scales(tg, build, 1500)


def case_time_rows(tg: Any) -> None:
    """9.4: a row by row loop is linear in the number of ops."""

    def build(n: int) -> Callable[[], Any]:
        x = full(tg, (n, 2), 1.0, True)
        total = x[0].sum()
        for i in range(1, n):
            total = total + x[i].sum()
        return lambda: total.backward()

    _scales(tg, build, 1000)


# ---------------------------------------------------------------------------- 14 random programs


def _programs(tg: Any, seeds: range, length: int, extra: tuple[str, ...] = (), features: Any = None) -> None:
    wanted = sorted((programs.FEATURES if features is None else set(features)) | set(extra))
    shift = 100_000 * int(os.environ.get("HIDDEN_SEED", "0"))
    for seed in range(seeds.start + shift, seeds.stop + shift):
        program = programs.generate(seed, length, wanted)
        try:
            programs.check_program(tg, program, "both" if real(tg) else "behaviour")
        except AssertionError as error:
            raise AssertionError(f"seed {seed}, length {length}, features {wanted}: {error}") from None


def case_random_graphs(tg: Any) -> None:
    """1-3, 7-9: ops and calls only."""
    _programs(tg, range(1000, 1004), 40, features=())


def case_random_in_place(tg: Any) -> None:
    """1, 7.2: in-place changes and aliases."""
    _programs(tg, range(2000, 2005), 40, features=("inplace",))


def case_random_hooks(tg: Any) -> None:
    """3.5, 3.8: hooks, also failing ones."""
    _programs(tg, range(3000, 3005), 40, features=("hooks", "inplace"))


def case_random_checkpoints(tg: Any) -> None:
    """6, 7.6: checkpoints."""
    _programs(tg, range(4000, 4005), 40, features=("ckpt", "hooks"))


def case_random_higher_order(tg: Any) -> None:
    """3.9: second order."""
    _programs(tg, range(5000, 5005), 35, features=("second", "ckpt"))


def case_random_optimizers(tg: Any) -> None:
    """4, 10: optimizers, clip and state dicts."""
    _programs(tg, range(6000, 6004), 40, features=("optim", "inplace"))


def case_random_everything_a(tg: Any) -> None:
    """1-10: all of the contract on integer values."""
    _programs(tg, range(7000, 7002), 70)


def case_random_everything_b(tg: Any) -> None:
    """1-10: all of the contract, with inexact ops."""
    _programs(tg, range(8000, 8002), 60, extra=("inexact",))


GROUPS: dict[str, list[Callable[[Any], None]]] = {}


def _register() -> None:
    names = [
        "shared_subgraphs",
        "only_used_ops",
        "handling_order_and_hooks",
        "consume_and_failure",
        "values_are_independent",
        "in_place_storage",
        "what_ops_save",
        "release_during_call",
        "rows_and_slices",
        "higher_order",
        "checkpoint",
        "optimizers",
        "depth_and_width",
        "random_programs",
    ]
    firsts = [
        case_diamond_values,
        case_unused_branch_not_computed,
        case_order_last_created_first,
        case_second_backward,
        case_detach_independent,
        case_sole_holder,
        case_saves_mul_div,
        case_release_step_by_step,
        case_rows_in_a_loop,
        case_cubic_three_orders,
        case_checkpoint_equals_direct,
        case_sgd_plain_and_decay,
        case_deep_chain,
        case_random_graphs,
    ]
    cases = [v for k, v in globals().items() if k.startswith("case_")]  # in definition order
    starts = [cases.index(f) for f in firsts] + [len(cases)]
    for name, start, end in zip(names, starts, starts[1:]):
        GROUPS[name] = cases[start:end]


_register()


def run_case(tg: Any, case: Callable[[Any], None]) -> None:
    """One case with the collector off, as 7.5 demands."""
    gc.collect()
    gc.disable()
    try:
        case(tg)
    finally:
        gc.enable()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", help="directory that contains the tapegrad package (default: model)")
    parser.add_argument("--group", default="", help="run only groups whose name contains this")
    parser.add_argument("--case", default="", help="run only cases whose name contains this")
    parser.add_argument("--trace", action="store_true", help="print tracebacks of failures")
    args = parser.parse_args()
    tg: Any = model
    if args.package:
        sys.path.insert(0, args.package)
        tg = importlib.import_module("tapegrad")
        importlib.import_module("tapegrad.device")
    total, failed = 0, []
    for group, cases in GROUPS.items():
        if args.group not in group:
            continue
        for case in cases:
            if args.case not in case.__name__:
                continue
            total += 1
            start = time.perf_counter()
            try:
                run_case(tg, case)
            except BaseException as error:  # RecursionError and friends included
                if isinstance(error, KeyboardInterrupt):
                    raise
                failed.append(case.__name__)
                print(f"FAIL [{group}] {case.__name__}: {type(error).__name__}: {str(error)[:300]}")
                if args.trace:
                    traceback.print_exc()
            took = time.perf_counter() - start
            if took > 0.3 and group != "depth_and_width":
                print(f"slow [{group}] {case.__name__}: {took:.2f}s")
    print(f"{total} cases, {len(failed)} failed")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
