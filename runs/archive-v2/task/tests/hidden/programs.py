"""Random programs for tapegrad: a generator, one executor for model and implementation, and checks.

A program is a list of JSON-able instructions (opcode first, then operands; tensors are named).
The same :class:`Runner` drives the model and the implementation; after every instruction it records
the exception type, the values of all tensors and grads it holds, the hook log and the number of
checkpoint function calls. ``measure=True`` additionally checks the limits of Part II of the contract
against the figures the model computes for the same program.

    python programs.py --package PATH_WITH_TAPEGRAD --seeds 0:200 [--mode behaviour|cost|both]
"""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import math
import random
import sys
from collections.abc import Sequence
from typing import Any

import model

MODES = ("behaviour", "cost", "both")
FEATURES = frozenset({"hooks", "inplace", "ckpt", "second", "optim"})  # "inexact" is opt-in
ZERO_COST_OPS = ("reshape", "clone", "detach")
SLACK = 64


class HookFailure(Exception):
    pass


class CostError(AssertionError):
    pass


def flat(value: Any) -> list[float]:
    if isinstance(value, float):
        return [value]
    return [x for part in value for x in flat(part)]


def _refs(body: Sequence[Sequence[Any]]) -> list[str]:
    """The names of program tensors that a checkpoint body refers to, nested bodies included."""
    names: list[str] = []
    for _, opname, args, kw in body:
        names += [a for a in args if isinstance(a, str) and a[0] not in "$%^"]
        if opname == "ckpt":
            names += _refs(kw["body"])
    return list(dict.fromkeys(names))


class Probe:
    """Observes the framework calls of a runner; this one does nothing."""

    def begin(self, k: int, instr: Sequence[Any], runner: Runner) -> None: ...
    def call_begin(self) -> None: ...
    def call_done(self, retain: bool | None, create_graph: bool) -> None: ...
    def end(self, runner: Runner, failed: bool) -> None: ...
    def hook_enter(self) -> None: ...
    def hook_leave(self) -> None: ...


class Runner:
    def __init__(self, tg: Any, probe: Probe | None = None) -> None:
        self.tg = tg
        self.probe = probe or Probe()
        self.env: dict[str, Any] = {}
        self.derived: set[str] = set()  # gradients: their requires_grad is not observed
        self.opts: dict[str, Any] = {}
        self.params: dict[str, list[Any]] = {}
        self.dicts: dict[str, dict[str, Any]] = {}
        self.handles: dict[int, tuple[str, Any]] = {}
        self.hooklog: list[Any] = []
        self.fncalls = 0
        self.muted = False  # during the second differentiation of "second"
        self.in_cg = False

    def roots(self) -> list[Any]:
        """Every tensor the program can still reach."""
        out = list(self.env.values())
        for sd in self.dicts.values():
            out += [v for entry in sd["state"] for v in entry.values() if isinstance(v, self.tg.Tensor)]
        for params in self.params.values():
            out += params
        return out

    def close(self) -> None:
        self.env.clear()
        self.opts.clear()
        self.params.clear()
        self.dicts.clear()
        self.handles.clear()

    # ----------------------------------------------------------------------------------- execution

    def step(self, k: int, instr: Sequence[Any], observe: bool = True) -> dict[str, Any]:
        self.hooklog = []
        self.fncalls = 0
        exc = None
        ret = None
        self.probe.begin(k, instr, self)
        try:
            ret = getattr(self, "do_" + instr[0])(*instr[1:])
        except HookFailure:
            exc = "HookFailure"
        except self.tg.GradError:
            exc = "GradError"
        except (ValueError, TypeError, IndexError) as error:
            exc = type(error).__name__
        self.muted = self.in_cg = False
        self.probe.end(self, exc is not None)
        if not observe:
            return {"exc": exc}
        return {
            "exc": exc,
            "ret": ret,
            "tensors": self.observe(),
            "hooks": self.hooklog,
            # how often fn ran before a failure is not specified
            "fncalls": None if exc or instr[0] in ("second", "cg_backward") else self.fncalls,
        }

    def observe(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name, t in self.env.items():
            entry: list[Any] = [list(t.shape), flat(t.tolist())]
            if name not in self.derived:
                entry += [t.requires_grad, t.is_leaf]
            if t.requires_grad:
                g = t.grad
                entry.append(None if g is None else [list(g.shape), flat(g.tolist())])
            out[name] = entry
        for name, sd in self.dicts.items():
            entries = [
                {k: flat(v.tolist()) if isinstance(v, self.tg.Tensor) else v for k, v in entry.items()}
                for entry in sd["state"]
            ]
            out["sd:" + name] = [sd["lr"], entries]
        return out

    def do_new(self, name: str, data: Any, requires_grad: bool) -> None:
        self.env[name] = self.tg.Tensor(data, requires_grad=requires_grad)

    def prim(self, opname: str, vals: list[Any], kw: dict[str, Any]) -> Any:
        a = vals[0]
        if opname == "add":
            return a + vals[1]
        if opname == "sub":
            return a - vals[1]
        if opname == "mul":
            return a * vals[1]
        if opname == "div":
            return a / vals[1]
        if opname == "neg":
            return -a
        if opname in ("exp", "log", "sqrt", "tanh", "relu", "clone", "detach", "logsumexp"):
            return getattr(a, opname)()
        if opname == "matmul":
            return a.matmul(vals[1], transpose_a=kw["ta"], transpose_b=kw["tb"])
        if opname == "T":
            return a.T
        if opname == "reshape":
            return a.reshape(tuple(kw["shape"]))
        if opname in ("sum", "mean"):
            return getattr(a, opname)(axis=kw.get("axis"), keepdims=kw.get("keepdims", False))
        if opname == "index":
            return a[kw["i"]]
        if opname == "slice":
            return a[kw["start"] : kw["stop"]]
        if opname == "take":
            return a.take(kw["rows"])
        if opname == "concat":
            return self.tg.concat(vals)
        raise AssertionError(opname)

    def do_op(self, name: str, opname: str, args: list[Any], kw: dict[str, Any]) -> None:
        vals = [self.env[a] if isinstance(a, str) else a["n"] for a in args]
        self.env[name] = self.prim(opname, vals, kw)

    def do_drop(self, name: str) -> None:
        self.env.pop(name, None)
        self.derived.discard(name)
        for hid in [h for h, (n, _) in self.handles.items() if n == name]:
            del self.handles[hid]  # not remove(): the hook stays as long as the tensor

    def do_inplace(self, name: str, method: str, other: Any, alpha: float) -> None:
        t = self.env[name]
        if method == "zero_":
            t.zero_()
        elif method == "fill_":
            t.fill_(other["n"])
        else:
            value = self.env[other] if isinstance(other, str) else other["n"]
            if method == "add_":
                t.add_(value, alpha=alpha)
            else:
                getattr(t, method)(value)

    def do_retain_grad(self, name: str) -> None:
        self.env[name].retain_grad()

    def do_hook(self, name: str, hid: int, spec: list[Any]) -> None:
        def hook(g: Any) -> Any:
            self.probe.hook_enter()
            try:
                return self.hook_body(hid, spec, g)
            finally:
                self.probe.hook_leave()

        handle = self.env[name].register_hook(hook)
        self.handles[hid] = (name, handle)

    def hook_body(self, hid: int, spec: list[Any], g: Any) -> Any:
        if self.muted:
            return None
        self.hooklog.append([hid, list(g.shape), flat(g.tolist()), self.tg.is_recording()])
        kind = spec[0]
        if kind == "scale":
            return g * spec[1]
        if kind == "shift":
            return g + spec[1]
        if kind == "raise":
            raise HookFailure
        if kind == "badtype":
            return 1.5
        if kind == "badshape":
            return self.tg.Tensor([0.0] * (g.size + 1))
        if kind == "keep" and not self.in_cg:
            self.env[spec[1]] = g
            self.derived.add(spec[1])
        if kind == "mutate" and not self.in_cg:
            g.mul_(spec[1])
        if kind == "mutate_return":
            if self.in_cg:
                return g * spec[1]
            return g.mul_(spec[1])
        if kind == "saved":
            saved = self.env.get(spec[1])
            if saved is not None and saved.shape == g.shape:
                return saved
        return None

    def do_unhook(self, hid: int) -> None:
        if hid in self.handles:
            self.handles.pop(hid)[1].remove()

    def do_backward(self, name: str, seed: str | None, retain: bool | None, create_graph: bool) -> None:
        gradient = None if seed is None else self.env[seed]
        self.in_cg = create_graph
        try:
            self.env[name].backward(gradient, retain_graph=retain, create_graph=create_graph)
        finally:
            self.probe.call_done(retain, create_graph)

    def do_grad(
        self,
        outputs: list[str],
        inputs: list[str],
        seeds: list[str] | None,
        retain: bool | None,
        allow_unused: bool,
        results: list[str],
    ) -> list[bool]:
        try:
            grads = self.tg.grad(
                [self.env[n] for n in outputs],
                [self.env[n] for n in inputs],
                None if seeds is None else [self.env[n] for n in seeds],
                retain_graph=retain,
                allow_unused=allow_unused,
            )
        finally:
            self.probe.call_done(retain, False)
        for name, g in zip(results, grads):
            if g is not None:
                self.env[name] = g
                self.derived.add(name)
        return [g is None for g in grads]

    def do_get_grad(self, name: str, new: str) -> bool:
        g = self.env[name].grad
        if g is not None:
            self.env[new] = g
            self.derived.add(new)
        return g is None

    def do_set_grad(self, name: str, source: str | None) -> None:
        self.env[name].grad = None if source is None else self.env[source]

    def do_second(self, output: str, x: str) -> Any:
        """Two orders of differentiation that consume nothing and keep nothing."""
        total = self.env[output].sum()
        self.in_cg = True
        self.probe.call_begin()  # the sum above is not part of the call
        try:
            (g,) = self.tg.grad(
                [total], [self.env[x]], retain_graph=True, create_graph=True, allow_unused=True
            )
        finally:
            self.probe.call_done(True, True)
        self.in_cg = False
        zeros = [0.0] * self.env[x].size
        if g is None:
            return [zeros, zeros]
        first = flat(g.tolist())
        second = zeros
        self.muted = True
        if g.requires_grad:
            square = (g * g).sum()
            if square.requires_grad:
                (h,) = self.tg.grad([square], [self.env[x]], retain_graph=True, allow_unused=True)
                if h is not None:
                    second = flat(h.tolist())
        return [first, second]

    def do_cg_backward(self, output: str, probe: str) -> Any:
        """backward(create_graph=True), differentiate one grad again, then forget every history."""
        total = self.env[output].sum()
        self.in_cg = True
        self.probe.call_begin()
        try:
            total.backward(create_graph=True)
        finally:
            self.probe.call_done(None, True)
        self.muted = True
        x = self.env[probe]
        second = [0.0] * x.size
        g = x.grad
        if g is not None and g.requires_grad:
            (h,) = self.tg.grad([g.sum()], [x], retain_graph=True, allow_unused=True)
            if h is not None:
                second = flat(h.tolist())
        g = None
        for t in self.env.values():
            if t.requires_grad and t.grad is not None:
                t.grad = t.grad
        return second

    def build(self, body: list[Any], captured: dict[str, Any], outer: dict[str, Any]) -> Any:
        def fn(*xs: Any) -> Any:
            self.fncalls += 1
            scope = dict(outer)
            scope.update({f"${i}": x for i, x in enumerate(xs)})
            for local, opname, args, kw in body:
                vals = []
                for a in args:
                    if not isinstance(a, str):
                        vals.append(a["n"])
                    elif a[0] in "$%":
                        vals.append(scope[a])
                    elif a[0] == "^":
                        vals.append(scope[a])
                    else:
                        vals.append(captured[a])
                if opname == "ckpt":
                    # what the inner body may see of this one, under "^"
                    up = {"^" + key: value for key, value in scope.items() if key[0] in "$%"}
                    scope[local] = self.tg.checkpoint(self.build(kw["body"], captured, up), *vals)
                else:
                    scope[local] = self.prim(opname, vals, kw)
            return scope[body[-1][0]]

        return fn

    def do_ckpt(self, name: str, body: list[Any], args: list[str]) -> None:
        captured = {n: self.env[n] for n in _refs(body)}
        self.env[name] = self.tg.checkpoint(self.build(body, captured, {}), *[self.env[a] for a in args])

    def do_optim(self, name: str, kind: str, params: list[str], kw: dict[str, Any]) -> None:
        tensors = [self.env[p] for p in params]
        kw = dict(kw)
        if "betas" in kw:
            kw["betas"] = tuple(kw["betas"])
        self.opts[name] = getattr(self.tg, kind)(tensors, **kw)
        self.params[name] = list(dict.fromkeys(tensors))

    def do_step(self, name: str) -> None:
        self.opts[name].step()

    def do_zero_grad(self, name: str) -> None:
        self.opts[name].zero_grad()

    def do_set_lr(self, name: str, lr: float) -> None:
        self.opts[name].lr = lr

    def do_state_dict(self, name: str, sd: str) -> None:
        self.dicts[sd] = self.opts[name].state_dict()

    def do_load(self, name: str, sd: str) -> None:
        self.opts[name].load_state_dict(self.dicts[sd])

    def do_sd_mutate(self, sd: str, i: int, key: str, factor: float) -> None:
        entry = self.dicts[sd]["state"][i]
        if key in entry:
            entry[key].mul_(factor)

    def do_drop_sd(self, sd: str) -> None:
        self.dicts.pop(sd, None)

    def do_clip(self, params: list[str], max_norm: float) -> float:
        return float(self.tg.clip_grad_norm_([self.env[p] for p in params], max_norm))


# --------------------------------------------------------------------------------------- model side


class ModelProbe(Probe):
    """Collects, per instruction, the limits the contract puts on it."""

    def __init__(self) -> None:
        self.bounds: list[dict[str, Any]] = []

    def begin(self, k: int, instr: Sequence[Any], runner: Runner) -> None:
        now: dict[str, Any] = {}
        self.bounds.append(now)
        model.last_call = None
        op = instr[0]
        if op == "inplace" and instr[1] in runner.env:
            t = runner.env[instr[1]]
            if model.live_limit()[1]:
                must, may = model.sharing(t._val, ("tensor", t._serial))
                now["inplace"] = (must, may, t.size, instr[2])
        elif op == "step":
            runner.opts[instr[1]].last_step = {}
        elif op == "clip":
            model.last_clip = {}

    def call_done(self, retain: bool | None, create_graph: bool) -> None:
        stats = model.last_call
        now = self.bounds[-1]
        if stats is not None and stats.started and "call" not in now:
            now["call"] = {
                "A": stats.A,
                "M": stats.M,
                "peak": stats.peak if stats.measurable and not create_graph and not retain else None,
                "hooks": stats.hook_bounds if stats.measurable and not create_graph and not retain else [],
            }

    def end(self, runner: Runner, failed: bool) -> None:
        now = self.bounds[-1]
        held, measurable = model.live_limit()
        now["live"] = held if measurable else None
        now["measurable"] = measurable


def run_on_model(program: Sequence[Any]) -> list[dict[str, Any]]:
    """Observations of the model, in the same form as :func:`run_on` gives them."""
    return model_run(program)[0]


def model_run(program: Sequence[Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Observations of the model, and the limits of Part II for every instruction."""
    probe = ModelProbe()
    runner = Runner(model, probe)
    tracker = model.Tracker(runner.roots, lambda: list(runner.opts.values()))
    previous = model.tracker
    model.tracker = tracker
    records = []
    try:
        for k, instr in enumerate(program):
            records.append(runner.step(k, instr))
            _model_extras(runner, instr, records[-1], probe.bounds[-1])
    finally:
        model.tracker = previous
        runner.close()
    return records, probe.bounds


def _model_extras(runner: Runner, instr: Sequence[Any], record: dict, now: dict) -> None:
    op = instr[0]
    if op == "op":
        size = runner.env[instr[1]].size if record["exc"] is None else 0
        now["op"] = (instr[2], 0 if instr[2] in ZERO_COST_OPS else size + 8)
    elif op == "ckpt" and record["exc"] is None:
        now["op"] = ("checkpoint", model.last_checkpoint_alloc)
    elif op == "step" and record["exc"] is None:
        now["step"] = runner.opts[instr[1]].last_step
    elif op == "clip" and record["exc"] is None:
        now["clip"] = model.last_clip


# --------------------------------------------------------------------------------------- measurement


class MeterProbe(Probe):
    """Checks the limits against tapegrad.device.meter."""

    def __init__(self, meter: Any, bounds: list[dict[str, Any]]) -> None:
        self.meter = meter
        self.bounds = bounds
        self.base = meter.live

    def fail(self, clause: str, what: str) -> None:
        raise CostError(f"instruction {self.k} {self.instr}: {clause}: {what}")

    def begin(self, k: int, instr: Sequence[Any], runner: Runner) -> None:
        self.k = k
        self.instr = instr
        self.now = self.bounds[k]
        self.meter.reset()
        self.before = self.meter.live
        self.hook_work = 0
        self.hook_alloc = 0
        self.hooks_seen = 0
        self.in_first_call = True

    def hook_enter(self) -> None:
        self.saved = (self.meter.work, self.meter.allocated, self.meter.peak)
        call = self.now.get("call")
        if self.in_first_call and call and self.hooks_seen < len(call["hooks"]):
            limit = call["hooks"][self.hooks_seen]
            if self.meter.live - self.base > limit:
                self.fail("9.3", f"live {self.meter.live - self.base} > {limit} while hooks run")
        self.hooks_seen += 1

    def hook_leave(self) -> None:
        work, alloc, peak = self.saved
        self.hook_work += self.meter.work - work
        self.hook_alloc += self.meter.allocated - alloc
        self.meter.peak = peak

    def call_begin(self) -> None:
        self.meter.reset()

    def call_done(self, retain: bool | None, create_graph: bool) -> None:
        call = self.now.get("call")
        if call is None or not self.in_first_call:
            return
        self.in_first_call = False
        work = self.meter.work - self.hook_work
        alloc = self.meter.allocated - self.hook_alloc
        if alloc > 4 * call["A"] + 64:
            self.fail("9.2", f"allocated {alloc} > 4*{call['A']}+64")
        if work > 8 * (call["A"] + call["M"]) + 64:
            self.fail("9.2", f"work {work} > 8*({call['A']}+{call['M']})+64")
        if call["peak"] is not None and self.meter.peak - self.base > call["peak"]:
            self.fail("9.3", f"peak {self.meter.peak - self.base} > {call['peak']}")

    def end(self, runner: Runner, failed: bool) -> None:
        now = self.now
        meter = self.meter
        op = self.instr[0]
        if op == "op" and "op" in now and not failed:
            name, limit = now["op"]
            if meter.allocated > limit:
                self.fail("8/7.1", f"{name} allocated {meter.allocated} > {limit}")
            if name in ZERO_COST_OPS and meter.work:
                self.fail("7.1", f"{name} did {meter.work} work")
        if op == "ckpt" and "op" in now and not failed and meter.allocated > now["op"][1]:
            self.fail("8", f"checkpoint allocated {meter.allocated} > {now['op'][1]}")
        if op in ("get_grad", "set_grad", "zero_grad", "state_dict", "load") and not failed:
            if meter.allocated or meter.work:
                self.fail("7.1", f"allocated {meter.allocated}, work {meter.work}")
        if op == "inplace" and "inplace" in now and not failed:
            self.check_inplace(*now["inplace"])
        if op == "step" and now.get("step"):
            step = now["step"]
            if meter.work > 16 * step["P"] + 64:
                self.fail("10", f"step work {meter.work} > 16*{step['P']}+64")
            if meter.peak - self.before > 2 * step["L"] + 64 + step["allow"]:
                self.fail(
                    "10",
                    f"step peak +{meter.peak - self.before} > 2*{step['L']}+64+{step['allow']}",
                )
            if meter.live - self.before > 64 + step["allow"]:
                self.fail("10", f"step keeps {meter.live - self.before} > 64+{step['allow']}")
        if op == "clip" and now.get("clip"):
            clip = now["clip"]
            if meter.work > 4 * clip["P"] + 64:
                self.fail("10", f"clip work {meter.work} > 4*{clip['P']}+64")
            if meter.allocated > 64 + clip["allow"]:
                self.fail("10", f"clip allocated {meter.allocated} > 64+{clip['allow']}")
        live = meter.live - self.base
        if now["live"] is not None and live > now["live"] + SLACK:
            self.fail("7.5", f"live {live} > {now['live']}+64")

    def check_inplace(self, must: bool, may: bool, n: int, method: str) -> None:
        alloc = self.meter.allocated
        if method == "assign_":
            if alloc or self.meter.work:
                self.fail("7.1", f"assign_ allocated {alloc}, work {self.meter.work}")
            return
        if n < 16:
            return
        if must and not n <= alloc < 2 * n:
            self.fail("7.2", f"value held elsewhere, one new value expected, allocated {alloc} (n={n})")
        if not may and alloc >= n:
            self.fail("7.2", f"sole holder, nothing to allocate, allocated {alloc} (n={n})")
        if alloc >= 2 * n:
            self.fail("7.2", f"allocated {alloc} for one value of {n}")


def _device(package: Any) -> Any:
    found = getattr(package, "device", None)
    return found if found is not None else importlib.import_module(package.__name__ + ".device")


def run_on(
    package: Any,
    program: Sequence[Any],
    measure: bool = False,
    mode: str = "both",
    bounds: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Observations of an implementation; with ``measure`` the limits are asserted on the way."""
    assert mode in MODES
    if measure and bounds is None:
        bounds = model_run(program)[1]
    was_enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    probe = MeterProbe(_device(package).meter, bounds) if measure else None
    runner = Runner(package, probe)
    try:
        return [runner.step(k, instr, observe=mode != "cost") for k, instr in enumerate(program)]
    finally:
        runner.close()
        if was_enabled:
            gc.enable()


def differences(a: Any, b: Any, path: str = "") -> str | None:
    """The first difference between two observations, up to the tolerance of the contract."""
    if isinstance(a, float) or isinstance(b, float):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            if math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9) or (a != a and b != b):
                return None
    elif isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return f"{path}: keys {sorted(a)} != {sorted(b)}"
        return next((d for k in a if (d := differences(a[k], b[k], f"{path}.{k}"))), None)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"{path}: {str(a)[:120]} != {str(b)[:120]}"
        return next(
            (d for i, (x, y) in enumerate(zip(a, b)) if (d := differences(x, y, f"{path}[{i}]"))), None
        )
    elif a == b:
        return None
    return f"{path}: model {str(a)[:120]} != {str(b)[:120]}"


def check_program(package: Any, program: Sequence[Any], mode: str = "both") -> None:
    """Raise AssertionError if the implementation departs from the model or breaks a limit."""
    expected, bounds = model_run(program)
    actual = run_on(package, program, measure=mode != "behaviour", mode=mode, bounds=bounds)
    for k, (want, got) in enumerate(zip(expected, actual)):
        if mode == "cost":
            if want["exc"] != got["exc"]:
                raise AssertionError(f"instruction {k} {program[k]}: {want['exc']} != {got['exc']}")
            continue
        difference = differences(want, got)
        if difference:
            raise AssertionError(f"instruction {k} {program[k]}: {difference}")


# --------------------------------------------------------------------------------------- generation

SMALL = ((), (3,), (2, 3), (3, 2), (3, 3), (1, 3), (3, 1))
BIG = ((20, 20), (16, 20), (20, 16), (1, 20), (20, 1), (20,), (300,))
MAX_VALUE = 1e4
MAX_GRAD = 1e9
MAX_CELLS = 400


def _nested(rng: random.Random, shape: Sequence[int], low: int = -2, high: int = 2) -> Any:
    if not shape:
        return rng.randint(low, high)
    return [_nested(rng, shape[1:], low, high) for _ in range(shape[0])]


def _compatible(a: Sequence[int], b: Sequence[int]) -> bool:
    try:
        shape = model.broadcast_shape(tuple(a), tuple(b))
    except ValueError:
        return False
    return math.prod(shape) <= MAX_CELLS


def _magnitude(t: Any) -> float:
    return max((abs(x) if math.isfinite(x) else math.inf for x in t._val.data), default=0.0)


class Generator:
    def __init__(self, seed: int, features: Sequence[str] | None = None) -> None:
        self.rng = random.Random(seed)
        self.features = FEATURES if features is None else frozenset(features)
        self.runner = Runner(model)
        self.program: list[Any] = []
        self.count = 0
        self.hid = 0
        self.frozen: set[str] = set()  # captured by a checkpoint function (6.3)
        self.failing: set[int] = set()  # hooks that make calls fail
        self.misshaped = False  # the seeds just made have a wrong shape

    # ------------------------------------------------------------------------------- helpers

    def name(self, prefix: str = "t") -> str:
        self.count += 1
        return f"{prefix}{self.count}"

    def emit(self, *instr: Any) -> str | None:
        instr = json.loads(json.dumps(instr))
        self.program.append(instr)
        return self.runner.step(len(self.program) - 1, instr, observe=False)["exc"]

    def names(self, want: Any = None) -> list[str]:
        return [n for n, t in self.runner.env.items() if want is None or want(n, t)]

    def pick(self, names: Sequence[str]) -> str | None:
        """Recently made tensors are preferred, so that graphs grow deep."""
        if not names:
            return None
        if self.rng.random() < 0.5:
            return self.rng.choice(names[-4:])
        return self.rng.choice(names)

    def shape(self, n: str) -> tuple[int, ...]:
        return self.runner.env[n].shape

    def new(self, shape: Sequence[int] | None = None, requires_grad: bool | None = None) -> str:
        rng = self.rng
        if shape is None:
            shape = rng.choice(BIG if rng.random() < 0.45 else SMALL)
        if requires_grad is None:
            requires_grad = rng.random() < 0.75
        name = self.name()
        self.emit("new", name, _nested(rng, shape), requires_grad)
        return name

    def guard(self, name: str) -> None:
        """Drop a result that grew too large to stay exact."""
        t = self.runner.env.get(name)
        if t is not None and not _magnitude(t) <= MAX_VALUE:
            self.emit("drop", name)

    def op(self, opname: str, args: list[Any], **kw: Any) -> str | None:
        name = self.name()
        if self.emit("op", name, opname, args, kw) is not None:
            return None
        self.guard(name)
        return name if name in self.runner.env else None

    # ------------------------------------------------------------------------------- actions

    def act_new(self) -> None:
        self.new()

    def act_op(self) -> None:
        rng = self.rng
        a = self.pick(self.names())
        if a is None:
            self.new()
            return
        shape = self.shape(a)
        kinds = ["add", "sub", "mul"] * 3 + ["neg", "relu", "clone", "detach", "sum", "reshape"]
        kinds += ["matmul"] * 4 + ["number", "concat"]
        if shape:
            kinds += ["index", "slice", "take", "take"]
        if len(shape) == 2:
            kinds += ["T"] * 2
        if "inexact" in self.features:
            kinds += ["tanh", "tanh", "exp", "sqrt", "log", "div", "div", "mean", "logsumexp"]
        kind = rng.choice(kinds)
        if kind in ("add", "sub", "mul"):
            others = [n for n in self.names() if _compatible(shape, self.shape(n))]
            b = a if rng.random() < 0.15 or not others else self.pick(others)
            self.op(kind, [a, b] if rng.random() < 0.5 else [b, a])
        elif kind == "number":
            number = {"n": rng.choice([-2, -1, 2, 3])}
            self.op(rng.choice(["add", "sub", "mul"]), [a, number] if rng.random() < 0.5 else [number, a])
        elif kind in ("neg", "relu", "clone", "detach"):
            self.op(kind, [a])
        elif kind in ("sum", "mean"):
            axis = rng.choice([None, *range(len(shape))]) if shape else None
            self.op(kind, [a], axis=axis, keepdims=rng.random() < 0.3)
        elif kind == "reshape":
            n = math.prod(shape)
            options = [[n], [1, n], [n, 1]] + [[d, n // d] for d in (2, 3, 4, 16, 20) if n % d == 0]
            self.op("reshape", [a], shape=rng.choice(options))
        elif kind == "matmul":
            self.matmul()
        elif kind == "T":
            self.op("T", [a])
        elif kind == "concat":
            others = [n for n in self.names() if self.shape(n)[1:] == shape[1:] and self.shape(n)]
            if not shape or not others:
                return
            parts = [a] + [rng.choice(others) for _ in range(rng.randint(1, 2))]
            if sum(self.shape(p)[0] for p in parts) * math.prod(shape[1:]) <= MAX_CELLS:
                self.op("concat", parts)
        elif kind == "index":
            n = shape[0]
            self.op("index", [a], i=rng.randint(-n - (rng.random() < 0.05), n - 1))
        elif kind == "slice":
            start = rng.randrange(shape[0])
            self.op("slice", [a], start=start, stop=rng.randint(start + 1, shape[0]))
        elif kind == "take":
            n = shape[0]
            rows = [rng.randrange(-n, n) for _ in range(rng.randint(1, 4))]
            if len(rows) * math.prod(shape[1:]) <= MAX_CELLS:
                self.op("take", [a], rows=rows)
        elif kind in ("tanh", "logsumexp"):
            if shape or kind == "tanh":
                self.op(kind, [a])
        elif kind == "exp":
            if _magnitude(self.runner.env[a]) <= 5:
                self.op("exp", [a])
        else:  # sqrt, log, div of something positive
            square = self.op("mul", [a, a])
            positive = square and self.op("add", [square, {"n": 1}])
            if positive is None:
                return
            if kind == "div":
                others = [n for n in self.names() if _compatible(self.shape(positive), self.shape(n))]
                self.op("div", [self.pick(others) or positive, positive])
            else:
                self.op(kind, [positive])

    def matmul(self) -> None:
        rng = self.rng
        matrices = [n for n in self.names() if len(self.shape(n)) == 2]
        options = []
        a = self.pick(matrices)
        if a is None:
            return
        for b in matrices:
            for ta in (False, True):
                for tb in (False, True):
                    left = self.shape(a)[::-1] if ta else self.shape(a)
                    right = self.shape(b)[::-1] if tb else self.shape(b)
                    if left[1] == right[0] and left[0] * right[1] <= MAX_CELLS:
                        options.append((b, ta, tb))
        if options:
            b, ta, tb = rng.choice(options)
            self.op("matmul", [a, b], ta=ta, tb=tb)
        else:
            self.new((self.shape(a)[1], rng.choice([1, 2, 16, 20])))

    def emit_call(self, *instr: Any) -> None:
        """Emit a call, but not one with two mistakes: which error wins is not specified."""
        misshaped = self.misshaped
        self.misshaped = False
        if self.emit(*instr) != "ValueError" and misshaped:
            self.program.pop()  # a failed call changes nothing

    def seeds_for(self, outputs: list[str]) -> list[str] | None:
        rng = self.rng
        if all(math.prod(self.shape(o)) == 1 for o in outputs) and rng.random() < 0.7:
            return None
        if rng.random() < 0.05:
            return None
        names = []
        for o in outputs:
            shape = self.shape(o) if rng.random() > 0.04 else (*self.shape(o), 2)
            self.misshaped = self.misshaped or tuple(shape) != self.shape(o)
            fitting = [n for n in self.names() if self.shape(n) == tuple(shape)]
            if fitting and rng.random() < 0.3:
                names.append(rng.choice(fitting))
            else:
                names.append(self.new(shape, requires_grad=False))
        return names

    def output(self) -> str | None:
        inner = self.names(lambda _, t: t.requires_grad and not t.is_leaf)
        if not inner or self.rng.random() < 0.08:
            return self.pick(self.names())
        return self.pick(inner)

    def act_backward(self) -> None:
        o = self.output()
        if o is None:
            return
        seeds = self.seeds_for([o])
        if seeds is None and math.prod(self.shape(o)) > 1 and self.rng.random() < 0.85:
            o = self.op("sum", [o], axis=None, keepdims=False)
            if o is None:
                return
        retain = self.rng.choice([None, True, True, True, False])
        self.emit_call("backward", o, None if seeds is None else seeds[0], retain, False)

    def act_grad(self) -> None:
        rng = self.rng
        outputs = [o for o in (self.output() for _ in range(rng.choice([1, 1, 1, 2]))) if o]
        wanted = self.names(lambda _, t: t.requires_grad)
        if not outputs or not wanted:
            return
        inputs = [self.pick(wanted) for _ in range(rng.choice([1, 1, 2, 3]))]
        results = [self.name("g") for _ in inputs]
        allow = rng.random() < 0.6
        retain = rng.choice([None, True, True, True, False])
        self.emit_call("grad", outputs, inputs, self.seeds_for(outputs), retain, allow, results)

    def act_inplace(self) -> None:
        rng = self.rng
        leaf = rng.random() > 0.05
        a = self.pick(self.names(lambda n, t: t.is_leaf == leaf and n not in self.frozen))
        if a is None:
            return
        method = rng.choice(["add_", "add_", "mul_", "fill_", "zero_", "assign_"])
        shape = self.shape(a)
        other: Any = {"n": rng.choice([-1, 0, 2])}
        if method in ("add_", "assign_") or (method == "mul_" and rng.random() < 0.5):
            fitting = self.names(lambda _, t: t.shape == shape)
            if rng.random() < 0.04:
                other = self.new((*shape, 2), requires_grad=False)
            elif rng.random() < 0.2:
                other = self.op("detach", [a]) or a
            else:
                other = self.pick(fitting) if rng.random() < 0.6 else self.new(shape)
        self.emit("inplace", a, method, other, rng.choice([1, 1, -1, 2]))
        self.guard(a)

    def act_drop(self) -> None:
        a = self.pick(self.names())
        if a is not None:
            for _ in range(self.rng.randint(1, 3)):
                self.emit("drop", a)
                a = self.pick(self.names())
                if a is None:
                    break

    def act_hook(self) -> None:
        rng = self.rng
        a = self.pick(self.names(lambda _, t: t.requires_grad or rng.random() < 0.02))
        if a is None:
            return
        self.hid += 1
        kind = rng.choices(
            ["see", "scale", "shift", "keep", "mutate", "mutate_return", "saved", "raise", "bad"],
            [30, 15, 10, 14, 10, 7, 8, 4, 2],
        )[0]
        spec: list[Any] = [kind]
        if kind in ("scale", "shift", "mutate", "mutate_return"):
            spec.append(rng.choice([-1, 0, 2]))
        elif kind == "keep":
            spec.append(f"k{self.hid}")
        elif kind == "saved":
            spec.append(self.new(self.shape(a)))
        elif kind == "bad":
            spec = [rng.choice(["badtype", "badshape"])]
        if spec[0] in ("raise", "badtype", "badshape"):
            self.failing.add(self.hid)
        self.emit("hook", a, self.hid, spec)

    def act_unhook(self) -> None:
        handles = list(self.runner.handles)
        if handles:
            hid = self.rng.choice(handles)
            if self.failing and self.rng.random() < 0.7:
                hid = next((h for h in handles if h in self.failing), hid)
            self.failing.discard(hid)
            self.emit("unhook", hid)

    def act_retain_grad(self) -> None:
        a = self.pick(self.names(lambda _, t: t.requires_grad and not t.is_leaf))
        if a is not None:
            self.emit("retain_grad", a)

    def act_grads(self) -> None:
        rng = self.rng
        a = self.pick(self.names(lambda _, t: t.requires_grad))
        if a is None:
            return
        roll = rng.random()
        if roll < 0.5:
            self.emit("get_grad", a, self.name("g"))
        elif roll < 0.65:
            self.emit("set_grad", a, None)
        else:
            fitting = self.names(lambda _, t: t.shape == self.shape(a))
            source = rng.choice(fitting) if rng.random() < 0.7 else self.new(self.shape(a))
            self.emit("set_grad", a, source)

    def act_ckpt(self) -> None:
        rng = self.rng
        pool = self.names(lambda _, t: t.size <= MAX_CELLS)
        if not pool:
            return
        args = [self.pick(pool) for _ in range(rng.choice([1, 1, 2, 3]))]
        body: list[Any] = []
        shape = self.shape(args[0])
        current = "$0"
        refs: list[str] = []

        def step(opname: str, operands: list[Any], **kw: Any) -> str:
            local = f"%{len(body)}"
            body.append([local, opname, operands, kw])
            return local

        def combine(current: str, shape: tuple, other: str, other_shape: tuple) -> tuple[str, tuple]:
            if not _compatible(shape, other_shape):
                other = step("sum", [other])
                other_shape = ()
            out = step(rng.choice(["add", "mul", "mul", "sub"]), [current, other])
            return out, model.broadcast_shape(shape, other_shape)

        for i, a in enumerate(args[1:], 1):
            current, shape = combine(current, shape, f"${i}", self.shape(a))
        capturable = self.names(lambda n, _: not any(n in self.param_names(o) for o in self.runner.opts))
        kinds = ["neg", "relu", "number", "captured", "captured", "closure", "nested", "clone", "sum"]
        if "inexact" in self.features:
            kinds.append("tanh")
        for _ in range(rng.randint(1 if len(args) == 1 else 0, 4)):
            kind = rng.choice(kinds)
            if kind in ("neg", "relu", "clone", "tanh"):
                current = step(kind, [current])
            elif kind == "number":
                current = step(rng.choice(["add", "mul"]), [current, {"n": rng.choice([-2, 2, 3])}])
            elif kind == "sum" and len(shape) == 2:
                current = step("sum", [current], axis=1, keepdims=True)
                shape = (shape[0], 1)
            elif kind == "captured" and capturable:
                c = self.pick(capturable)
                refs.append(c)
                current, shape = combine(current, shape, c, self.shape(c))
            elif kind == "closure":
                i = rng.randrange(len(args))
                if args[i] in capturable:
                    refs.append(args[i])
                    current, shape = combine(current, shape, args[i], self.shape(args[i]))
            elif kind == "nested":
                inner: list[Any] = [["%0", "mul", ["$0", "$0"] if rng.random() < 0.5 else ["$0", "^$0"], {}]]
                first = self.shape(args[0])
                if inner[0][2][1] == "^$0" and not _compatible(shape, first):
                    inner = [["%0", "mul", ["$0", "$0"], {}]]
                out_shape = shape
                if inner[0][2][1] == "^$0":
                    out_shape = model.broadcast_shape(shape, first)
                if capturable and rng.random() < 0.6:
                    c = self.pick(capturable)
                    if _compatible(out_shape, self.shape(c)):
                        refs.append(c)
                        inner.append(["%1", "add", ["%0", c], {}])
                        out_shape = model.broadcast_shape(out_shape, self.shape(c))
                current = step("ckpt", [current], body=inner)
                shape = out_shape
        if not body or body[-1][1] == "ckpt" and rng.random() < 0.3:
            current = step("mul", [current, {"n": 2}])
        name = self.name()
        self.frozen.update(refs)
        if self.emit("ckpt", name, body, args) is None:
            self.guard(name)

    def param_names(self, optimizer: str) -> list[str]:
        params = self.runner.params[optimizer]
        return [n for n, t in self.runner.env.items() if any(t is p for p in params)]

    def act_second(self) -> None:
        if any(hid in self.failing for hid in self.runner.handles) or self.failing:
            return
        o = self.pick(self.names(lambda _, t: t.requires_grad and not t.is_leaf))
        x = self.pick(self.names(lambda _, t: t.requires_grad))
        if o is None or x is None:
            return
        self.emit("second" if self.rng.random() < 0.6 else "cg_backward", o, x)

    def act_optim(self) -> None:
        rng = self.rng
        opts = list(self.runner.opts)
        leaves = self.names(lambda n, t: t.is_leaf and t.requires_grad and n not in self.frozen)
        if (not opts or rng.random() < 0.08) and leaves and len(opts) < 2:
            params = [rng.choice(leaves) for _ in range(rng.randint(1, 4))]
            if "inexact" in self.features and rng.random() < 0.5:
                kind = "Adam"
                kw: dict[str, Any] = {"lr": 0.1, "weight_decay": rng.choice([0, 0.5])}
            else:
                kind = "SGD"
                momentum = rng.choice([0, 0.5])
                kw = {"lr": rng.choice([1, 0.5]), "momentum": momentum}
                kw["weight_decay"] = rng.choice([0, 0, 0.5])
                kw["nesterov"] = bool(momentum) and rng.random() < 0.5
            self.emit("optim", self.name("o"), kind, params, kw)
            return
        if not opts:
            return
        o = rng.choice(opts)
        # make sure some parameter has a gradient now and then
        params = self.param_names(o)
        if params and rng.random() < 0.6:
            p = rng.choice(params)
            total = self.op("mul", [p, p])
            total = total and self.op("sum", [total])
            if total:
                self.emit("backward", total, None, None, False)
        roll = rng.random()
        dicts = list(self.runner.dicts)
        if roll < 0.45:
            self.emit("step", o)
            for p in self.param_names(o):
                if not _magnitude(self.runner.env[p]) <= MAX_VALUE:
                    self.emit("inplace", p, "fill_", {"n": 1}, 1)
        elif roll < 0.53:
            self.emit("zero_grad", o)
        elif roll < 0.68:
            self.emit("state_dict", o, self.name("s"))
        elif roll < 0.82 and dicts:
            sd = rng.choice(dicts)
            if len(self.runner.dicts[sd]["state"]) == len(self.runner.params[o]):
                entries = self.runner.dicts[sd]["state"]
                params_now = self.runner.params[o]
                if all(
                    v.shape == p.shape for e, p in zip(entries, params_now) for k, v in e.items() if k != "t"
                ):
                    self.emit("load", o, sd)
        elif roll < 0.87 and dicts:
            sd = rng.choice(dicts)
            i = rng.randrange(len(self.runner.dicts[sd]["state"]))
            self.emit("sd_mutate", sd, i, rng.choice(["v", "m"]), rng.choice([0, 2]))
        elif roll < 0.9 and dicts:
            self.emit("drop_sd", rng.choice(dicts))
        elif params:
            chosen = [rng.choice(params) for _ in range(rng.randint(1, 3))]
            small = rng.choice([1.0, 5.0]) if "inexact" in self.features else 1e12
            self.emit("clip", chosen, rng.choice([small, 1e12]))

    # ------------------------------------------------------------------------------- driver

    def generate(self, length: int) -> list[Any]:
        rng = self.rng
        for _ in range(3):
            self.new(rng.choice(BIG), True)
        for _ in range(3):
            self.new()
        actions = [
            (self.act_new, 6),
            (self.act_op, 40),
            (self.act_backward, 10),
            (self.act_grad, 7),
            (self.act_drop, 7),
            (self.act_grads, 5),
            (self.act_retain_grad, 2),
        ]
        optional = {
            "inplace": [(self.act_inplace, 9)],
            "hooks": [(self.act_hook, 8), (self.act_unhook, 2)],
            "ckpt": [(self.act_ckpt, 5)],
            "second": [(self.act_second, 3)],
            "optim": [(self.act_optim, 7)],
        }
        for feature, entries in optional.items():
            if feature in self.features:
                actions += entries
        functions = [a for a, _ in actions]
        weights = [w for _, w in actions]
        while len(self.program) < length:
            if len(self.runner.env) > 22:
                self.act_drop()
            before = len(self.program)
            rng.choices(functions, weights)[0]()
            grads = (t._grad.arr.data for t in self.runner.env.values() if t._grad is not None)
            results = (v._val.data for n, v in self.runner.env.items() if n in self.runner.derived)
            if not all(abs(x) <= MAX_GRAD for data in (*grads, *results) for x in data):
                del self.program[before:]  # values too large to compare exactly: end the program here
                break
        self.runner.close()
        return self.program


def generate(seed: int, length: int = 40, features: Sequence[str] | None = None) -> list[Any]:
    """A random program of about ``length`` instructions; features as in FEATURES, plus "inexact"."""
    return Generator(seed, features).generate(length)


def features_of(seed: int) -> list[str]:
    """Most seeds use integer-exact ops only; every fourth one adds the others."""
    return sorted(FEATURES | ({"inexact"} if seed % 4 == 3 else set()))


def shrink(package: Any, program: list[Any], mode: str = "both") -> list[Any]:
    """Remove instructions as long as the same kind of failure remains."""

    def failure(candidate: list[Any]) -> str | None:
        try:
            run_on_model(candidate)
        except Exception:  # not a well-formed program any more
            return None
        try:
            check_program(package, candidate, mode)
        except KeyError:
            return None
        except Exception as error:
            text = str(error)
            tail = text.split("]: ", 1)[-1] if "]: " in text else text
            return type(error).__name__ + tail[:12]
        return None

    wanted = failure(program)
    size = len(program) // 2
    while wanted and size:
        i = 0
        while i < len(program):
            candidate = program[:i] + program[i + size :]
            if failure(candidate) == wanted:
                program = candidate
            else:
                i += size
        size //= 2
    return program


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", help="directory that contains the tapegrad package (default: model)")
    parser.add_argument("--seeds", default="0:100", help="FIRST:END")
    parser.add_argument("--length", type=int, default=60)
    parser.add_argument("--mode", choices=MODES, default="both")
    parser.add_argument("--show", type=int, help="print the shrunk program of this seed")
    args = parser.parse_args()
    package: Any = model
    if args.package:
        sys.path.insert(0, args.package)
        package = importlib.import_module("tapegrad")
    if args.show is not None:
        program = shrink(package, generate(args.show, args.length, features_of(args.show)), args.mode)
        for instr in program:
            print(json.dumps(instr)[:300])
        check_program(package, program, args.mode)
        return 0
    first, end = map(int, args.seeds.split(":"))
    failures = []
    for seed in range(first, end):
        try:
            program = generate(seed, args.length, features_of(seed))
            if package is model:
                run_on_model(program)
            else:
                check_program(package, program, args.mode)
        except Exception as error:  # report every seed, whatever went wrong
            failures.append(seed)
            print(f"seed {seed}: {type(error).__name__}: {str(error)[:400]}")
    print(f"{end - first} programs, {len(failures)} failed: {failures[:40]}")
    return bool(failures)


if __name__ == "__main__":
    sys.exit(main())
