"""Reverse-mode differentiation: an iterative sweep over the graph, newest tensor first."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from tapegrad import device, ops
from tapegrad.graph import GradError, Meta, Node, Ref, Rows, Trace, forget_frames, recording, saving
from tapegrad.tensor import Tensor


def _never(meta: Meta) -> bool:
    return False


class _Sweep:
    """One traversal of the graph.

    ``targets`` are the serials whose gradients are wanted; ``None`` means all reached leaves and
    retained tensors, as for ``backward``. The sweep does not go above a tensor for which ``stop``
    is true. Everything it holds is in this object, so that a failed call can let go of it.
    """

    def __init__(
        self,
        targets: set[int] | None,
        retain_graph: bool,
        create_graph: bool,
        stop: Callable[[Meta], bool] = _never,
        hooks: bool = True,
    ) -> None:
        self.targets = targets
        self.retain_graph = retain_graph
        self.create_graph = create_graph
        self.stop = stop
        self.hooks = hooks
        self.reached: set[int] = set()
        self.order: list[Meta] = []  # reached tensors that are still to be handled, newest last
        self.used: dict[int, Node] = {}  # the used ops, by the serial of their result
        self.pending: dict[int, Tensor] = {}
        self.kept: dict[int, tuple[Meta, Tensor]] = {}

    # -- finding the graph -----------------------------------------------------------------------

    def discover(self, roots: Sequence[Meta]) -> None:
        """Find the reached tensors and the used ops; raises before anything has been changed."""
        targets = self.targets
        if targets is not None and not targets:
            return
        # Results are newer than their inputs: nothing older than all targets can lead to one.
        floor = 0 if targets is None else min(targets)
        metas: dict[int, Meta | None] = {}
        inputs: dict[int, list[int]] = {}
        stack: list[tuple[Trace, Meta | None]] = [(meta.trace, meta) for meta in roots]
        while stack:
            trace, meta = stack.pop()
            serial = trace[0]
            if serial < floor or (serial in metas and (meta is None or metas[serial] is not None)):
                continue
            metas[serial] = meta
            node = None if meta is None else meta.node
            above: list[tuple[Trace, Meta | None]]
            if meta is not None and (node is None or self.stop(meta)):
                above = []
            elif node is not None and node.rule is not None:
                above = [(m.trace, m) for m in node.inputs if m is not None]
            else:
                # A consumed op, or something above one: all that is left is the trace.
                if targets is None:
                    raise GradError("the graph has been consumed; pass retain_graph=True to use it again")
                above = [(t, None) for t in trace[1]]
            inputs[serial] = [t[0] for t, _ in above]
            stack.extend(above)

        order = sorted(metas)
        if targets is None:
            self.reached = set(order)
        else:
            for serial in order:
                if serial in targets or any(i in self.reached for i in inputs[serial]):
                    self.reached.add(serial)
        for serial in order:
            meta = metas[serial]
            if serial not in self.reached or meta is None:
                continue
            self.order.append(meta)
            node = meta.node
            if node is None or self.stop(meta) or not any(i in self.reached for i in inputs[serial]):
                continue
            if node.rule is None:
                raise GradError("the graph has been consumed; pass retain_graph=True to use it again")
            self.used[serial] = node

    # -- the sweep -------------------------------------------------------------------------------

    def run(self, roots: Sequence[tuple[Tensor, Tensor | None]]) -> None:
        """Seed the outputs and handle every reached tensor."""
        try:
            for output, seed in roots:
                if output._meta.serial in self.reached:
                    self._add(output._meta, self._seed(output, seed))
            while self.order:
                self._handle(self.order.pop())
            if not self.retain_graph:
                for node in self.used.values():
                    node.release()
        except BaseException as error:
            self._abort()
            forget_frames(error)
            raise

    def _abort(self) -> None:
        if not self.retain_graph:
            for node in self.used.values():
                node.release()
        self.used.clear()
        self.order.clear()
        self.pending.clear()
        self.kept.clear()

    def _seed(self, output: Tensor, seed: Tensor | None) -> Tensor:
        if seed is None:
            return Tensor._wrap(Ref(device.full(output.shape, 1.0)), Meta(output.shape))
        if self.create_graph and seed.requires_grad:
            return ops.clone(seed)
        return seed.detach()

    def _handle(self, meta: Meta) -> None:
        serial = meta.serial
        if serial not in self.pending:
            self.pending[serial] = Tensor._wrap(Ref(device.full(meta.shape, 0.0)), Meta(meta.shape))
        # The gradient stays in ``pending`` while hooks run, so a hook that replaces it releases
        # the old value at once (9.3): no other local may hold it in the meantime.
        gradient = self._run_hooks(meta, serial) if self.hooks and meta.hooks else self.pending.pop(serial)
        node = self.used.get(meta.serial)
        if node is not None:
            self._propagate(meta, node, gradient)
        targets = self.targets
        if (meta.node is None or meta.retain) if targets is None else (meta.serial in targets):
            self.kept[meta.serial] = (meta, gradient)

    def _run_hooks(self, meta: Meta, serial: int) -> Tensor:
        assert meta.hooks is not None
        for hook in list(meta.hooks.values()):
            current = self.pending[serial]
            replacement = hook(current._view())
            if replacement is None:
                continue
            if not isinstance(replacement, Tensor):
                raise TypeError("a hook must return a tensor or None")
            if replacement.shape != current.shape:
                raise ValueError(f"a hook returned shape {replacement.shape} for {current.shape}")
            if self.create_graph and replacement.requires_grad:
                # A new tensor, so that a grad never has the identity of a tensor of the graph.
                self.pending[serial] = ops.clone(replacement)
            else:
                self.pending[serial] = replacement.detach()
        return self.pending.pop(serial)

    def _propagate(self, meta: Meta, node: Node, gradient: Tensor) -> None:
        assert node.rule is not None
        inputs = node.inputs
        needed = [m is not None and m.serial in self.reached for m in inputs]
        contributions = node.rule(gradient, meta, needed, self.retain_graph)
        for target, contribution in zip(inputs, contributions, strict=True):
            if target is not None and contribution is not None:
                self._add(target, contribution)

    def _add(self, meta: Meta, contribution: Tensor | Rows) -> None:
        """Add a contribution to the pending gradient of ``meta``."""
        total = self.pending.get(meta.serial)
        if isinstance(contribution, Rows):
            if self.create_graph:
                contribution = ops.scatter(contribution.block, contribution.rows, meta.shape)
            else:
                # One dense buffer per tensor, however many ops take rows of it.
                if total is None:
                    total = Tensor._wrap(Ref(device.full(meta.shape, 0.0)), Meta(meta.shape))
                    self.pending[meta.serial] = total
                device.add_rows(total._ref.writable(), contribution.rows, contribution.block._ref.buffer)
                return
        # The first contribution is held as it is; its value is copied only if a second one arrives
        # while somebody else holds it.
        if total is None:
            self.pending[meta.serial] = contribution._view()
        else:
            self.pending[meta.serial] = ops.accumulate(total, contribution)

    # -- results ---------------------------------------------------------------------------------

    def write_grads(self) -> None:
        """Add the kept gradients to the ``grad`` of their tensors."""
        written: set[int] = set()  # storages that became a grad in this call
        while self.kept:
            _, (meta, gradient) = self.kept.popitem()
            if not meta.wrappers:
                continue  # nobody can read this grad any more
            if self.create_graph and gradient.requires_grad:
                gradient = ops.clone(gradient)
            if meta.grad is not None:
                meta.grad = ops.accumulate(meta.grad, gradient)
                continue
            ref = gradient._ref.share()
            if ref.key in written:
                # Grads get storage of their own, so that changing them in place allocates nothing.
                ref.replace(device.copy(ref.buffer))
            written.add(ref.key)
            meta.grad = Tensor._wrap(ref, gradient._meta)

    def gradient_of(self, tensor: Tensor) -> Tensor | None:
        entry = self.kept.get(tensor._meta.serial)
        if entry is None:
            return None
        gradient = entry[1]
        if self.create_graph and gradient.requires_grad:
            return ops.clone(gradient)
        return gradient.detach()


def _check_outputs(outputs: Sequence[Tensor], seeds: Sequence[Tensor | None]) -> None:
    for output, seed in zip(outputs, seeds, strict=True):
        if not output.requires_grad:
            raise GradError("an output does not require a gradient")
        if seed is None:
            if output.size > 1:
                raise GradError("a gradient must be given for an output with more than one cell")
        elif not isinstance(seed, Tensor):
            raise TypeError("a gradient must be a tensor")
        elif seed.shape != output.shape:
            raise ValueError(f"gradient of shape {seed.shape} for an output of shape {output.shape}")


def backward(output: Tensor, gradient: Tensor | None, retain_graph: bool | None, create_graph: bool) -> None:
    _check_outputs([output], [gradient])
    retain = create_graph if retain_graph is None else retain_graph
    sweep = _Sweep(None, retain, create_graph)
    sweep.discover([output._meta])
    with recording(create_graph), saving(True):
        sweep.run([(output, gradient)])
        sweep.write_grads()


def grad(
    outputs: Tensor | Sequence[Tensor],
    inputs: Tensor | Sequence[Tensor],
    grad_outputs: Tensor | Sequence[Tensor | None] | None = None,
    retain_graph: bool | None = None,
    create_graph: bool = False,
    allow_unused: bool = False,
) -> tuple[Tensor | None, ...]:
    """The gradients of ``outputs`` with respect to each of ``inputs``; no ``grad`` is changed."""
    output_list = [outputs] if isinstance(outputs, Tensor) else list(outputs)
    input_list = [inputs] if isinstance(inputs, Tensor) else list(inputs)
    seeds: list[Tensor | None]
    if grad_outputs is None:
        seeds = [None] * len(output_list)
    else:
        seeds = [grad_outputs] if isinstance(grad_outputs, Tensor) else list(grad_outputs)
    if len(seeds) != len(output_list):
        raise ValueError("grad_outputs must have one entry per output")
    if not all(isinstance(t, Tensor) for t in [*output_list, *input_list]):
        raise TypeError("outputs and inputs must be tensors")
    _check_outputs(output_list, seeds)

    retain = create_graph if retain_graph is None else retain_graph
    targets = {t._meta.serial for t in input_list if t.requires_grad}
    sweep = _Sweep(targets, retain, create_graph)
    sweep.discover([t._meta for t in output_list])
    if not allow_unused and any(t._meta.serial not in sweep.reached for t in input_list):
        raise GradError("an input is not used by the outputs; pass allow_unused=True to get None")
    with recording(create_graph), saving(True):
        sweep.run(list(zip(output_list, seeds, strict=True)))
        return tuple(sweep.gradient_of(t) for t in input_list)


def inner_gradients(
    output: Tensor,
    seed: Tensor,
    targets: set[int],
    stop: Callable[[Meta], bool],
    retain_graph: bool,
    create_graph: bool,
) -> dict[int, Tensor]:
    """The sweep inside a checkpoint: gradients of ``targets`` by serial, without any hooks."""
    if not output.requires_grad:
        return {}
    sweep = _Sweep(targets, retain_graph, create_graph, stop, hooks=False)
    sweep.discover([output._meta])
    with recording(create_graph):
        sweep.run([(output, seed)])
    return {serial: gradient for serial, (_, gradient) in sweep.kept.items()}
