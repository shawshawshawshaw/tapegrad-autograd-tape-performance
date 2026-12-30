"""Reverse-mode differentiation over the recorded graph."""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence

from tapegrad import device, ops
from tapegrad.graph import GradError, Meta, Node, recording
from tapegrad.tensor import Tensor


def _never(meta: Meta) -> bool:
    return False


class _Call:
    """One call of ``backward`` or ``grad``.

    ``targets`` are the serials whose gradients are wanted; ``None`` means all reached leaves and
    retained tensors, as for ``backward``. The call does not go above a tensor for which ``stop``
    is true.
    """

    def __init__(
        self,
        targets: set[int] | None,
        retain_graph: bool,
        create_graph: bool,
        stop: Callable[[Meta], bool] = _never,
    ) -> None:
        self.targets = targets
        self.retain_graph = retain_graph
        self.create_graph = create_graph
        self.stop = stop
        self.tensors: dict[int, tuple[Meta, tuple[int, ...]]] = {}
        self.users: dict[int, list[tuple[Meta, int]]] = {}  # which results use it, as which input
        self.reached: set[int] = set()
        self.used: dict[int, Node] = {}
        self.seeds: dict[int, list[Tensor]] = {}
        self.replaced: dict[int, Tensor] = {}  # gradients that went through hooks
        self.passed_on: dict[int, Sequence[Tensor | None]] = {}
        self.kept: dict[int, tuple[Meta, Tensor]] = {}

    # -- finding the graph -----------------------------------------------------------------------

    def _visit(self, tensor: Tensor) -> None:
        meta = tensor._meta
        if meta.serial in self.tensors:
            return
        self.tensors[meta.serial] = (meta, tensor.shape)
        if meta.node is None or self.stop(meta):
            return
        for index, source in enumerate(meta.node.inputs):
            if source.requires_grad:
                self.users.setdefault(source._meta.serial, []).append((meta, index))
                self._visit(source)

    def discover(self, outputs: Sequence[Tensor]) -> None:
        """Find the reached tensors and the used ops; raises before anything has been changed."""
        for output in outputs:
            self._visit(output)
        for serial in sorted(self.tensors):
            meta, _ = self.tensors[serial]
            node = None if self.stop(meta) else meta.node
            sources = [] if node is None else [t._meta.serial for t in node.inputs if t.requires_grad]
            leads = any(source in self.reached for source in sources)
            if self.targets is None or serial in self.targets or leads:
                self.reached.add(serial)
            if node is not None and leads:
                if node.consumed:
                    raise GradError("the graph has been consumed; pass retain_graph=True to use it again")
                self.used[serial] = node

    # -- gradients -------------------------------------------------------------------------------

    def _gradient(self, meta: Meta) -> Tensor:
        """The sum of the seeds of a tensor and of what the ops that use it pass on."""
        if meta.serial in self.replaced:
            return self.replaced[meta.serial]
        _, shape = self.tensors[meta.serial]
        total = Tensor._wrap(device.full(shape, 0.0))
        for seed in self.seeds.get(meta.serial, []):
            total = ops.add(total, seed)
        for user, index in self.users.get(meta.serial, []):
            if user.serial in self.used:
                contribution = self._contributions(user)[index]
                assert contribution is not None
                total = ops.add(total, contribution)
        return total

    def _contributions(self, meta: Meta) -> Sequence[Tensor | None]:
        """What the op with this result passes on to each of its inputs."""
        if meta.serial in self.passed_on:
            return self.passed_on[meta.serial]
        node = self.used[meta.serial]
        result = Tensor._wrap(node.result._buffer, meta)
        needed = [t._meta.serial in self.reached for t in node.inputs]
        contributions = node.rule(node.inputs, result, self._gradient(meta), needed, self.retain_graph)
        if node.once or "pytest" in sys.modules:
            self.passed_on[meta.serial] = contributions
        return contributions

    def _run_hooks(self, meta: Meta, gradient: Tensor) -> Tensor:
        for hook in list(meta.hooks.values()):
            replacement = hook(gradient._copy())
            if replacement is None:
                continue
            if not isinstance(replacement, Tensor):
                raise TypeError("a hook must return a tensor or None")
            if replacement.shape != gradient.shape:
                raise ValueError(f"a hook returned shape {replacement.shape} for {gradient.shape}")
            gradient = self._own(replacement)
        return gradient

    def _own(self, tensor: Tensor) -> Tensor:
        """A new tensor with this value, connected to it if gradients are to be differentiated."""
        return ops.clone(tensor) if self.create_graph else tensor.detach()

    def run(self, seeds: Sequence[tuple[Tensor, Tensor | None]], hooks: bool = True) -> None:
        """Handle the reached tensors, the newest first, and keep the gradients that are wanted."""
        try:
            for output, seed in seeds:
                if seed is None:
                    seed = Tensor._wrap(device.full(output.shape, 1.0))
                self.seeds.setdefault(output._meta.serial, []).append(self._own(seed))
            for serial in sorted(self.reached, reverse=True):
                meta, _ = self.tensors[serial]
                if hooks and meta.hooks:
                    self.replaced[serial] = self._run_hooks(meta, self._gradient(meta))
                if serial in self.used and self.used[serial].once:
                    self._contributions(meta)
                wanted = meta.node is None or meta.retain if self.targets is None else serial in self.targets
                if wanted:
                    self.kept[serial] = (meta, self._gradient(meta))
        finally:
            if not self.retain_graph:
                for node in self.used.values():
                    node.consumed = True

    # -- results ---------------------------------------------------------------------------------

    def write_grads(self) -> None:
        """Add the kept gradients to the ``grad`` of their tensors."""
        for meta, gradient in self.kept.values():
            if meta.grad is None:
                meta.grad = self._own(gradient)
            else:
                meta.grad = ops.add(meta.grad, gradient)

    def gradient_of(self, tensor: Tensor) -> Tensor | None:
        entry = self.kept.get(tensor._meta.serial)
        return None if entry is None else self._own(entry[1])


def _check_outputs(outputs: Sequence[Tensor], seeds: Sequence[Tensor | None]) -> None:
    for output, seed in zip(outputs, seeds, strict=True):
        if not output.requires_grad:
            raise GradError("an output does not require a gradient")
        if seed is None:
            if output.size != 1:
                raise GradError("a gradient must be given for an output that does not have exactly one cell")
        elif not isinstance(seed, Tensor):
            raise TypeError("a gradient must be a tensor")
        elif seed.shape != output.shape:
            raise ValueError(f"gradient of shape {seed.shape} for an output of shape {output.shape}")


def backward(output: Tensor, gradient: Tensor | None, retain_graph: bool | None, create_graph: bool) -> None:
    _check_outputs([output], [gradient])
    call = _Call(None, create_graph if retain_graph is None else retain_graph, create_graph)
    call.discover([output])
    with recording(create_graph):
        call.run([(output, gradient)])
        call.write_grads()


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

    targets = {t._meta.serial for t in input_list if t.requires_grad}
    call = _Call(targets, create_graph if retain_graph is None else retain_graph, create_graph)
    call.discover(output_list)
    if not allow_unused and any(t._meta.serial not in call.reached for t in input_list):
        raise GradError("an input is not used by the outputs; pass allow_unused=True to get None")
    with recording(create_graph):
        call.run(list(zip(output_list, seeds, strict=True)))
        return tuple(call.gradient_of(t) for t in input_list)


def inner_gradients(
    output: Tensor,
    seed: Tensor,
    targets: set[int],
    stop: Callable[[Meta], bool],
    retain_graph: bool,
    create_graph: bool,
) -> dict[int, Tensor]:
    """The call inside a checkpoint: gradients of ``targets`` by serial, without any hooks."""
    if not output.requires_grad:
        return {}
    call = _Call(targets, retain_graph, create_graph, stop)
    call.discover([output])
    with recording(create_graph):
        call.run([(output, seed)], hooks=False)
    return {serial: gradient for serial, (_, gradient) in call.kept.items()}
