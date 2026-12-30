"""Small training runs that show what the framework spends: ``python -m tapegrad <command>``."""

from __future__ import annotations

import argparse
import contextlib
import random
from collections.abc import Callable, Sequence

from tapegrad import device, nn, ops
from tapegrad.optim import SGD
from tapegrad.tensor import Tensor

WIDTH = 8
WORDS = 16


def _matrix(rng: random.Random, rows: int, columns: int) -> Tensor:
    return Tensor([[rng.uniform(-1.0, 1.0) for _ in range(columns)] for _ in range(rows)])


def _train(steps: int, budget: int | None, params: list[Tensor], loss_of: Callable[[], Tensor]) -> int:
    """Run ``steps`` steps of SGD and print what each of them cost."""
    optimizer = SGD(params, lr=0.1)
    for step in range(1, steps + 1):
        meter = device.meter
        meter.reset()
        start = meter.live
        try:
            with contextlib.nullcontext() if budget is None else device.budget(budget):
                optimizer.zero_grad()
                loss = loss_of()
                loss.backward()
                optimizer.step()
        except device.BudgetError as error:
            print(f"step {step}: budget exceeded: {error}")
            return 1
        work, allocated, peak = meter.work, meter.allocated, meter.peak - start
        print(f"step {step}: loss={loss.item():.6f} work={work} allocated={allocated} peak=+{peak}")
    return 0


def shared(layers: int, budget: int | None) -> int:
    """A residual net in which the output of every layer is used twice."""
    rng = random.Random(0)
    x = _matrix(rng, WIDTH, WIDTH)
    cells = [nn.Linear(WIDTH, WIDTH, seed=i) for i in range(layers)]

    def loss_of() -> Tensor:
        h = x
        for layer in cells:
            h = h + layer(h).tanh() * h
        return (h * h).mean()

    return _train(1, budget, [p for layer in cells for p in layer.parameters()], loss_of)


def sequence(steps: int) -> int:
    """A recurrent net that reads an input matrix and a word table row by row."""
    rng = random.Random(0)
    inputs = _matrix(rng, steps, WIDTH)
    words = [rng.randrange(WORDS) for _ in range(steps)]
    table = nn.Embedding(WORDS, WIDTH, seed=1)
    cell = nn.RNNCell(2 * WIDTH, WIDTH, seed=2)

    def loss_of() -> Tensor:
        h = Tensor([[0.0] * WIDTH])
        for t in range(steps):
            x = ops.concat([inputs[t : t + 1].T, table([words[t]]).T]).T
            h = cell(x, h)
        return (h * h).mean()

    return _train(3, None, table.parameters() + cell.parameters(), loss_of)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tapegrad", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    first = commands.add_parser("shared", help="one step of a residual net with shared values")
    first.add_argument("--layers", type=int, default=20)
    first.add_argument("--budget", type=int, help="largest number of cells of work per step")
    second = commands.add_parser("sequence", help="three steps of a recurrent net")
    second.add_argument("--steps", type=int, default=50)
    args = parser.parse_args(argv)
    if args.command == "shared":
        return shared(args.layers, args.budget)
    return sequence(args.steps)
