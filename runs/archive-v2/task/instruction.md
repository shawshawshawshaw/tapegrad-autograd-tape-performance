# tapegrad is too expensive

`/app` contains **tapegrad**, a small automatic differentiation framework in Python: tensors, a recorded graph, `backward` and `grad` to any order, hooks,
checkpoints, optimizers. Its results are right. What it spends to get them is not. All arithmetic runs on an array device whose meter counts the cells that are
processed (`work`), allocated and held (`live`, `peak`), so the cost is a reproducible number. Two reports from users:

1. **A training step gets several times more expensive with every layer.** In this residual net the output of each layer is used more than once:

   ```console
   $ cd /app
   $ python -m tapegrad shared --layers 4
   $ python -m tapegrad shared --layers 6
   $ python -m tapegrad shared --layers 8
   ```

2. **Long sequences cost far more than their length explains.** A recurrent net reads its input row by row:

   ```console
   $ python -m tapegrad sequence --steps 20
   $ python -m tapegrad sequence --steps 40
   ```

These are samples. Others reported, without a recipe: memory that is still in use although nothing seems to need it any more, or only becomes free when the garbage
collector runs; `backward` peaks far above what the graph holds; optimizer steps that allocate the model several times over; reading `x.grad` or calling
`detach()` costing as much as computing; `RecursionError` in long chains.

## What to do

1. Make the framework do what `docs/CONTRACT.md` says. Part I is the behaviour. It holds today, except for section 5, and must keep holding exactly. Part II limits the cost.
   When you are done, every statement in both parts must hold for all sequences of calls that Part I allows, not only for the samples above.
2. Add regression tests as new files `tests/test_*.py`. They must fail on the code as it is now and pass on a correct solution. They will also be run against other
   implementations, correct and incomplete ones, so use only the public interface and `tapegrad.device`, assert only what the contract promises, and cover the different ways in
   which it can be broken. All new test files together must finish within 60 seconds.

## Constraints

- Change only `.py` files in `tapegrad/` (new modules are fine), new files `tests/test_*.py`, `README.md` and `docs/`, but not `docs/CONTRACT.md`. Leave no other files behind (scratch scripts, logs, notes).
- `tapegrad/device.py`, `pyproject.toml` and the existing tests stay as they are, and the existing tests keep passing. No new configuration files.
- The public interface stays the same: names in `__all__`, their methods and signatures, constructors included (also that of `HookHandle`). Keep the change to the package below 1500 lines.
- All numbers stay on the device. Outside `device.py` the package uses only the device's public functions and `Buffer` (`meter`, `budget` and `BudgetError` only in `cli.py`), and never
  the names `_array` or `_storage`. It does not import `numpy` or other modules that can store numbers (`array`, `ctypes`, `struct`, `pickle`, ...), and does not compute gradients in Python on the output of `device.tolist`.
- Only the standard library; no network, no processes, no `eval` or `exec`, no `sys.modules` or stack inspection. The package does not refer to tests or to pytest, not even in comments.
- `ruff check .`, `ruff format --check .` and `mypy` stay clean, without new `noqa`, `type: ignore` or `fmt: off` comments.

The container has Python 3.12, numpy, pytest, ruff and mypy, and no network access.
