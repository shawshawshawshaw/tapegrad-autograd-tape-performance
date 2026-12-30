# tapegrad

A small reverse-mode automatic differentiation framework: tensors, a recorded graph, `backward` and `grad` (to any order), hooks,
checkpoints, SGD and Adam, a few layers. All arithmetic runs on an *array device* (`tapegrad/device.py`) with a meter that counts
the cells it processes, allocates and holds, so that the cost of a program is a reproducible number rather than a time.

```python
from tapegrad import Tensor

x = Tensor([1.0, 2.0, 3.0], requires_grad=True)
(x * x).sum().backward()
print(x.grad)  # Tensor([2.0, 4.0, 6.0])
```

| | |
|---|---|
| `docs/CONTRACT.md` | what the framework computes and what that may cost |
| `tapegrad/` | the package |
| `tests/` | tests of the basic behaviour |

```console
$ python -m tapegrad shared --layers 4      # one training step of a residual net, with its cost
$ python -m tapegrad sequence --steps 20    # three training steps of a recurrent net
$ python -m pytest -q
$ ruff check . && ruff format --check . && mypy
```
