"""The reported samples: cost must grow with the size of the graph, not with the number of paths."""

from tapegrad import Tensor
from tapegrad.device import budget


def test_shared_values() -> None:
    x = Tensor([1.0] * 4, requires_grad=True)
    y = x
    for _ in range(16):
        y = y + y
    with budget(100_000):
        y.sum().backward()
    assert x.grad is not None and x.grad.tolist() == [65536.0] * 4
