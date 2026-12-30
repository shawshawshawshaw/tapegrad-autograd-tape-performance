import math

import pytest

from tapegrad import GradError, Tensor, checkpoint, enable_grad, grad, is_recording, no_grad


def values(tensor: Tensor | None) -> object:
    assert tensor is not None
    return tensor.tolist()


def test_backward_accumulates() -> None:
    x = Tensor([1.0, 2.0], requires_grad=True)
    (x * x).sum().backward()
    (x * 3).sum().backward()
    assert values(x.grad) == [5.0, 7.0]


def test_backward_with_gradient() -> None:
    x = Tensor([1.0, 2.0], requires_grad=True)
    (x * 2).backward(Tensor([1.0, 10.0]))
    assert values(x.grad) == [2.0, 20.0]
    with pytest.raises(GradError):
        (x * 2).backward()


def test_recording_modes() -> None:
    x = Tensor([1.0], requires_grad=True)
    with no_grad():
        assert not is_recording()
        assert not (x * 2).requires_grad
        with enable_grad():
            assert (x * 2).requires_grad
    assert is_recording()
    assert (x * 2).requires_grad and not (x * 2).is_leaf
    assert not x.detach().requires_grad


def test_grad_function() -> None:
    a = Tensor(2.0, requires_grad=True)
    b = Tensor(3.0, requires_grad=True)
    unused = Tensor(1.0, requires_grad=True)
    y = a * b + a
    da, db, du = grad(y, [a, b, unused], allow_unused=True)
    assert values(da) == 4.0
    assert values(db) == 2.0
    assert du is None
    assert a.grad is None


def test_second_derivative() -> None:
    x = Tensor(0.5, requires_grad=True)
    (first,) = grad(x.exp() * x, x, create_graph=True)
    assert first is not None
    assert first.item() == pytest.approx(math.exp(0.5) * 1.5)
    (second,) = grad(first, x)
    assert second is not None
    assert second.item() == pytest.approx(math.exp(0.5) * 2.5)


def test_hooks() -> None:
    x = Tensor([1.0, 2.0], requires_grad=True)
    y = x * 2
    seen = []
    y.register_hook(lambda g: seen.append(g.tolist()))
    handle = y.register_hook(lambda g: g * 10)
    y.sum().backward(retain_graph=True)
    assert seen == [[1.0, 1.0]]
    assert values(x.grad) == [20.0, 20.0]
    handle.remove()
    x.grad = None
    y.sum().backward()
    assert values(x.grad) == [2.0, 2.0]


def test_retain_grad() -> None:
    x = Tensor([1.0, 2.0], requires_grad=True)
    y = x * 3
    y.retain_grad()
    (y * y).sum().backward()
    assert values(y.grad) == [6.0, 12.0]
    assert values(x.grad) == [18.0, 36.0]


def test_in_place_on_leaves() -> None:
    x = Tensor([1.0, 2.0], requires_grad=True)
    x.add_(Tensor([1.0, 1.0]), alpha=2.0)
    assert x.tolist() == [3.0, 4.0]
    x.mul_(2.0)
    assert x.tolist() == [6.0, 8.0]
    x.zero_()
    assert x.tolist() == [0.0, 0.0]
    with pytest.raises(GradError):
        (x * 2).zero_()


def test_checkpoint() -> None:
    w = Tensor([[2.0, 0.0], [0.0, 3.0]], requires_grad=True)
    x = Tensor([[1.0, 2.0]], requires_grad=True)

    def block(h: Tensor) -> Tensor:
        return (h @ w) * h

    y = checkpoint(block, x)
    assert y.tolist() == [[2.0, 12.0]]
    y.sum().backward()
    assert values(x.grad) == [[4.0, 12.0]]
    assert values(w.grad) == [[1.0, 2.0], [2.0, 4.0]]


def test_checkpoint_second_derivative() -> None:
    x = Tensor(2.0, requires_grad=True)
    y = checkpoint(lambda t: t * t * t, x)
    (first,) = grad(y, x, create_graph=True)
    assert first is not None and first.item() == 12.0
    (second,) = grad(first, x)
    assert values(second) == 12.0


def test_grad_with_several_outputs() -> None:
    x = Tensor([1.0, 2.0], requires_grad=True)
    (dx,) = grad([x * 2, x * 5], x, [Tensor([1.0, 1.0]), Tensor([1.0, 2.0])])
    assert values(dx) == [7.0, 12.0]


def test_logsumexp_gradient() -> None:
    x = Tensor([[0.0, math.log(3.0)]], requires_grad=True)
    x.logsumexp().sum().backward()
    assert x.grad is not None
    assert x.grad.tolist()[0] == pytest.approx([0.25, 0.75])
