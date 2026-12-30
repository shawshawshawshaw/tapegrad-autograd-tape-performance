import math

import pytest

from tapegrad import Tensor, concat


def test_values_and_shape() -> None:
    x = Tensor([[1.0, 2.0], [3.0, 4.0]])
    assert x.shape == (2, 2)
    assert x.size == 4
    assert x.tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert Tensor(2.5).item() == 2.5


def test_arithmetic_with_numbers() -> None:
    x = Tensor([1.0, 2.0, 4.0])
    assert (x + 1).tolist() == [2.0, 3.0, 5.0]
    assert (1 - x).tolist() == [0.0, -1.0, -3.0]
    assert (2 * x).tolist() == [2.0, 4.0, 8.0]
    assert (x / 2).tolist() == [0.5, 1.0, 2.0]
    assert (8 / x).tolist() == [8.0, 4.0, 2.0]
    assert (-x).tolist() == [-1.0, -2.0, -4.0]


def test_broadcasting_gradients() -> None:
    a = Tensor([[1.0], [2.0]], requires_grad=True)
    b = Tensor([3.0, 4.0, 5.0], requires_grad=True)
    product = a * b
    assert product.tolist() == [[3.0, 4.0, 5.0], [6.0, 8.0, 10.0]]
    product.sum().backward()
    assert a.grad is not None and b.grad is not None
    assert a.grad.tolist() == [[12.0], [12.0]]
    assert b.grad.tolist() == [3.0, 3.0, 3.0]


def test_unary_ops() -> None:
    x = Tensor([0.5, 2.0])
    assert x.exp().tolist() == pytest.approx([math.exp(0.5), math.exp(2.0)])
    assert x.log().tolist() == pytest.approx([math.log(0.5), math.log(2.0)])
    assert x.sqrt().tolist() == pytest.approx([math.sqrt(0.5), math.sqrt(2.0)])
    assert x.tanh().tolist() == pytest.approx([math.tanh(0.5), math.tanh(2.0)])
    assert Tensor([-1.0, 3.0]).relu().tolist() == [0.0, 3.0]


def test_matmul() -> None:
    a = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    b = Tensor([[5.0], [6.0]], requires_grad=True)
    y = a @ b
    assert y.tolist() == [[17.0], [39.0]]
    y.sum().backward()
    assert a.grad is not None and b.grad is not None
    assert a.grad.tolist() == [[5.0, 6.0], [5.0, 6.0]]
    assert b.grad.tolist() == [[4.0], [6.0]]


def test_matmul_with_transposes() -> None:
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    assert a.matmul(a, transpose_a=True).tolist() == [[10.0, 14.0], [14.0, 20.0]]
    assert a.matmul(a, transpose_b=True).tolist() == [[5.0, 11.0], [11.0, 25.0]]


def test_shapes() -> None:
    x = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert x.T.tolist() == [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]
    assert x.reshape(3, 2).tolist() == [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    assert x.reshape((6,)).tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]


def test_reductions() -> None:
    x = Tensor([[1.0, 2.0], [3.0, 5.0]])
    assert x.sum().item() == 11.0
    assert x.sum(axis=0).tolist() == [4.0, 7.0]
    assert x.sum(axis=1, keepdims=True).tolist() == [[3.0], [8.0]]
    assert x.mean().item() == 2.75
    assert x.mean(axis=1).tolist() == [1.5, 4.0]
    assert x.logsumexp().tolist()[0] == pytest.approx([math.log(math.e + math.e**2)])


def test_rows() -> None:
    x = Tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], requires_grad=True)
    assert x[1].tolist() == [3.0, 4.0]
    assert x[-1].tolist() == [5.0, 6.0]
    assert x[1:].tolist() == [[3.0, 4.0], [5.0, 6.0]]
    y = x.take([0, 2, 0])
    assert y.tolist() == [[1.0, 2.0], [5.0, 6.0], [1.0, 2.0]]
    y.sum().backward()
    assert x.grad is not None
    assert x.grad.tolist() == [[2.0, 2.0], [0.0, 0.0], [1.0, 1.0]]


def test_concat() -> None:
    a = Tensor([1.0, 2.0], requires_grad=True)
    b = Tensor([3.0], requires_grad=True)
    y = concat([a, b, a])
    assert y.tolist() == [1.0, 2.0, 3.0, 1.0, 2.0]
    (y * y).sum().backward()
    assert a.grad is not None and b.grad is not None
    assert a.grad.tolist() == [4.0, 8.0]
    assert b.grad.tolist() == [6.0]
