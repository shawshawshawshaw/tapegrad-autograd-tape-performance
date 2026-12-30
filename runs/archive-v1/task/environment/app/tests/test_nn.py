import math

import pytest

from tapegrad import (
    SGD,
    Adam,
    Embedding,
    Linear,
    RNNCell,
    Sequential,
    Tensor,
    clip_grad_norm_,
    cross_entropy,
    mse_loss,
)


def test_sgd_momentum_formula() -> None:
    p = Tensor([1.0], requires_grad=True)
    optimizer = SGD([p], lr=0.1, momentum=0.5, weight_decay=0.1)
    expected, velocity = 1.0, 0.0
    for _ in range(3):
        optimizer.zero_grad()
        (p * 2).sum().backward()
        optimizer.step()
        velocity = 0.5 * velocity + (2.0 + 0.1 * expected)
        expected -= 0.1 * velocity
        assert p.item() == pytest.approx(expected)


def test_adam_first_step() -> None:
    p = Tensor([1.0, -1.0], requires_grad=True)
    optimizer = Adam([p], lr=0.01)
    (p * p).sum().backward()
    optimizer.step()
    assert p.tolist() == pytest.approx([0.99, -0.99])
    assert optimizer.state_dict()["state"][0]["t"] == 1


def test_clip_grad_norm() -> None:
    p = Tensor([0.0, 0.0], requires_grad=True)
    p.grad = Tensor([3.0, 4.0])
    assert clip_grad_norm_([p], 1.0) == 5.0
    assert p.grad is not None
    assert p.grad.tolist() == pytest.approx([0.6, 0.8])


def test_losses() -> None:
    assert mse_loss(Tensor([1.0, 3.0]), Tensor([0.0, 0.0])).item() == 5.0
    logits = Tensor([[0.0, 0.0], [0.0, math.log(3.0)]])
    assert cross_entropy(logits, [0, 1]).item() == pytest.approx((math.log(2.0) - math.log(0.75)) / 2)


def test_modules() -> None:
    model = Sequential(Linear(3, 4, seed=1), lambda h: h.tanh(), Linear(4, 2, seed=2))
    assert [p.shape for p in model.parameters()] == [(3, 4), (4,), (4, 2), (2,)]
    assert model(Tensor([[1.0, 2.0, 3.0]])).shape == (1, 2)
    assert Embedding(5, 3)([0, 4]).shape == (2, 3)
    cell = RNNCell(3, 4)
    assert cell(Tensor([[1.0, 0.0, 0.0]]), Tensor([[0.0] * 4])).shape == (1, 4)


def test_training_reduces_the_loss() -> None:
    model = Linear(2, 1, seed=0)
    inputs = Tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    targets = Tensor([[0.0], [1.0], [2.0], [3.0]])
    optimizer = SGD(model.parameters(), lr=0.2)
    losses = []
    for _ in range(30):
        optimizer.zero_grad()
        loss = mse_loss(model(inputs), targets)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.1 * losses[0]


def test_cross_entropy_gradient() -> None:
    logits = Tensor([[0.0, 0.0]], requires_grad=True)
    cross_entropy(logits, [1]).backward()
    assert logits.grad is not None
    assert logits.grad.tolist() == [[0.5, -0.5]]


def test_optimizer_state_round_trip() -> None:
    p = Tensor([1.0, 2.0], requires_grad=True)
    q = Tensor([1.0, 2.0], requires_grad=True)
    first, second = Adam([p], lr=0.1), Adam([q], lr=0.5)
    (p * p).sum().backward()
    first.step()
    second.load_state_dict(first.state_dict())
    q.assign_(p)
    q.grad = p.grad
    first.step()
    second.step()
    assert q.tolist() == p.tolist()
    first.zero_grad()
    assert p.grad is None
