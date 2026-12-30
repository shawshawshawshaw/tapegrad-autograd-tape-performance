"""What the framework may spend: part II of docs/CONTRACT.md, measured with the meter of the device."""

from __future__ import annotations

import gc
from collections.abc import Callable, Iterator

import pytest

from tapegrad import SGD, Adam, GradError, Tensor, checkpoint, clip_grad_norm_, concat, grad
from tapegrad.device import budget, meter

N = 500


@pytest.fixture(autouse=True)
def reference_counting_only() -> Iterator[None]:
    gc.collect()
    gc.disable()
    yield
    gc.enable()


def ones(*shape: int, value: float = 1.0, requires_grad: bool = True) -> Tensor:
    data: object = value
    for n in reversed(shape):
        data = [data] * n
    return Tensor(data, requires_grad=requires_grad)


def allocated(action: Callable[[], object]) -> int:
    meter.reset()
    action()
    return meter.allocated


# -- differentiation (9) -----------------------------------------------------------------------


def test_shared_values_are_differentiated_once() -> None:
    x = ones(10)
    y = x
    for _ in range(40):
        y = y + y
    with budget(8 * (40 * 30 + 41 * 10) + 64):
        y.backward(ones(10, requires_grad=False))
    assert x.grad is not None and x.grad.tolist() == [2.0**40] * 10


def test_rows_are_added_without_dense_copies() -> None:
    x = ones(200, 5)
    total = x[0].sum()
    for i in range(1, 200):
        total = total + x[i].sum()
    size = 200 * (5 + 6) + 199 * 3 + (1000 + 1000 + 399)
    meter.reset()
    total.backward()
    assert meter.allocated <= 4 * size + 64
    assert meter.work <= 8 * size + 64


def test_nothing_is_computed_for_inputs_that_are_not_reached() -> None:
    a, b = ones(2, 300), ones(300, 300)
    out = a.matmul(b).sum()
    size = (600 + 600) + (1 + 600) + (600 + 600 + 1)
    meter.reset()
    grad([out], [a])
    assert meter.allocated <= 4 * size + 64


def test_branches_without_an_input_are_neither_used_nor_consumed() -> None:
    a, b = ones(N), ones(N)
    seen: list[int] = []
    side = b.exp()
    side.register_hook(lambda g: seen.append(1))
    out = (a * 2 + side).sum()
    grad([out], [a])
    assert not seen
    side.backward(ones(N, requires_grad=False))
    assert seen == [1]


def test_long_chains() -> None:
    x = ones(1)
    y = x
    for _ in range(5000):
        y = y + 1.0
    y.backward()
    assert x.grad is not None and x.grad.tolist() == [1.0]


def test_ops_are_released_one_by_one() -> None:
    base = meter.live
    x = ones(N)
    y = x
    for _ in range(20):
        y = y.exp() * 0.0
    out = y.sum()
    del y
    left: list[int] = []
    x.register_hook(lambda g: left.append(meter.live - base))
    out.backward()
    # x, its gradient and out are all that is left when x is handled
    assert left[0] <= 2 * N + 1 + 64 + 64


# -- storage (7) -------------------------------------------------------------------------------


def test_views_share_their_value() -> None:
    x = ones(N)
    (x * 2).sum().backward()
    kept: list[object] = []
    meter.reset()
    kept += [x.detach(), x.clone(), x.reshape(N, 1), x.grad]
    assert meter.allocated == meter.work == 0


def test_in_place_changes_copy_only_what_is_shared() -> None:
    x = ones(N, requires_grad=False)
    assert allocated(lambda: x.add_(x)) == 0
    other = x.detach()
    assert allocated(lambda: x.mul_(3.0)) == N
    assert other.tolist() == [2.0] * N
    assert allocated(lambda: x.mul_(3.0)) == 0
    other = x.detach()
    x.fill_(0.0)
    assert other.tolist() == [18.0] * N


def test_ops_save_only_what_they_need() -> None:
    base = meter.live
    x, c = ones(N), ones(N, value=2.0, requires_grad=False)
    y = x * c
    del x
    assert meter.live - base <= 2 * N + 64  # c and the result
    z = y.exp()
    del y, c
    assert meter.live - base <= 2 * N + 64  # the saved c and the result
    z.sum().backward()
    del z
    assert meter.live - base <= 64


def test_in_place_after_recording() -> None:
    x = ones(N, value=3.0)
    out = (x * x).sum()
    x.fill_(0.0)
    out.backward()
    assert x.grad is not None and x.grad.tolist() == [6.0] * N


def test_failed_call_releases_everything() -> None:
    base = meter.live
    x = ones(N)
    y = x.exp()
    out = (y * y).sum()

    def fail(g: Tensor) -> None:
        raise RuntimeError("stop")

    out.register_hook(fail)
    with pytest.raises(RuntimeError):
        out.backward()
    del y
    assert x.grad is None
    assert meter.live - base <= N + 1 + 64


def test_consumed_graph_is_noticed_before_anything_happens() -> None:
    x = ones(3)
    y = x.exp()
    first, second = y.sum(), (y * 2).sum()
    first.backward()
    seen: list[int] = []
    second.register_hook(lambda g: seen.append(1))
    with pytest.raises(GradError):
        second.backward()
    assert not seen


# -- hooks and higher order (3) ----------------------------------------------------------------


def test_changing_the_argument_of_a_hook_changes_nothing_else() -> None:
    x = ones(3)

    def scribble(g: Tensor) -> None:
        g.fill_(7.0)

    x.register_hook(scribble)
    (x * 2).sum().backward()
    assert x.grad is not None and x.grad.tolist() == [2.0] * 3


def test_accumulated_grad_keeps_its_history() -> None:
    x = Tensor([2.0], requires_grad=True)
    for _ in range(2):
        (x * x * x).sum().backward(create_graph=True)
    first = x.grad
    assert first is not None
    (second,) = grad([first.sum()], [x])
    assert second is not None and second.tolist() == [24.0]


def test_seed_is_not_changed() -> None:
    x = ones(3)
    seed = ones(3, requires_grad=False)
    y = x.clone()
    (y + y.clone()).backward(seed)
    assert seed.tolist() == [1.0] * 3
    assert x.grad is not None and x.grad.tolist() == [2.0] * 3


# -- checkpoints (6) ---------------------------------------------------------------------------


def test_checkpoint_keeps_nothing_during_the_first_call() -> None:
    x = ones(N)
    lives: list[int] = []

    def block(t: Tensor) -> Tensor:
        for _ in range(10):
            t = t.exp() * 0.0
        lives.append(meter.live)
        return t

    base = meter.live
    out = checkpoint(block, x)
    assert lives[0] - base <= N + 64
    out.sum().backward()
    assert len(lives) == 2


def test_checkpoint_stops_at_captured_tensors() -> None:
    w = Tensor([3.0], requires_grad=True)
    inner = w * w
    seen: list[object] = []
    inner.register_hook(lambda g: seen.append(g.tolist()))
    x = Tensor([2.0], requires_grad=True)
    out = checkpoint(lambda t: t * inner * w, x) + inner
    out.backward()
    assert seen == [[7.0]]
    assert w.grad is not None and w.grad.tolist() == [6.0 * 7.0 + 18.0]


# -- optimizers (4, 10) ------------------------------------------------------------------------


@pytest.mark.parametrize("make", [lambda p: SGD(p, 0.1, momentum=0.9), lambda p: Adam(p, weight_decay=0.1)])
def test_steps_work_in_place(make: Callable[[list[Tensor]], SGD | Adam]) -> None:
    params = [ones(N) for _ in range(6)]
    optimizer = make(params)
    concat(params).sum().backward()
    optimizer.step()
    optimizer.step()  # until now a state may have held the value of a grad
    meter.reset()
    before = meter.live
    optimizer.step()
    assert meter.peak - before <= 2 * N + 64
    assert meter.live == before


def test_adam_does_not_count_steps_without_grad() -> None:
    p = ones(1)
    optimizer = Adam([p])
    p.sum().backward()
    optimizer.step()
    optimizer.zero_grad()
    optimizer.step()
    assert optimizer.state_dict()["state"][0]["t"] == 1


def test_clipping_leaves_other_holders_alone() -> None:
    p = ones(4)
    (p * 2).sum().backward()
    before = p.grad
    assert clip_grad_norm_([p], 1.0) == pytest.approx(4.0)
    assert before is not None and before.tolist() == [2.0] * 4
    assert p.grad is not None and p.grad.tolist() == pytest.approx([0.5] * 4)
