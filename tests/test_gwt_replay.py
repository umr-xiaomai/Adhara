"""Training-memory invariants; no claim about downstream learning quality."""

import math

import pytest
import torch

from adhara_core.replay import ErrorReplayMemory


def memory(seed=17):
    result = ErrorReplayMemory(4, seed=seed, decay=0.5)
    for item, loss in enumerate((0.1, 0.2, 0.3, 0.4)):
        result.observe(item, loss)
    return result


def test_capacity_fifo_and_scalar_ema():
    result = memory()
    result.observe(0, torch.tensor(0.9).detach())
    assert result.ids == (0, 1, 2, 3)
    assert result._errors[0] == pytest.approx(0.5)
    result.observe(4, 0.2)
    assert result.ids == (1, 2, 3, 4)
    assert len(result) == result.capacity
    assert all(isinstance(x, float) for x in result._errors.values())
    assert result._errors[4] == 0.2


def test_probabilities_ranks_ties_and_scale_invariance():
    result = memory()
    p = result.probabilities()
    assert math.isclose(sum(p.values()), 1.0)
    assert p[0] < p[1] < p[2] < p[3]
    assert min(p.values()) >= result.uniform_mix / len(result)
    other = ErrorReplayMemory(4)
    for item, loss in enumerate((1.0, 2.0, 3.0, 4.0)):
        other.observe(item, loss)
    assert p == other.probabilities()
    tied = ErrorReplayMemory(3)
    for item in range(3):
        tied.observe(item, 1.0)
    assert len(set(tied.probabilities().values())) == 1


def test_ablation_marginal_distribution_and_repeatability():
    result = memory()
    assert result.probabilities("uniform") == dict.fromkeys(range(4), 0.25)
    assert sorted(result.probabilities("shuffled").values()) == sorted(result.probabilities().values())
    for mode in ("uniform", "priority", "shuffled"):
        a, b = memory(), memory()
        assert [a.sample(2, mode=mode) for _ in range(8)] == [b.sample(2, mode=mode) for _ in range(8)]
        assert len(set(a.sample(4, mode=mode))) == 4


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.1])
def test_invalid_observation_does_not_evict(value):
    result = memory()
    with pytest.raises(ValueError):
        result.observe(5, value)
    assert result.ids == (0, 1, 2, 3)


def test_invalid_options_and_empty_sampling():
    for kwargs in (dict(capacity=0), dict(capacity=True), dict(capacity=2, decay=1),
                   dict(capacity=2, uniform_mix=0)):
        with pytest.raises(ValueError):
            ErrorReplayMemory(**kwargs)
    result = ErrorReplayMemory(2)
    assert result.sample(0) == []
    with pytest.raises(ValueError):
        result.sample(1)
    result.observe(0, 1)
    with pytest.raises(ValueError):
        result.sample(1, mode="missing")
