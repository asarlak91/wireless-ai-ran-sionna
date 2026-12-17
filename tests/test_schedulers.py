import numpy as np
import pytest

from wireless_ai.schedulers import (
    RoundRobin,
    MaxGoodput,
    ProportionalFair,
)


@pytest.mark.parametrize(
    "policy", [RoundRobin, MaxGoodput, ProportionalFair]
)
def test_eligibility(policy):
    s = policy(5)

    selected = s.select(
        [True, False, True, False, True],
        [10, 999, 20, 999, 30],
    )

    assert set(selected) == {0, 2, 4}

    assert s.select([False] * 5, [0] * 5) == []


@pytest.mark.parametrize(
    "policy", [RoundRobin, MaxGoodput, ProportionalFair]
)
def test_resource_limit(policy):
    s = policy(10)

    ids = s.select([True] * 10, list(range(10)))

    assert len(ids) == len(set(ids)) == 3


def test_rr_fairness():
    s = RoundRobin(10)
    counts = np.zeros(10, dtype=int)

    for _ in range(10):
        selected = s.select([True] * 10, [1] * 10)
        counts[selected] += 1

    assert np.all(counts == 3)


def test_max_goodput():
    s = MaxGoodput(4)

    selected = s.select(
        [True] * 4,
        [900, 800, 600, 400],
    )

    assert selected == [0, 1, 2]


def test_pf_history():
    s = ProportionalFair(4, alpha=0.5)

    s.update([1800, 2000, 400, 100])

    selected = s.select(
        [True] * 4,
        [900, 800, 600, 400],
    )

    assert selected == [3, 2, 0]

    before = s.avg.copy()
    s.update([0] * 4)

    np.testing.assert_allclose(s.avg, 0.5 * before)