"""Tests for shoplearn.learners."""

import numpy as np

from lab08_core import (
    ShopParams,
    check_bellman_backup,
    check_q_learning,
    legal_mask,
    run_value_iteration,
)
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


def test_core_bellman_check() -> None:
    check_bellman_backup(bellman_backup)


def test_core_q_learning_check() -> None:
    check_q_learning(epsilon_greedy, q_update)


def test_epsilon_greedy_breaks_ties_to_smaller_order() -> None:
    params = ShopParams()
    mask = legal_mask(params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    rng = np.random.default_rng(123)
    assert epsilon_greedy(q, 4, 0.0, mask, rng) == 0


def test_value_iteration_converges_with_fee() -> None:
    params = ShopParams(order_fixed_cost=200)
    result = run_value_iteration(params, 0.95, bellman_backup)
    assert result.score > 0.0
