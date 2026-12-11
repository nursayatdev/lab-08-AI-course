"""Value iteration and Q-learning functions for the shop."""

from __future__ import annotations

import numpy as np


def bellman_backup(
    p_next: np.ndarray,
    reward: np.ndarray,
    mask: np.ndarray,
    v: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """Compute one Bellman lookahead step for all state-action pairs."""
    expected_next = np.einsum("ast,t->sa", p_next, v)
    q = reward + gamma * expected_next
    return np.where(mask, q, -np.inf)


def epsilon_greedy(
    q: np.ndarray,
    state: int,
    epsilon: float,
    mask: np.ndarray,
    rng: np.random.Generator,
) -> int:
    """Pick a random legal order with chance epsilon, or the best legal order."""
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal))
    best_idx = int(np.argmax(q[state, legal]))
    return int(legal[best_idx])


def q_update(
    q: np.ndarray,
    state: int,
    action: int,
    reward: float,
    next_state: int,
    alpha: float,
    gamma: float,
    mask: np.ndarray,
) -> None:
    """Update Q[state, action] in place from one day of experience."""
    best_next = float(np.max(q[next_state, mask[next_state]]))
    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])
