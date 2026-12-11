"""Training, resuming, evaluation, and strategy comparison."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from lab08_core import (
    InventoryEnv,
    ShopParams,
    compare_strategies,
    greedy_policy,
    legal_mask,
    run_value_iteration,
    score_policy,
)
from shoplearn import GAMMA
from shoplearn.checkpoint import CheckpointData
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


def _step_days(
    env: InventoryEnv,
    mask: np.ndarray,
    q: np.ndarray,
    visits: np.ndarray,
    agent_rng: np.random.Generator,
    state: int,
    days: int,
    alpha: float,
    half_life: float,
    epsilon: float,
) -> int:
    for _ in range(days):
        action = int(epsilon_greedy(q, state, epsilon, mask, agent_rng))
        next_state, reward, terminated, truncated, _ = env.step(action)
        step_size = alpha / (1.0 + visits[state, action] / half_life)
        visits[state, action] += 1
        q_update(q, state, action, reward, next_state, step_size, GAMMA, mask)
        state = next_state
        if terminated or truncated:
            state, _ = env.reset()
    return state


def train_new(
    fee: int,
    days: int,
    seed: int,
    alpha: float,
    half_life: float,
    epsilon: float,
) -> CheckpointData:
    """Start a new Q-learning session and train for ``days`` days."""
    params = ShopParams(order_fixed_cost=fee)
    env_seed, agent_seed = np.random.SeedSequence(seed).spawn(2)
    agent_rng = np.random.default_rng(agent_seed)
    env = InventoryEnv(params)
    mask = legal_mask(params)
    q = np.zeros(mask.shape, dtype=np.float64)
    q[~mask] = -np.inf
    visits = np.zeros(mask.shape, dtype=np.float64)
    state, _ = env.reset(seed=env_seed)

    state = _step_days(
        env, mask, q, visits, agent_rng, state, days, alpha, half_life, epsilon
    )
    return CheckpointData(
        fee=fee,
        seed=seed,
        alpha=alpha,
        half_life=half_life,
        epsilon=epsilon,
        days_trained=days,
        state=state,
        q=q,
        visits=visits,
        env_state=env.get_state(),
        agent_rng_state=agent_rng.bit_generator.state,
    )


def train_resume(ckpt: CheckpointData, days: int) -> CheckpointData:
    """Continue Q-learning from a saved checkpoint for ``days`` more days."""
    params = ShopParams(order_fixed_cost=ckpt.fee)
    mask = legal_mask(params)
    env = InventoryEnv(params)
    env.set_state(ckpt.env_state)
    agent_rng = np.random.default_rng(0)
    agent_rng.bit_generator.state = ckpt.agent_rng_state

    q = ckpt.q.copy()
    visits = ckpt.visits.copy()
    state = _step_days(
        env,
        mask,
        q,
        visits,
        agent_rng,
        ckpt.state,
        days,
        ckpt.alpha,
        ckpt.half_life,
        ckpt.epsilon,
    )
    return CheckpointData(
        fee=ckpt.fee,
        seed=ckpt.seed,
        alpha=ckpt.alpha,
        half_life=ckpt.half_life,
        epsilon=ckpt.epsilon,
        days_trained=ckpt.days_trained + days,
        state=state,
        q=q,
        visits=visits,
        env_state=env.get_state(),
        agent_rng_state=agent_rng.bit_generator.state,
    )


def q_sha256(q: np.ndarray) -> str:
    """Return SHA-256 hex digest of the Q-table as little-endian float64."""
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def evaluate_checkpoint(ckpt: CheckpointData) -> dict[str, Any]:
    """Evaluate a checkpoint against value iteration."""
    params = ShopParams(order_fixed_cost=ckpt.fee)
    mask = legal_mask(params)
    policy = greedy_policy(ckpt.q, mask, "Q-learning")
    score = score_policy(params, policy, GAMMA)
    optimum = run_value_iteration(params, GAMMA, bellman_backup).score
    orders = [int(x) for x in policy.probs.argmax(axis=1)]
    return {
        "days_trained": ckpt.days_trained,
        "fee": ckpt.fee,
        "seed": ckpt.seed,
        "score": score,
        "optimum": optimum,
        "regret": optimum - score,
        "policy": orders,
        "q_sha256": q_sha256(ckpt.q),
    }


def run_compare(fee: int, days: int, n_seeds: int) -> dict[str, Any]:
    """Compare order-up-to sweep, value iteration, and Q-learning."""
    params = ShopParams(order_fixed_cost=fee)
    seeds = tuple(range(n_seeds))
    cmp = compare_strategies(
        params,
        GAMMA,
        backup=bellman_backup,
        choose_action=epsilon_greedy,
        update=q_update,
        q_steps=days,
        seeds=seeds,
    )
    return {
        "fee": fee,
        "days": days,
        "n_seeds": n_seeds,
        "optimum": cmp.optimum,
        "routes": cmp.rows(),
    }
