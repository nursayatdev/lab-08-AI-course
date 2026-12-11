"""Tests for checkpoint persistence and bit-for-bit Q-learning resume."""

import json
from pathlib import Path

import numpy as np
import pytest

from lab08_core import ShopParams, greedy_policy, legal_mask, run_q_learning
from shoplearn import GAMMA
from shoplearn.checkpoint import FORMAT_VERSION, load_checkpoint, save_checkpoint
from shoplearn.errors import ShopLearnError
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.runner import q_sha256, train_new, train_resume


def test_train_matches_run_q_learning_exactly() -> None:
    params = ShopParams(order_fixed_cost=200)
    ref = run_q_learning(
        params,
        GAMMA,
        n_steps=450,
        seed=7,
        choose_action=epsilon_greedy,
        update=q_update,
        alpha=0.5,
        alpha_half_life=50.0,
        epsilon=0.2,
    )
    ckpt = train_new(fee=200, days=450, seed=7, alpha=0.5, half_life=50.0, epsilon=0.2)
    policy = greedy_policy(ckpt.q, legal_mask(params), "Q-learning")
    assert np.array_equal(policy.probs, ref.policy.probs)


@pytest.mark.parametrize("split_a,split_b", [(1, 249), (100, 150), (99, 1), (137, 263)])
def test_resume_matches_single_run_bit_for_bit(
    tmp_path: Path, split_a: int, split_b: int
) -> None:
    total = split_a + split_b
    one_shot = train_new(
        fee=200, days=total, seed=3, alpha=0.4, half_life=50.0, epsilon=0.2
    )

    path = tmp_path / "ckpt.json"
    part_a = train_new(
        fee=200, days=split_a, seed=3, alpha=0.4, half_life=50.0, epsilon=0.2
    )
    save_checkpoint(path, part_a)
    loaded = load_checkpoint(path)
    part_b = train_resume(loaded, days=split_b)

    assert part_b.days_trained == total
    assert np.array_equal(part_b.q, one_shot.q)
    assert q_sha256(part_b.q) == q_sha256(one_shot.q)


def test_resume_does_not_replay_earlier_days(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "ckpt.json"
    first = train_new(
        fee=100, days=300, seed=1, alpha=0.5, half_life=50.0, epsilon=0.2
    )
    save_checkpoint(path, first)
    loaded = load_checkpoint(path)

    import shoplearn.runner as runner_mod

    calls = 0
    real_update = runner_mod.q_update

    def counted_update(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_update(*args, **kwargs)

    monkeypatch.setattr(runner_mod, "q_update", counted_update)
    resumed = train_resume(loaded, days=25)
    assert calls == 25
    assert resumed.days_trained == 325


def test_multi_session_with_inf_half_life(tmp_path: Path) -> None:
    one_shot = train_new(
        fee=0, days=250, seed=5, alpha=0.3, half_life=float("inf"), epsilon=0.1
    )
    path = tmp_path / "inf.json"
    ckpt = train_new(
        fee=0, days=80, seed=5, alpha=0.3, half_life=float("inf"), epsilon=0.1
    )
    for step_days in (70, 100):
        save_checkpoint(path, ckpt)
        ckpt = train_resume(load_checkpoint(path), days=step_days)
    assert q_sha256(ckpt.q) == q_sha256(one_shot.q)


def test_load_rejects_bad_version_and_truncated_file(tmp_path: Path) -> None:
    path = tmp_path / "ckpt.json"
    ckpt = train_new(fee=0, days=10, seed=0, alpha=0.5, half_life=50.0, epsilon=0.2)
    save_checkpoint(path, ckpt)

    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["format_version"] = FORMAT_VERSION + 1
    bad_ver = tmp_path / "bad_ver.json"
    bad_ver.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ShopLearnError, match="version"):
        load_checkpoint(bad_ver)

    truncated = tmp_path / "trunc.json"
    truncated.write_text(path.read_text(encoding="utf-8")[:40], encoding="utf-8")
    with pytest.raises(ShopLearnError, match="damaged"):
        load_checkpoint(truncated)
