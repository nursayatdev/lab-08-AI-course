"""Save and load Q-learning checkpoints as JSON."""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask
from shoplearn import GAMMA
from shoplearn.errors import ShopLearnError

FORMAT_VERSION = 1
REQUIRED_KEYS = {
    "format_version",
    "gamma",
    "fee",
    "seed",
    "alpha",
    "half_life",
    "epsilon",
    "days_trained",
    "state",
    "q",
    "visits",
    "env_state",
    "agent_rng",
}


@dataclass
class CheckpointData:
    """All data needed to resume training or evaluate a saved policy."""

    fee: int
    seed: int
    alpha: float
    half_life: float
    epsilon: float
    days_trained: int
    state: int
    q: np.ndarray
    visits: np.ndarray
    env_state: dict[str, Any]
    agent_rng_state: dict[str, Any]


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"invalid JSON constant: {value}")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _encode_q(q: np.ndarray, mask: np.ndarray) -> list[list[float | None]]:
    rows: list[list[float | None]] = []
    for s in range(q.shape[0]):
        row: list[float | None] = []
        for a in range(q.shape[1]):
            row.append(float(q[s, a]) if mask[s, a] else None)
        rows.append(row)
    return rows


def _decode_q(raw_q: Any, mask: np.ndarray) -> np.ndarray:
    n_states, n_actions = mask.shape
    if not isinstance(raw_q, list) or len(raw_q) != n_states:
        raise ShopLearnError("checkpoint 'q' table has wrong shape")
    q = np.full((n_states, n_actions), -np.inf, dtype=np.float64)
    for s, row in enumerate(raw_q):
        if not isinstance(row, list) or len(row) != n_actions:
            raise ShopLearnError("checkpoint 'q' table has wrong row size")
        for a, val in enumerate(row):
            if mask[s, a]:
                if not _is_finite_number(val):
                    raise ShopLearnError("checkpoint 'q' has invalid value on legal action")
                q[s, a] = float(val)
            else:
                if val is not None:
                    raise ShopLearnError("checkpoint 'q' has non-null value on illegal action")
    return q


def _decode_visits(raw_visits: Any, shape: tuple[int, int]) -> np.ndarray:
    n_states, n_actions = shape
    if not isinstance(raw_visits, list) or len(raw_visits) != n_states:
        raise ShopLearnError("checkpoint 'visits' table has wrong shape")
    visits = np.zeros((n_states, n_actions), dtype=np.float64)
    for s, row in enumerate(raw_visits):
        if not isinstance(row, list) or len(row) != n_actions:
            raise ShopLearnError("checkpoint 'visits' table has wrong row size")
        for a, val in enumerate(row):
            if not _is_finite_number(val) or float(val) < 0.0:
                raise ShopLearnError("checkpoint 'visits' has invalid count")
            visits[s, a] = float(val)
    return visits


def save_checkpoint(path: Path, data: CheckpointData) -> None:
    """Write checkpoint atomically so failed writes do not damage existing files."""
    if path.exists() and path.is_dir():
        raise ShopLearnError(f"output path is a directory: {path}")
    params = ShopParams(order_fixed_cost=data.fee)
    mask = legal_mask(params)
    payload = {
        "format_version": FORMAT_VERSION,
        "gamma": GAMMA,
        "fee": int(data.fee),
        "seed": int(data.seed),
        "alpha": float(data.alpha),
        "half_life": "inf" if math.isinf(data.half_life) else float(data.half_life),
        "epsilon": float(data.epsilon),
        "days_trained": int(data.days_trained),
        "state": int(data.state),
        "q": _encode_q(data.q, mask),
        "visits": [[int(v) for v in row] for row in data.visits],
        "env_state": data.env_state,
        "agent_rng": data.agent_rng_state,
    }
    tmp_path: Path | None = None
    try:
        parent = path.parent if str(path.parent) else Path(".")
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=parent,
            prefix=".shoplearn_",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            json.dump(payload, handle, allow_nan=False, separators=(",", ":"))
        os.replace(tmp_path, path)
    except OSError as exc:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise ShopLearnError(f"cannot write checkpoint '{path}': {exc}") from exc


def load_checkpoint(path: Path) -> CheckpointData:
    """Read and validate a checkpoint file."""
    if not path.exists():
        raise ShopLearnError(f"checkpoint file not found: {path}")
    if not path.is_file():
        raise ShopLearnError(f"checkpoint path is not a file: {path}")
    try:
        text = path.read_text(encoding="utf-8")
        raw = json.loads(text, parse_constant=_reject_json_constant)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ShopLearnError(f"damaged or unreadable checkpoint '{path}': {exc}") from exc

    if not isinstance(raw, dict):
        raise ShopLearnError("checkpoint root must be a JSON object")
    missing = REQUIRED_KEYS - set(raw.keys())
    if missing:
        raise ShopLearnError(f"checkpoint is missing fields: {sorted(missing)}")

    version = raw["format_version"]
    if not _is_int(version) or version != FORMAT_VERSION:
        raise ShopLearnError(f"unsupported checkpoint format version: {version!r}")

    gamma = raw["gamma"]
    if not _is_finite_number(gamma) or float(gamma) != GAMMA:
        raise ShopLearnError(f"unsupported gamma in checkpoint: {gamma!r}")

    fee = raw["fee"]
    seed = raw["seed"]
    days_trained = raw["days_trained"]
    if not _is_int(fee) or fee < 0:
        raise ShopLearnError("checkpoint 'fee' must be an integer >= 0")
    if not _is_int(seed) or seed < 0:
        raise ShopLearnError("checkpoint 'seed' must be an integer >= 0")
    if not _is_int(days_trained) or days_trained < 1:
        raise ShopLearnError("checkpoint 'days_trained' must be an integer >= 1")

    alpha = raw["alpha"]
    if not _is_finite_number(alpha) or not (0.0 < float(alpha) <= 1.0):
        raise ShopLearnError("checkpoint 'alpha' must be in (0, 1]")

    raw_hl = raw["half_life"]
    if raw_hl == "inf":
        half_life = float("inf")
    elif _is_finite_number(raw_hl) and float(raw_hl) > 0.0:
        half_life = float(raw_hl)
    else:
        raise ShopLearnError("checkpoint 'half_life' must be > 0 or 'inf'")

    epsilon = raw["epsilon"]
    if not _is_finite_number(epsilon) or not (0.0 <= float(epsilon) <= 1.0):
        raise ShopLearnError("checkpoint 'epsilon' must be in [0, 1]")

    params = ShopParams(order_fixed_cost=fee)
    mask = legal_mask(params)

    state = raw["state"]
    if not _is_int(state) or not (0 <= state <= params.capacity):
        raise ShopLearnError("checkpoint 'state' is out of range")

    q = _decode_q(raw["q"], mask)
    visits = _decode_visits(raw["visits"], mask.shape)

    env_state = raw["env_state"]
    if not isinstance(env_state, dict):
        raise ShopLearnError("checkpoint 'env_state' must be an object")
    env = InventoryEnv(params)
    try:
        env.set_state(env_state)
    except ValueError as exc:
        raise ShopLearnError(f"checkpoint has invalid env_state: {exc}") from exc
    if env_state.get("stock") != state or env_state.get("rng") is None:
        raise ShopLearnError("checkpoint 'env_state' does not match 'state'")

    agent_rng_state = raw["agent_rng"]
    if not isinstance(agent_rng_state, dict):
        raise ShopLearnError("checkpoint 'agent_rng' must be an object")
    try:
        rng = np.random.default_rng(0)
        rng.bit_generator.state = agent_rng_state
    except (TypeError, ValueError, KeyError, OverflowError) as exc:
        raise ShopLearnError(f"checkpoint has invalid agent_rng: {exc}") from exc

    return CheckpointData(
        fee=fee,
        seed=seed,
        alpha=float(alpha),
        half_life=half_life,
        epsilon=float(epsilon),
        days_trained=days_trained,
        state=state,
        q=q,
        visits=visits,
        env_state=env_state,
        agent_rng_state=agent_rng_state,
    )
