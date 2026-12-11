"""Command line interface for shoplearn."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Sequence

from shoplearn.checkpoint import load_checkpoint, save_checkpoint
from shoplearn.errors import ShopLearnError
from shoplearn.runner import evaluate_checkpoint, run_compare, train_new, train_resume

DEFAULT_ALPHA = 0.5
DEFAULT_HALF_LIFE = 50.0
DEFAULT_EPSILON = 0.2


def _parse_int_ge(value: str, minimum: int, name: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{name} must be an integer") from exc
    if parsed < minimum:
        raise argparse.ArgumentTypeError(f"{name} must be >= {minimum}")
    return parsed


def _parse_alpha(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("alpha must be a number") from exc
    if not math.isfinite(parsed) or not (0.0 < parsed <= 1.0):
        raise argparse.ArgumentTypeError("alpha must be in (0, 1]")
    return parsed


def _parse_half_life(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("half-life must be a number or inf") from exc
    if math.isnan(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError("half-life must be > 0 or inf")
    return parsed


def _parse_epsilon(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("epsilon must be a number") from exc
    if not math.isfinite(parsed) or not (0.0 <= parsed <= 1.0):
        raise argparse.ArgumentTypeError("epsilon must be in [0, 1]")
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m shoplearn",
        description="Train, resume, evaluate, and compare shop ordering learners.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    train_p = sub.add_parser("train", help="Train Q-learning or resume from a checkpoint.")
    train_p.add_argument(
        "--fee", required=True, type=lambda s: _parse_int_ge(s, 0, "--fee")
    )
    train_p.add_argument(
        "--days", required=True, type=lambda s: _parse_int_ge(s, 1, "--days")
    )
    train_p.add_argument(
        "--seed", required=True, type=lambda s: _parse_int_ge(s, 0, "--seed")
    )
    train_p.add_argument("--out", required=True, type=Path)
    train_p.add_argument("--resume", default=None, type=Path)
    train_p.add_argument("--alpha", default=None, type=_parse_alpha)
    train_p.add_argument("--half-life", default=None, type=_parse_half_life)
    train_p.add_argument("--epsilon", default=None, type=_parse_epsilon)

    eval_p = sub.add_parser("evaluate", help="Evaluate a saved checkpoint.")
    eval_p.add_argument("file", type=Path)

    cmp_p = sub.add_parser("compare", help="Compare sweep, value iteration, and Q-learning.")
    cmp_p.add_argument(
        "--fee", required=True, type=lambda s: _parse_int_ge(s, 0, "--fee")
    )
    cmp_p.add_argument(
        "--days", required=True, type=lambda s: _parse_int_ge(s, 1, "--days")
    )
    cmp_p.add_argument(
        "--n-seeds", required=True, type=lambda s: _parse_int_ge(s, 2, "--n-seeds")
    )

    return parser


def _check_resume_match(args: argparse.Namespace, ckpt_fee: int, ckpt_seed: int,
                        ckpt_alpha: float, ckpt_half_life: float,
                        ckpt_epsilon: float) -> None:
    if args.fee != ckpt_fee:
        raise ShopLearnError(
            f"--fee ({args.fee}) does not match checkpoint ({ckpt_fee})"
        )
    if args.seed != ckpt_seed:
        raise ShopLearnError(
            f"--seed ({args.seed}) does not match checkpoint ({ckpt_seed})"
        )
    if args.alpha is not None and args.alpha != ckpt_alpha:
        raise ShopLearnError(
            f"--alpha ({args.alpha}) does not match checkpoint ({ckpt_alpha})"
        )
    if args.half_life is not None and args.half_life != ckpt_half_life:
        raise ShopLearnError(
            f"--half-life ({args.half_life}) does not match checkpoint ({ckpt_half_life})"
        )
    if args.epsilon is not None and args.epsilon != ckpt_epsilon:
        raise ShopLearnError(
            f"--epsilon ({args.epsilon}) does not match checkpoint ({ckpt_epsilon})"
        )


def _run_train(args: argparse.Namespace) -> None:
    if args.resume is not None:
        ckpt = load_checkpoint(args.resume)
        _check_resume_match(
            args, ckpt.fee, ckpt.seed, ckpt.alpha, ckpt.half_life, ckpt.epsilon
        )
        updated = train_resume(ckpt, args.days)
        save_checkpoint(args.out, updated)
        return

    alpha = DEFAULT_ALPHA if args.alpha is None else args.alpha
    half_life = DEFAULT_HALF_LIFE if args.half_life is None else args.half_life
    epsilon = DEFAULT_EPSILON if args.epsilon is None else args.epsilon
    ckpt = train_new(args.fee, args.days, args.seed, alpha, half_life, epsilon)
    save_checkpoint(args.out, ckpt)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for ``python -m shoplearn``."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            _run_train(args)
        elif args.command == "evaluate":
            ckpt = load_checkpoint(args.file)
            print(json.dumps(evaluate_checkpoint(ckpt)))
        elif args.command == "compare":
            print(json.dumps(run_compare(args.fee, args.days, args.n_seeds)))
    except ShopLearnError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0
