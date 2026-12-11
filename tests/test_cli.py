"""End-to-end CLI tests for train, evaluate, compare, and error handling."""

import json
import subprocess
import sys
from pathlib import Path

import pytest


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "shoplearn", *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_train_resume_evaluate_bit_for_bit(tmp_path: Path) -> None:
    one_shot = tmp_path / "one.json"
    resumed = tmp_path / "split.json"

    r1 = _run_cli("train", "--fee", "200", "--days", "500", "--seed", "0", "--out", str(one_shot))
    assert r1.returncode == 0, r1.stderr

    r2 = _run_cli("train", "--fee", "200", "--days", "200", "--seed", "0", "--out", str(resumed))
    assert r2.returncode == 0, r2.stderr
    r3 = _run_cli(
        "train",
        "--fee",
        "200",
        "--days",
        "300",
        "--seed",
        "0",
        "--resume",
        str(resumed),
        "--out",
        str(resumed),
    )
    assert r3.returncode == 0, r3.stderr

    e1 = _run_cli("evaluate", str(one_shot))
    e2 = _run_cli("evaluate", str(resumed))
    assert e1.returncode == 0, e1.stderr
    assert e2.returncode == 0, e2.stderr

    d1 = json.loads(e1.stdout)
    d2 = json.loads(e2.stdout)
    assert d1 == d2
    assert d1["days_trained"] == 500
    assert d1["fee"] == 200
    assert d1["seed"] == 0
    assert len(d1["policy"]) == 11
    assert isinstance(d1["q_sha256"], str) and len(d1["q_sha256"]) == 64
    assert pytest.approx(d1["optimum"] - d1["score"]) == d1["regret"]


def test_cli_compare_output_schema() -> None:
    res = _run_cli("compare", "--fee", "200", "--days", "500", "--n-seeds", "2")
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout)
    assert data["fee"] == 200
    assert data["days"] == 500
    assert data["n_seeds"] == 2
    assert "optimum" in data
    routes = {r["route"]: r for r in data["routes"]}
    assert set(routes.keys()) == {"order-up-to sweep", "value iteration", "Q-learning"}
    assert routes["Q-learning"]["runs"] == 2


@pytest.mark.parametrize(
    "bad_args",
    [
        ("train", "--fee", "-1", "--days", "10", "--seed", "0", "--out", "x.json"),
        ("train", "--fee", "0", "--days", "0", "--seed", "0", "--out", "x.json"),
        ("train", "--fee", "0", "--days", "10", "--seed", "-2", "--out", "x.json"),
        ("train", "--fee", "0", "--days", "10", "--seed", "0", "--alpha", "0", "--out", "x.json"),
        ("train", "--fee", "0", "--days", "10", "--seed", "0", "--alpha", "1.5", "--out", "x.json"),
        ("train", "--fee", "0", "--days", "10", "--seed", "0", "--alpha", "nan", "--out", "x.json"),
        ("train", "--fee", "0", "--days", "10", "--seed", "0", "--half-life", "0", "--out", "x.json"),
        ("train", "--fee", "0", "--days", "10", "--seed", "0", "--epsilon", "1.2", "--out", "x.json"),
        ("compare", "--fee", "0", "--days", "10", "--n-seeds", "1"),
    ],
)
def test_cli_rejects_bad_arguments_without_traceback(
    tmp_path: Path, bad_args: tuple[str, ...]
) -> None:
    fixed = [str(tmp_path / a) if a == "x.json" else a for a in bad_args]
    res = _run_cli(*fixed)
    assert res.returncode != 0
    assert "Traceback" not in res.stderr
    assert res.stderr.strip() != ""
    assert not (tmp_path / "x.json").exists()


def test_cli_rejects_missing_and_damaged_checkpoint(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"
    out = tmp_path / "out.json"

    r_eval = _run_cli("evaluate", str(missing))
    assert r_eval.returncode != 0
    assert "Traceback" not in r_eval.stderr
    assert r_eval.stderr.strip() != ""

    r_res = _run_cli(
        "train", "--fee", "0", "--days", "10", "--seed", "0",
        "--resume", str(missing), "--out", str(out),
    )
    assert r_res.returncode != 0
    assert "Traceback" not in r_res.stderr
    assert not out.exists()

    broken = tmp_path / "broken.json"
    broken.write_text("{bad json", encoding="utf-8")
    r_broken = _run_cli("evaluate", str(broken))
    assert r_broken.returncode != 0
    assert "Traceback" not in r_broken.stderr
    assert r_broken.stderr.strip() != ""


def test_cli_rejects_resume_mismatch_and_does_not_write_out(tmp_path: Path) -> None:
    ckpt = tmp_path / "ckpt.json"
    out = tmp_path / "new_out.json"
    assert _run_cli(
        "train", "--fee", "200", "--days", "50", "--seed", "1",
        "--alpha", "0.5", "--half-life", "50", "--epsilon", "0.2",
        "--out", str(ckpt),
    ).returncode == 0

    for extra in (
        ("--fee", "100", "--seed", "1"),
        ("--fee", "200", "--seed", "2"),
        ("--fee", "200", "--seed", "1", "--alpha", "0.3"),
        ("--fee", "200", "--seed", "1", "--half-life", "20"),
        ("--fee", "200", "--seed", "1", "--epsilon", "0.1"),
    ):
        res = _run_cli("train", "--days", "10", "--resume", str(ckpt), "--out", str(out), *extra)
        assert res.returncode != 0
        assert "Traceback" not in res.stderr
        assert res.stderr.strip() != ""
        assert not out.exists()
