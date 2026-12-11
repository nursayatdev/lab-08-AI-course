# shoplearn — Shop Ordering Learner

A small Python program for Lab 08. It learns how many items a shop should order each morning using Q-learning, saves its state to a file, and continues later from the exact same point.

## Requirements

- Python 3.12
- Dependencies listed in `requirements.txt`

## Setup

Clone the repository and install the pinned packages in a fresh virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## How to run

Run all commands from the root folder of the repository.

### 1. Train a new learner

```bash
python -m shoplearn train --fee 200 --days 1000 --seed 0 --out model.json
```

Optional flags: `--alpha` (default `0.5`), `--half-life` (default `50`), `--epsilon` (default `0.2`).

### 2. Resume training

Continue from `model.json` for 2000 more days without replaying the first 1000 days:

```bash
python -m shoplearn train --fee 200 --days 2000 --seed 0 --resume model.json --out model.json
```

`--fee` and `--seed` must match the saved file.

### 3. Evaluate the saved policy

```bash
python -m shoplearn evaluate model.json
```

Example output after 3000 days:

```json
{"days_trained": 3000, "fee": 200, "seed": 0, "score": 5432.083278649932, "optimum": 6065.478214693592, "regret": 633.39493604366, "policy": [5, 6, 0, 0, 3, 0, 0, 0, 0, 0, 0], "q_sha256": "4f2ac755e264f344c307850fb76e1e3117f0dba68d107bd7dea6d772be812180"}
```

### 4. Compare all three routes

```bash
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

## Run tests

```bash
python -m pytest -v
```

## Files

- `lab08_core.py` — supplied shop environment and evaluation helpers
- `shoplearn/learners.py` — `bellman_backup`, `epsilon_greedy`, `q_update`
- `shoplearn/checkpoint.py` — save, load, and check checkpoint files
- `shoplearn/runner.py` — train, resume, evaluate, and compare logic
- `shoplearn/cli.py` — command line interface and error checks
- `tests/` — unit tests and CLI tests
- `.github/workflows/ci.yml` — runs `pytest` on every push
