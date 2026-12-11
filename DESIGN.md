# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| `q` (11x11 Q-table) | Saved | Holds learned values for each stock and order. Training cannot continue without it. |
| `visits` (11x11 counts) | Saved | Needed to compute the step size `alpha / (1 + visits / half_life)`. |
| `state` (current stock) | Saved | The shelf stock at the start of the next day. |
| `env_state` (`stock`, `day`, `rng`) | Saved | Keeps the shop demand stream and 100-day episode day via `InventoryEnv.get_state()`. |
| `agent_rng` (RNG state) | Saved | Keeps the exact random stream for `epsilon_greedy`. |
| `fee`, `seed`, `alpha`, `half_life`, `epsilon`, `gamma` | Saved | Needed to check `--resume` flags and keep the same learning settings. |
| `days_trained` | Saved | Tracks total days across all sessions for `evaluate`. |
| `format_version` | Saved | Lets the loader reject old or unknown file formats cleanly. |
| Legal action mask | Recomputed | Built fast from `ShopParams(order_fixed_cost=fee)`. |
| `optimum`, `score`, `regret` | Recomputed | `evaluate` computes them fast from `fee` (value iteration takes about 0.008 seconds in `compare`). |

Why not save only `fee`, `seed`, and `days` and replay from day 0?
- **Cost:** Replay repeats all old steps on every resume. For example, 3000 days takes about 0.084 seconds per run, and a long run with 1,000,000 days would waste time replaying old days each session. Saving the state takes constant time to load, and resuming only runs the new days.
- **What breaks replay:** If Python, NumPy, or code logic changes later, replay can produce a different table. Saving the exact table and RNG state keeps the learned values safe.

## 2. Tools and storage

- **Checkpoint format:** I chose **JSON** (`json` module). I considered `pickle`. JSON is plain text, safe to load (no code execution risk), easy to read, and Python keeps float64 numbers exact across save and load.
- **Command line library:** I chose **`argparse`** from the Python standard library. I considered `click`. `argparse` needs no extra install and handles types, required flags, and short error messages on `stderr`.
- **Test tool:** I chose **`pytest`** (`9.2.0`). I considered `unittest`. `pytest` needs less code and gives `parametrize`, `tmp_path`, and `monkeypatch`, which makes testing many resume splits and error cases easy.
- **Dependency pinning:** I chose **`requirements.txt`** with exact `==` versions (`numpy==1.26.4`, `pytest==9.2.0`) and `pyproject.toml`. I considered `uv.lock`. `requirements.txt` works in any standard Python 3.12 virtual environment with `pip`.
- **CI:** I chose **GitHub Actions** (`.github/workflows/ci.yml`) on Python 3.12. I considered running tests only by hand. GitHub Actions runs all tests automatically on every push.

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| Missing checkpoint file | Prints a short error to `stderr`, exits with code 1, no traceback, does not write `--out`. | `test_cli_rejects_missing_and_damaged_checkpoint` |
| Damaged or truncated JSON file | Prints a short error to `stderr`, exits with code 1, no traceback. | `test_cli_rejects_missing_and_damaged_checkpoint`, `test_load_rejects_bad_version_and_truncated_file` |
| Wrong `format_version` | Prints an unsupported version error to `stderr`, exits with code 1. | `test_load_rejects_bad_version_and_truncated_file` |
| Missing or out-of-range CLI argument | Prints a short error to `stderr`, exits with code 2, does not write `--out`. | `test_cli_rejects_bad_arguments_without_traceback` |
| Resume flag mismatch (`fee`, `seed`, `alpha`, `half-life`, `epsilon`) | Prints a mismatch error to `stderr`, exits with code 1, does not write `--out`. | `test_cli_rejects_resume_mismatch_and_does_not_write_out` |

**One failure the program does not handle:** If someone opens a checkpoint file and changes a legal `q` number by hand (for example, changing `q[0][0]` to `99999.0` while keeping valid JSON), the program loads it without error. Handling this would take saving a checksum (such as SHA-256) of the checkpoint fields inside the file and checking it on load.

## 4. AI-use declaration

I used an AI coding assistant (Google Antigravity / Gemini) to help write the `shoplearn` package (`learners.py`, `checkpoint.py`, `runner.py`, `cli.py`), the tests in `tests/`, the GitHub Actions file `.github/workflows/ci.yml`, and to draft `README.md` and `DESIGN.md`. I checked every file, ran `pytest` and the `shoplearn` CLI commands locally, and confirmed all outputs and numbers directly from the program.
