# fantastic-garbanzo

Controlled AI-assisted branching narrative game workspace.

## Packages

- [`packages/director_core`](packages/director_core): Reusable narrative-director Python wrapper library built on `LiteLLM + Instructor` (`StrictDriver`) and `PydanticAI` (`AgenticDriver`).

## `director_core` Quickstart

```powershell
# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Install director_core in editable mode with dev tools
pip install -e "packages/director_core[dev]"

# Run offline tests
pytest packages/director_core/tests -m "not live" -v

# Optional: copy .env.example to .env, add a key, and run live smoke tests
Copy-Item .env.example .env
pytest packages/director_core/tests/test_live_smoke.py -m live -v -s

# Run the 3-persona benchmark or interactive CLI playtest
python evals/benchmark_cli.py --mode benchmark
python evals/benchmark_cli.py --mode interactive
```
