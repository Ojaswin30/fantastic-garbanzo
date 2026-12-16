# fantastic-garbanzo

Controlled AI-assisted branching narrative game workspace.

## Packages & Services

- [`packages/director_core`](packages/director_core): Reusable narrative-director Python wrapper library built on `LiteLLM + Instructor` (`StrictDriver`) and `PydanticAI` (`AgenticDriver`).
- [`backend`](backend): FastAPI server exposing `/sessions`, `/turn`, `/clues`, `/save`, and `/load` for Godot 4 / web clients.

## `director_core` Quickstart

```powershell
# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Install director_core in editable mode with dev tools
pip install -e "packages/director_core[dev]"

# Run all offline tests (director_core + FastAPI backend)
pytest packages/director_core/tests backend/tests -m "not live" -v

# Start local FastAPI backend for Godot / web clients
uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000

# Optional: copy .env.example to .env, add a key, and run live smoke tests
Copy-Item .env.example .env
pytest packages/director_core/tests/test_live_smoke.py -m live -v -s

# Run the 3-persona benchmark or interactive CLI playtest
python evals/benchmark_cli.py --mode benchmark
python evals/benchmark_cli.py --mode interactive
```
