# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

ModelHarbor is a self-hosted AI model inventory dashboard. It has two halves that talk over HTTP:

- **`backend/`**: a FastAPI + SQLite server that runs in Docker on a NAS (port 8096). It serves the API and a vanilla-JS PWA dashboard (`backend/app/static/`, no build step).
- **`agent/`**: Python scripts that run on the user's PC (Windows or Linux). They scan ComfyUI model folders, the llama.cpp models folder and the local LLM servers (Ollama, Lemonade, LM Studio, Unsloth, and llama-server in router mode), upload the inventory, and carry out jobs the dashboard queues.

User-facing behaviour is documented in `README.md` and `docs/*.md`. Keep those docs in step when behaviour changes. `docs/superpowers/` holds design specs and plans.

## Commands

Run all commands from the repository root. The tests import `backend.app.*` as a package and `agent.*` from the root.

```bash
pip install -r backend/requirements.txt -r agent/requirements.txt pytest httpx   # same as CI
python -m pytest -q                                   # full suite (there is no linter)
node --check backend/app/static/app.js && node --check backend/app/static/sw.js   # CI's only frontend check (syntax)
python -m pytest tests/test_downloads.py -q           # one file
python -m pytest tests/test_api.py::test_health -q    # one test

# Run the server locally (the DB defaults to /data/..., so override it)
MODELHARBOR_DB=./dev.sqlite3 MODELHARBOR_AGENT_TOKEN=dev MODELHARBOR_SOURCE_CHECKS=0 \
  uvicorn backend.app.main:app --port 8096

# Agent (config: %APPDATA%\ModelHarbor\agent.json on Windows, ~/.config/ModelHarbor/agent.json on Linux; see agent/config.example.json)
python agent/modelharbor_agent.py --once --dry-run
python agent/scan.py --models-dir <ComfyUI models dir>   # preview only, never uploads
```

CI (`.github/workflows/ci.yml`) uses Python 3.15. The Docker image (`backend/Dockerfile`) copies only `backend/requirements.txt` and `backend/app`. Pushes to `main` publish the multi-arch image to GHCR (`docker-publish.yml`).

## Environment variables (backend)

- `MODELHARBOR_AGENT_TOKEN` is the agents' secret, and also the dashboard's unless `MODELHARBOR_DASHBOARD_TOKEN` is set. `MODELHARBOR_VIEWER_TOKEN` is an optional read-only token. Every `/api/*` route except `/api/health` checks the `X-ModelHarbor-Token` header with `authorize()` in `main.py`; the `check_token_role` middleware then limits the agent token to `AGENT_ROUTES` and the viewer to GETs. A new agent-facing route must be added to `AGENT_ROUTES`.
- `MODELHARBOR_DB` is the SQLite path. Tests monkeypatch `main.DB` to a `tmp_path` file.
- `MODELHARBOR_SQLITE_WAL=0` keeps SQLite's rollback journal instead of WAL (set once per process in `main._use_wal`), for a database on a network share.
- **Download-site tokens (Hugging Face, Civitai) have one home: the dashboard's Tokens dialog** (`/api/settings/{provider}`, stored encrypted by `credentials.py`). The NAS uses the HF token for its own listings (`hf_repository.saved_token`, set by `main`) and `main._job_tokens` attaches the right token to each claimed download job (`civitai_token`, `hf_token`); the agent prefers the job's token over its own environment. Don't add a new place to set them. `docs/TOKENS.md` is the user-facing map and must stay in step.
- `MODELHARBOR_CREDENTIAL_KEY` (optional, 32+ characters) encrypts those tokens. Without it, `credentials.cipher` creates `credential.key` next to the database on first use.
- `MODELHARBOR_HF_TOKEN` (optional, older) is a fallback for the HF token when none is saved in the dashboard.
- `MODELHARBOR_SOURCE_CHECKS=0` turns off the background thread that checks for upstream updates (`sources.start_worker`, started in the FastAPI lifespan). Tests use `TestClient(app)` without a context manager, so the lifespan and the worker never run in tests.

## Architecture

**The NAS decides, the PC acts.** The backend never touches model files. Any action that changes files (hash verification, downloads, deleting an old version after an update, deleting a model, int8 conversion, LM Studio load/unload) works like this:
1. The dashboard POSTs a request, and the backend writes a job row in `queued` state.
2. The agent polls a `.../next?agent=<device>` endpoint to claim the job, does the work locally, then POSTs progress and a result.
3. The job states are `queued → running → done | failed`. Jobs that stay active too long are treated as stale (for example, `STALE_SECONDS` in `downloads.py`).

Each job type has its own backend module that owns its tables (`downloads.py`, `deletes.py`, `converts.py`, `hash_matches.py`, `benchmarks.py`; `llamaserver.py` holds the llama-server router's download and load jobs), plus a matching agent worker (`download_worker.py`, `hash_worker.py`, `convert_worker.py`, `benchmark_worker.py`). `main.py` holds the Pydantic request models and thin route handlers that call into those modules.

**Schema migrations are additive and inline.** There are no migration files. Each module's `ensure_tables(db)` runs `CREATE TABLE IF NOT EXISTS`, then adds missing columns with `ALTER TABLE ... ADD COLUMN` after checking `PRAGMA table_info`. `main._migrate` does the same for the core `models`, `agent_heartbeats` and `agent_status` tables. A new column must be added the same way, so that existing NAS databases still upgrade (see `test_inventory_upgrades_old_database`).

**Device naming.** Inventory rows are keyed by `(device, path)`. A device is `<agent>:<runtime>`, such as `pc:comfyui`. `intelligence.physical_device` maps a device back to its agent. `GET /api/models` hides runtime models when the agent's heartbeat says it can't reach that LLM server (`_unreachable_runtimes`).

**Model enrichment.** `intelligence.enrich` infers family and type. `sources.annotate` attaches the upstream source (Civitai or Hugging Face, matched by SHA-256 or by a link the user chose) and any update available. `fit.py` estimates whether a model fits the GPU. `providers.py`, `browse.py`, `hf_repository.py` and `hf_inspect.py` call outside catalogues (HF, ModelScope, Civitai) for discovery and the Browse tab.

**Agent worker lanes.** `modelharbor_agent.py` either syncs once (`--once`) or loops. The background task (`--hash-worker`) runs `worker_lanes()`, which starts one thread per lane: `scan`, `control` (deletes and cleanups), `hashes`, `downloads`, `converts` and `benchmarks` (speed tests of installed LLMs; `"benchmarks_enabled": false` turns them off). A long download or conversion therefore never blocks a scan or a delete. A lane drains its queue, then waits for the poll interval. `hash_cache.py` caches file hashes so a rescan only rehashes changed files. When `llamaswap_config_dir` is set, each sync also writes one llama-swap YAML per GGUF (`llamaswap.py`), but never rewrites a file the user has edited. `convert_int8.py` runs under **ComfyUI's own Python**, not the agent's.

**Platforms.** The agent supports both Windows and Linux. The platform-specific parts are `config_dir()`/`discover_roots()` in `modelharbor_agent.py`, `hardware.py` (the Windows registry, or Linux sysfs and `nvidia-smi`), `convert_worker.find_python`, and the service installers: `install-task.ps1` uses Task Scheduler, and `install-service.sh` installs systemd user units with the token in `~/.config/ModelHarbor/agent.env`. Code that compares file names must allow for Linux paths being case-sensitive (see `download_worker.existing_folder`). User-facing text says "the PC's agent", not "Windows".

**Safety rules the code relies on**: the agent never overwrites a file. A download is written next to the old file and checked against the SHA-256 the NAS expects. An old file is deleted only once the new file is verified: automatically after an update the user asked for (`downloads._replace_old`), except for a file linked by hand to different contents, which waits for the user to confirm. The agent re-hashes both files and deletes nothing that changed. Download file names must pass `downloads.SAFE_NAME`.

**Frontend.** `static/app.js` is a single IIFE with no framework. The token is kept in `localStorage` or `sessionStorage`, and every storage access is guarded. `sw.js` deliberately caches nothing, and the middleware sends `Cache-Control: no-cache` on dashboard files, so a deploy shows up straight away.

## Test conventions

Tests that cover agent scripts which aren't imported as a package add `agent/` to `sys.path` and then import them directly (`import modelharbor_agent`, `from download_worker import ...`). Outbound HTTP is stubbed by passing fake `get` or `session` callables, or with `unittest.mock.patch`. Tests never hit the network: `tests/conftest.py` has an autouse fixture that makes `gguf_meta.fetch_range` (GGUF header reads from HF) raise, so a test that needs a header must stub it.
