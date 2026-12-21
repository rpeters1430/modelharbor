"""Benchmark jobs and measured performance history (tok/s, TTFT, latency) for installed models."""
import time
import uuid
from fastapi import HTTPException
from .intelligence import physical_device

ACTIVE = ("queued", "running")
STALE_SECONDS = 15 * 60
DEFAULT_PROMPT = "Write a concise 3-sentence explanation of how quantized neural networks save memory."
FIELDS = (
    "id", "device", "agent", "path", "model_name", "runtime", "prompt", "state",
    "tokens_per_sec", "ttft_ms", "prompt_tokens_per_sec", "output_tokens",
    "duration_ms", "error", "created_at", "updated_at",
)


def ensure_tables(db):
    db.execute("""CREATE TABLE IF NOT EXISTS model_benchmarks (
        id TEXT PRIMARY KEY,
        device TEXT NOT NULL,
        agent TEXT NOT NULL,
        path TEXT NOT NULL,
        model_name TEXT NOT NULL,
        runtime TEXT NOT NULL,
        prompt TEXT,
        state TEXT NOT NULL,
        tokens_per_sec REAL,
        ttft_ms REAL,
        prompt_tokens_per_sec REAL,
        output_tokens INTEGER,
        duration_ms INTEGER,
        error TEXT,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL
    )""")


def _runtime_for(device, kind):
    if ":" in device:
        suffix = device.rsplit(":", 1)[1].lower()
        if suffix in ("ollama", "llamacpp", "llamaserver", "lmstudio", "lemonade", "unsloth", "comfyui"):
            return suffix
    if "/" in (kind or ""):
        return kind.split("/", 1)[0].lower()
    return "comfyui"


def _row_dict(row):
    return dict(zip(FIELDS, row)) if row else None


def create(db, device, path, prompt=None):
    existing = db.execute(
        f"SELECT {','.join(FIELDS)} FROM model_benchmarks WHERE device=? AND path=? AND state IN (?,?)",
        (device, path, *ACTIVE),
    ).fetchone()
    if existing:
        return _row_dict(existing)
    model = db.execute("SELECT name, kind FROM models WHERE device=? AND path=?", (device, path)).fetchone()
    if not model:
        raise HTTPException(404, "Model not found in inventory")
    name, kind = model
    runtime = _runtime_for(device, kind)
    if runtime == "comfyui":
        raise HTTPException(409, "Automated benchmarks are currently supported for LLM runtimes (Ollama, llama.cpp, llama-server, LM Studio, Lemonade, Unsloth)")
    now = int(time.time())
    job = {
        "id": uuid.uuid4().hex,
        "device": device,
        "agent": physical_device(device),
        "path": path,
        "model_name": name,
        "runtime": runtime,
        "prompt": ((prompt or "").strip() or DEFAULT_PROMPT)[:1000],
        "state": "queued",
        "tokens_per_sec": None,
        "ttft_ms": None,
        "prompt_tokens_per_sec": None,
        "output_tokens": None,
        "duration_ms": None,
        "error": None,
        "created_at": now,
        "updated_at": now,
    }
    db.execute(
        f"INSERT INTO model_benchmarks ({','.join(FIELDS)}) VALUES ({','.join('?' for _ in FIELDS)})",
        tuple(job[f] for f in FIELDS),
    )
    return job


def claim(db, agent):
    now = int(time.time())
    db.execute(
        "UPDATE model_benchmarks SET state='failed',error='Benchmark timed out',updated_at=? "
        "WHERE agent=? AND state='running' AND updated_at<?",
        (now, agent, now - STALE_SECONDS),
    )
    row = db.execute(
        f"SELECT {','.join(FIELDS)} FROM model_benchmarks WHERE agent=? AND state='queued' ORDER BY created_at LIMIT 1",
        (agent,),
    ).fetchone()
    if not row:
        return None
    if db.execute(
        "UPDATE model_benchmarks SET state='running',updated_at=? WHERE id=? AND state='queued'",
        (now, row[0]),
    ).rowcount != 1:
        return None
    job = _row_dict(row)
    job["state"] = "running"
    job["updated_at"] = now
    return job


def finish(db, job_id, agent, tokens_per_sec=None, ttft_ms=None, prompt_tokens_per_sec=None,
           output_tokens=None, duration_ms=None, error=None):
    row = db.execute(
        "SELECT id FROM model_benchmarks WHERE id=? AND agent=? AND state='running'",
        (job_id, agent),
    ).fetchone()
    if not row:
        raise HTTPException(409, "Benchmark is no longer running for this agent")
    state = "failed" if error else "done"
    now = int(time.time())
    db.execute(
        "UPDATE model_benchmarks SET state=?,tokens_per_sec=?,ttft_ms=?,prompt_tokens_per_sec=?,"
        "output_tokens=?,duration_ms=?,error=?,updated_at=? WHERE id=?",
        (
            state,
            tokens_per_sec,
            ttft_ms,
            prompt_tokens_per_sec,
            output_tokens,
            duration_ms,
            str(error)[:300] if error else None,
            now,
            job_id,
        ),
    )
    return {"ok": True, "state": state}


def list_benchmarks(db, device=None, path=None, limit=50):
    if device and path:
        rows = db.execute(
            f"SELECT {','.join(FIELDS)} FROM model_benchmarks WHERE device=? AND path=? ORDER BY created_at DESC LIMIT ?",
            (device, path, limit),
        ).fetchall()
    elif device:
        rows = db.execute(
            f"SELECT {','.join(FIELDS)} FROM model_benchmarks WHERE device=? ORDER BY created_at DESC LIMIT ?",
            (device, limit),
        ).fetchall()
    else:
        rows = db.execute(
            f"SELECT {','.join(FIELDS)} FROM model_benchmarks ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [_row_dict(r) for r in rows]
