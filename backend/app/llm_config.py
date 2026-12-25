"""Per-model LLM runtime settings (context length and thinking mode) job queue.

The NAS validates and queues a config update; the PC's agent applies it in place to the local runtime
(llama-swap YAML, Ollama /api/create, LM Studio reload, or Lemonade /api/v1/load with save_options)
and reports the applied settings back."""
import json
import time
import uuid
from fastapi import HTTPException
from .downloads import _request_scan
from .intelligence import physical_device
from .llamaserver import json_object

SUPPORTED_RUNTIMES = ("llamacpp", "ollama", "lmstudio", "lemonade")
THINKING_MODES = ("on", "off", "auto")
ACTIVE = ("queued", "running")
STALE_SECONDS = 15 * 60
MIN_CONTEXT = 512
MAX_CONTEXT = 2_097_152
FIELDS = (
    "id", "agent", "device", "path", "model_name", "runtime",
    "context_length", "thinking", "state", "error",
    "applied_context_length", "applied_thinking", "created_at", "updated_at",
)


def ensure_tables(db):
    db.execute("""CREATE TABLE IF NOT EXISTS model_config_jobs (
        id TEXT PRIMARY KEY,
        agent TEXT NOT NULL,
        device TEXT NOT NULL,
        path TEXT NOT NULL,
        model_name TEXT NOT NULL,
        runtime TEXT NOT NULL,
        context_length INTEGER,
        thinking TEXT,
        state TEXT NOT NULL,
        error TEXT,
        applied_context_length INTEGER,
        applied_thinking TEXT,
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


def get(db, job_id):
    row = db.execute(f"SELECT {','.join(FIELDS)} FROM model_config_jobs WHERE id=?", (job_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Unknown model config job")
    return _row_dict(row)


def create(db, device, path, context_length=None, thinking=None):
    if context_length is None and thinking is None:
        raise HTTPException(422, "Choose a context length or thinking mode to update")
    if context_length is not None:
        if not isinstance(context_length, int) or isinstance(context_length, bool) or not (MIN_CONTEXT <= context_length <= MAX_CONTEXT):
            raise HTTPException(422, f"Context length must be between {MIN_CONTEXT} and {MAX_CONTEXT:,}")
    if thinking is not None and thinking not in THINKING_MODES:
        raise HTTPException(422, "Thinking mode must be 'on', 'off', or 'auto'")

    row = db.execute("SELECT name, kind, runtime_meta FROM models WHERE device=? AND path=?", (device, path)).fetchone()
    if not row:
        raise HTTPException(404, "Model not found in inventory")
    model_name, kind, raw_meta = row
    runtime = _runtime_for(device, kind)
    if runtime not in SUPPORTED_RUNTIMES:
        raise HTTPException(422, "Editing context and thinking is supported for llama.cpp, Ollama, LM Studio, and Lemonade models")

    meta = json_object(raw_meta)
    if runtime == "lemonade" and meta.get("config_editable") is False:
        raise HTTPException(422, "This Lemonade model has no context length or thinking setting")
    max_ctx = meta.get("max_context_length")
    if context_length is not None and isinstance(max_ctx, int) and not isinstance(max_ctx, bool) and max_ctx > 0:
        if context_length > max_ctx:
            raise HTTPException(422, f"Context length cannot exceed this model's limit ({max_ctx:,})")

    if thinking is not None:
        if runtime in ("ollama", "lmstudio"):
            label = "Ollama" if runtime == "ollama" else "LM Studio"
            raise HTTPException(422, f"{label} controls thinking per chat request rather than as a saved model setting")
        if meta.get("thinking_supported") is False:
            raise HTTPException(422, "This model does not support thinking mode")
        if meta.get("thinking_editable") is False:
            raise HTTPException(422, "Thinking mode cannot be edited for this model")

    existing = db.execute(
        f"SELECT {','.join(FIELDS)} FROM model_config_jobs WHERE device=? AND path=? AND state IN (?,?)",
        (device, path, *ACTIVE),
    ).fetchone()
    if existing:
        job = _row_dict(existing)
        if job["context_length"] == context_length and job["thinking"] == thinking:
            return job
        raise HTTPException(409, "Another settings update is already running for this model")

    now = int(time.time())
    job = {
        "id": uuid.uuid4().hex,
        "agent": physical_device(device),
        "device": device,
        "path": path,
        "model_name": model_name,
        "runtime": runtime,
        "context_length": context_length,
        "thinking": thinking,
        "state": "queued",
        "error": None,
        "applied_context_length": None,
        "applied_thinking": None,
        "created_at": now,
        "updated_at": now,
    }
    db.execute(
        f"INSERT INTO model_config_jobs ({','.join(FIELDS)}) VALUES ({','.join('?' for _ in FIELDS)})",
        tuple(job[f] for f in FIELDS),
    )
    return job


def claim(db, agent):
    now = int(time.time())
    db.execute(
        "UPDATE model_config_jobs SET state='failed',error='Settings update timed out',updated_at=? "
        "WHERE agent=? AND state='running' AND updated_at<?",
        (now, agent, now - STALE_SECONDS),
    )
    row = db.execute(
        f"SELECT {','.join(FIELDS)} FROM model_config_jobs WHERE agent=? AND state='queued' ORDER BY created_at LIMIT 1",
        (agent,),
    ).fetchone()
    if not row:
        return None
    if db.execute(
        "UPDATE model_config_jobs SET state='running',updated_at=? WHERE id=? AND state='queued'",
        (now, row[0]),
    ).rowcount != 1:
        return None
    job = _row_dict(row)
    job["state"] = "running"
    job["updated_at"] = now
    meta_row = db.execute(
        "SELECT runtime_meta FROM models WHERE device=? AND path=?",
        (job["device"], job["path"]),
    ).fetchone()
    job["runtime_meta"] = json_object(meta_row[0]) if meta_row else {}
    return job


def finish(db, job_id, agent, error=None, applied_context_length=None, applied_thinking=None):
    row = db.execute(
        "SELECT device, path, runtime, context_length, thinking FROM model_config_jobs "
        "WHERE id=? AND agent=? AND state='running'",
        (job_id, agent),
    ).fetchone()
    if not row:
        raise HTTPException(409, "Settings update is no longer running for this agent")
    device, path, runtime, req_ctx, req_thinking = row
    state = "failed" if error else "done"
    now = int(time.time())
    final_ctx = applied_context_length if applied_context_length is not None else (req_ctx if not error else None)
    final_thinking = applied_thinking if applied_thinking is not None else (req_thinking if not error else None)
    db.execute(
        "UPDATE model_config_jobs SET state=?,error=?,applied_context_length=?,applied_thinking=?,updated_at=? WHERE id=?",
        (state, str(error)[:300] if error else None, final_ctx, final_thinking, now, job_id),
    )
    if not error:
        _patch_inventory_meta(db, device, path, runtime, final_ctx, final_thinking)
        _request_scan(db, agent)
    return get(db, job_id)


def _patch_inventory_meta(db, device, path, runtime, context_length, thinking):
    """Reflect applied settings in models.runtime_meta immediately, ahead of the agent's full rescan."""
    row = db.execute("SELECT runtime_meta FROM models WHERE device=? AND path=?", (device, path)).fetchone()
    if not row:
        return
    meta = json_object(row[0])
    if context_length is not None:
        meta["context_length"] = context_length
        if runtime == "ollama":
            meta["configured_context_length"] = context_length
        elif runtime == "lemonade":
            meta["loaded"] = True  # the agent loads the model with the new settings
        elif runtime == "lmstudio":
            instances = meta.get("loaded_instances")
            # The agent reloads the model with the new context (or loads it): every instance now uses it.
            if isinstance(instances, list) and instances:
                meta["loaded_instances"] = [{**inst, "context_length": context_length}
                                            if isinstance(inst, dict) else inst for inst in instances]
            meta["loaded"] = True
    if thinking is not None:
        meta["thinking"] = thinking
    db.execute(
        "UPDATE models SET runtime_meta=? WHERE device=? AND path=?",
        (json.dumps(meta, separators=(",", ":")), device, path),
    )


def recent(db, device=None, path=None, limit=25):
    if device and path:
        rows = db.execute(
            f"SELECT {','.join(FIELDS)} FROM model_config_jobs WHERE device=? AND path=? ORDER BY created_at DESC LIMIT ?",
            (device, path, limit),
        ).fetchall()
    elif device:
        rows = db.execute(
            f"SELECT {','.join(FIELDS)} FROM model_config_jobs WHERE device=? ORDER BY created_at DESC LIMIT ?",
            (device, limit),
        ).fetchall()
    else:
        rows = db.execute(
            f"SELECT {','.join(FIELDS)} FROM model_config_jobs ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [_row_dict(r) for r in rows]
