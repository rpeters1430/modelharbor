"""User-approved update downloads. The NAS decides what to fetch and the expected SHA-256;
the PC's agent downloads next to the old file and never overwrites it. The old file is
deleted only when the user asks after a verified download (see request_cleanup)."""
import json
import re
import time
import uuid
from pathlib import PurePosixPath
from urllib.parse import quote, unquote, urlsplit
from fastapi import HTTPException
from .intelligence import physical_device
from .sources import annotate

SAFE_NAME = re.compile(r"^[\w .()+,-]{1,200}\.(?:safetensors|ckpt|pt|pth|bin|gguf|onnx)$")
ACTIVE = ("queued", "running")
STALE_SECONDS = 1800
# LLM servers that keep their own copy of a model: it is updated there, not downloaded next to a file.
RUNTIME_MANAGED = ("lemonade", "lmstudio")
FIELDS = ("id", "device", "path", "provider", "file_name", "size_bytes", "state", "bytes_done",
          "error", "result_path", "created_at", "updated_at", "cleanup", "cleanup_error", "target_folder", "source_ref", "base_model", "trigger_words", "runtime_job_id")

def ensure_tables(db):
    db.execute("""CREATE TABLE IF NOT EXISTS download_jobs (
        id TEXT PRIMARY KEY, agent TEXT NOT NULL, device TEXT NOT NULL, path TEXT NOT NULL,
        provider TEXT NOT NULL, url TEXT, file_name TEXT NOT NULL, expected_sha TEXT,
        size_bytes INTEGER, state TEXT NOT NULL, bytes_done INTEGER NOT NULL DEFAULT 0,
        error TEXT, result_path TEXT, created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL)""")
    columns = [row[1] for row in db.execute("PRAGMA table_info(download_jobs)")]
    # cleanup: NULL, then queued -> running -> done | failed when the user deletes the old file.
    # target_folder/source_ref: new downloads from Browse, which have no old file next to them.
    for column in ("old_sha", "cleanup", "cleanup_error", "target_folder", "source_ref", "base_model", "trigger_words", "runtime_job_id"):
        if column not in columns:
            db.execute(f"ALTER TABLE download_jobs ADD COLUMN {column} TEXT")

def _record(db, device, path):
    row = db.execute("SELECT device,path,name,kind,size_bytes,modified_ns,sha256 FROM models WHERE device=? AND path=?",
                     (device, path)).fetchone()
    if not row:
        raise HTTPException(404, "Model not found in inventory")
    return annotate(db, [dict(zip(("device", "path", "name", "kind", "size_bytes", "modified_ns", "sha256"), row))])[0]

def _plan(db, record):
    """Return (url, file_name, expected_sha, size) for the record's update, built from fixed hosts only."""
    update = record["update"]
    if update["provider"] == "civitai":
        stored = db.execute("SELECT latest_file FROM civitai_files WHERE sha256=?", (record["sha256"],)).fetchone()
        file = json.loads(stored[0]) if stored and stored[0] else None
        if not file or not file.get("sha256"):
            raise HTTPException(409, "Civitai did not publish a hash for the new file; download it manually")
        url = f"https://civitai.com/api/download/models/{int(update['version_id'])}?fileId={int(file['id'])}"
        return url, file["name"], file["sha256"], file["size_bytes"]
    if update["provider"] == "huggingface":
        row = db.execute("""SELECT repository,remote_path,latest_sha FROM selected_matches
            WHERE device=? AND path=?""", (record["device"], record["path"])).fetchone()
        if not row and record.get("sha256"):
            row = db.execute("""SELECT repository,remote_path,latest_sha FROM selected_matches
                WHERE sha256=?""", (record["sha256"],)).fetchone()
        if not row:
            raise HTTPException(409, "No Hugging Face match recorded for this file")
        repo, remote_path, latest = row
        name = PurePosixPath(remote_path)
        # Same filename upstream, so tag the new copy with its hash instead of colliding with the old file.
        file_name = f"{name.stem}.{latest[:8]}{name.suffix}"
        url = "https://huggingface.co/" + quote(repo, safe="/") + "/resolve/main/" + quote(remote_path, safe="/")
        return url, file_name, latest, None
    return None, record["name"], None, None  # Ollama: the agent asks local Ollama to pull the tag

def create(db, device, path):
    existing = db.execute(f"SELECT {','.join(FIELDS)} FROM download_jobs WHERE device=? AND path=? AND state IN (?,?)",
                          (device, path, *ACTIVE)).fetchone()
    if existing:
        return dict(zip(FIELDS, existing))
    record = _record(db, device, path)
    if not record["update"]:
        raise HTTPException(409, "No update is available for this model")
    if record["update"]["provider"] in RUNTIME_MANAGED:
        raise HTTPException(409, "This runtime manages its own model copy; update it from the runtime")
    url, file_name, expected, size = _plan(db, record)
    if url and not SAFE_NAME.fullmatch(file_name or ""):
        raise HTTPException(422, "Unsafe file name from provider")
    now = int(time.time())
    job = {"id": uuid.uuid4().hex, "device": device, "path": path, "provider": record["update"]["provider"],
           "file_name": file_name, "size_bytes": size, "state": "queued", "bytes_done": 0, "error": None,
           "result_path": None, "created_at": now, "updated_at": now}
    db.execute("""INSERT INTO download_jobs (id,agent,device,path,provider,url,file_name,expected_sha,size_bytes,
        state,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,'queued',?,?)""",
        (job["id"], physical_device(device), device, path, job["provider"], url, file_name, expected, size, now, now))
    return job

def update_all(db, hidden=()):
    """Queue every available update at once. Returns {"queued": [jobs], "skipped": [{name, device, path, reason}]}.

    hidden: inventory devices whose LLM server the agent can't reach, as the dashboard hides them. Each file is
    updated once, through a name that carries the update itself (a hard link's other names share it)."""
    fields = ("device", "path", "name", "kind", "size_bytes", "modified_ns", "sha256", "file_id", "checkpoint",
              "update_available")
    rows = db.execute(f"SELECT {','.join(fields)} FROM models ORDER BY device,path").fetchall()
    records = annotate(db, [dict(zip(fields, row)) for row in rows if row[0] not in hidden])
    queued, skipped, seen = [], [], set()
    for record in records:
        if not record["update"]:
            continue
        key = (physical_device(record["device"]), record["file_id"]) if record["file_id"] else (record["device"], record["path"])
        if key in seen:
            continue
        seen.add(key)
        if record["update"]["provider"] in RUNTIME_MANAGED:
            skipped.append({"name": record["name"], "device": record["device"], "path": record["path"],
                            "reason": "Update it from the LLM server, which keeps its own copy"})
            continue
        try:
            queued.append(create(db, record["device"], record["path"]))
        except HTTPException as exc:
            skipped.append({"name": record["name"], "device": record["device"], "path": record["path"],
                            "reason": str(exc.detail)})
    return {"queued": queued, "skipped": skipped}

def claim(db, agent):
    now = int(time.time())
    # A download whose agent stopped reporting progress is handed out again.
    db.execute("UPDATE download_jobs SET state='queued' WHERE agent=? AND state='running' AND updated_at<?",
               (agent, now - STALE_SECONDS))
    row = db.execute("""SELECT id,device,path,provider,url,file_name,expected_sha,size_bytes,target_folder,runtime_job_id FROM download_jobs
        WHERE agent=? AND state='queued' ORDER BY created_at LIMIT 1""", (agent,)).fetchone()
    if not row or db.execute("UPDATE download_jobs SET state='running',bytes_done=0,updated_at=? WHERE id=? AND state='queued'",
                             (now, row[0])).rowcount != 1:
        return None
    return dict(zip(("id", "device", "path", "provider", "url", "file_name", "expected_sha", "size_bytes", "target_folder", "runtime_job_id"), row))

def progress(db, job_id, agent, bytes_done, runtime_job_id=None):
    if db.execute("UPDATE download_jobs SET bytes_done=?,runtime_job_id=COALESCE(?,runtime_job_id),updated_at=? WHERE id=? AND agent=? AND state='running'",
                  (bytes_done, runtime_job_id, int(time.time()), job_id, agent)).rowcount != 1:
        raise HTTPException(409, "Download is no longer running for this agent")
    return {"ok": True}

def finish(db, job_id, agent, sha256, error, result_path):
    row = db.execute("SELECT expected_sha FROM download_jobs WHERE id=? AND agent=? AND state='running'",
                     (job_id, agent)).fetchone()
    if not row:
        raise HTTPException(409, "Download is no longer running for this agent")
    if not error and row[0] and (sha256 or "").lower() != row[0].lower():
        error = "Downloaded file hash did not match the provider"
    state = "failed" if error else "done"
    db.execute("UPDATE download_jobs SET state=?,error=?,result_path=?,updated_at=? WHERE id=?",
               (state, str(error)[:300] if error else None, None if error else result_path, int(time.time()), job_id))
    if state == "done":
        job = db.execute("SELECT provider, source_ref, device, size_bytes, base_model, trigger_words FROM download_jobs WHERE id=?", (job_id,)).fetchone()
        if job and job[0] == "huggingface" and job[1] and job[1].startswith("huggingface:") and result_path and sha256:
            ref = job[1][len("huggingface:"):]
            parts = ref.split("/", 2)
            if len(parts) >= 3:
                repo, remote_path = f"{parts[0]}/{parts[1]}", parts[2]
                now, digest, size = int(time.time()), sha256.lower(), job[3] or 0
                bm, tw = job[4], job[5]
                db.execute("""INSERT INTO selected_matches
                    (device, path, repository, remote_path, sha256, local_size, local_modified_ns, selected_at, latest_sha, latest_checked_at, base_model, trigger_words)
                    VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?)
                    ON CONFLICT(device, path) DO UPDATE SET
                    repository=excluded.repository, remote_path=excluded.remote_path,
                    sha256=excluded.sha256, local_size=excluded.local_size,
                    selected_at=excluded.selected_at, latest_sha=excluded.latest_sha,
                    latest_checked_at=excluded.latest_checked_at,
                    base_model=COALESCE(excluded.base_model, selected_matches.base_model),
                    trigger_words=COALESCE(excluded.trigger_words, selected_matches.trigger_words)""",
                    (job[2], result_path, repo, remote_path, digest, size, now, digest, now, bm, tw))
        _replace_old(db, job_id, result_path, sha256)
        _request_scan(db, agent)  # list the new file without waiting for the scheduled sync
    return {"id": job_id, "state": state}

def _replace_old(db, job_id, result_path, sha256):
    """A verified update takes over the old file's source link and the old file is queued for deletion.

    Skipped when the old file only resembles the published one (linked by hand to different contents, such as
    a conversion): the user decides then, as the update is in the original format."""
    device, path, provider, folder, size = db.execute(
        "SELECT device,path,provider,target_folder,size_bytes FROM download_jobs WHERE id=?", (job_id,)).fetchone()
    if folder or not path or provider not in ("civitai", "huggingface") or not sha256 or not result_path:
        return  # a new download from Browse, or an LLM server pull: no old file
    old = db.execute("SELECT sha256 FROM models WHERE device=? AND path=?", (device, path)).fetchone()
    if not old or not old[0]:
        return
    now, digest = int(time.time()), sha256.lower()
    if provider == "civitai":
        link = db.execute("""SELECT verified,model_id,model_name,base_model,trained_words,nsfw,file_type,
            latest_version_id,latest_version_name,latest_published_at FROM civitai_files WHERE sha256=? AND found=1""",
            (old[0],)).fetchone()
        if not link or link[0] == 0 or not link[7]:
            return
        # The new file's hash is Civitai's own, so it is that version exactly: shown as identified at once,
        # with no update, instead of waiting for the next lookup by hash.
        db.execute("""INSERT OR IGNORE INTO civitai_files (sha256,found,checked_at,model_id,version_id,model_name,
            version_name,base_model,trained_words,published_at,nsfw,file_type,verified,latest_checked_at)
            VALUES (?,1,?,?,?,?,?,?,?,?,?,?,NULL,?)""",
            (digest, now, link[1], link[7], link[2], link[8], link[3], link[4], link[9], link[5], link[6], now))
    else:
        link = db.execute("""SELECT repository,remote_path,sha256,base_model,trigger_words FROM selected_matches
            WHERE device=? AND path=?""", (device, path)).fetchone()
        if not link or link[2] != old[0]:
            return
        db.execute("""INSERT OR REPLACE INTO selected_matches (device,path,repository,remote_path,sha256,local_size,
            local_modified_ns,selected_at,latest_sha,latest_checked_at,base_model,trigger_words)
            VALUES (?,?,?,?,?,?,0,?,?,?,?,?)""",
            (device, result_path, link[0], link[1], digest, size or 0, now, digest, now, link[3], link[4]))
    request_cleanup(db, job_id)  # the agent re-hashes both files and deletes nothing that changed

def recent(db, limit=100):
    rows = db.execute(f"SELECT {','.join(FIELDS)} FROM download_jobs ORDER BY created_at DESC LIMIT ?", (limit,))
    return [dict(zip(FIELDS, row)) for row in rows]

def request_cleanup(db, job_id):
    """Queue deletion of the old file after a verified download. The agent re-checks both files first."""
    row = db.execute("SELECT device,path,provider,state,result_path,cleanup FROM download_jobs WHERE id=?",
                     (job_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Unknown download")
    device, path, provider, state, result_path, cleanup = row
    if provider in ("ollama", "lemonade", "lmstudio", "unsloth", "llamaserver", "llamaserver-load", "llamaserver-unload",
                    "lmstudio-load", "lmstudio-unload", "llamacpp-load", "llamacpp-unload"):
        raise HTTPException(409, "The LLM server manages its own model files")
    if state != "done" or not result_path:
        raise HTTPException(409, "The new version must finish downloading and pass its hash check first")
    if cleanup in ("queued", "running", "done"):
        return {"id": job_id, "cleanup": cleanup}
    current = db.execute("SELECT sha256 FROM models WHERE device=? AND path=?", (device, path)).fetchone()
    if not current or not current[0]:
        raise HTTPException(409, "The old file is no longer in the inventory")
    # Pin the exact old file: the agent deletes nothing whose hash differs from this.
    db.execute("UPDATE download_jobs SET cleanup='queued',cleanup_error=NULL,old_sha=?,updated_at=? WHERE id=?",
               (current[0], int(time.time()), job_id))
    return {"id": job_id, "cleanup": "queued"}

def claim_cleanup(db, agent):
    # A cleanup re-hashes two files; one running this long was cut off by a crash or restart.
    now = int(time.time())
    db.execute("""UPDATE download_jobs SET cleanup='failed',cleanup_error=?,updated_at=?
        WHERE agent=? AND cleanup='running' AND updated_at<?""",
               ("Interrupted: the PC's background task stopped before it finished. Try again.", now, agent, now - 3600))
    row = db.execute("""SELECT id,path,result_path,old_sha,expected_sha FROM download_jobs
        WHERE agent=? AND cleanup='queued' ORDER BY updated_at LIMIT 1""", (agent,)).fetchone()
    if not row or db.execute("UPDATE download_jobs SET cleanup='running',updated_at=? WHERE id=? AND cleanup='queued'",
                             (now, row[0])).rowcount != 1:
        return None
    return dict(zip(("id", "path", "new_path", "old_sha", "new_sha"), row))

def finish_cleanup(db, job_id, agent, error):
    if db.execute("""UPDATE download_jobs SET cleanup=?,cleanup_error=?,updated_at=?
        WHERE id=? AND agent=? AND cleanup='running'""",
        ("failed" if error else "done", str(error)[:300] if error else None, int(time.time()), job_id, agent)).rowcount != 1:
        raise HTTPException(409, "Cleanup is no longer running for this agent")
    if not error:
        _request_scan(db, agent)  # the dashboard drops the deleted file
    return {"id": job_id, "cleanup": "failed" if error else "done"}

def _request_scan(db, agent):
    db.execute("""INSERT INTO agent_status (device,phase,scan_requested_at) VALUES (?,'idle',?)
        ON CONFLICT(device) DO UPDATE SET scan_requested_at=excluded.scan_requested_at""", (agent, int(time.time())))

SPLIT_GGUF = re.compile(r"(?:^|[-_.])\d{5}-of-\d{5}$", re.IGNORECASE)

def _single_gguf(remote_path, runtime):
    name = PurePosixPath(remote_path or "")
    if (name.suffix.lower() != ".gguf" or "mmproj" in name.stem.lower()
            or SPLIT_GGUF.search(name.stem)):
        raise HTTPException(422, f"{runtime} import requires one non-split GGUF model file")
    return name

def ollama_name(repo, remote_path):
    """Return Ollama's Hugging Face name using the exact GGUF filename as its tag."""
    return f"hf.co/{repo}:{_single_gguf(remote_path, 'Ollama').name}"

def parse_ollama_model(value):
    """Normalize public Ollama model names and model-page links."""
    value = value.strip()
    if value.startswith("ollama.com/"):
        value = "https://" + value
    if "://" in value:
        url = urlsplit(value)
        if url.scheme != "https" or url.netloc != "ollama.com" or url.query or url.fragment:
            raise HTTPException(422, "Use an HTTPS ollama.com model link or model:tag")
        value = unquote(url.path).strip("/")
    if value.startswith("library/"):
        value = value[len("library/"):]
        if "/" in value:
            raise HTTPException(422, "Use an Ollama model page, not a tags or file page")
    if not re.fullmatch(r"(?:[A-Za-z0-9][A-Za-z0-9_-]{0,95}/)?[A-Za-z0-9][A-Za-z0-9_.-]{0,95}(?::[A-Za-z0-9_][A-Za-z0-9_.-]{0,95})?", value):
        raise HTTPException(422, "Use an Ollama model name with an optional namespace and tag")
    return value if ":" in value else value + ":latest"

def create_ollama(db, agent, repo, remote_path):
    """Queue an Ollama pull of a Hugging Face GGUF file. Ollama checks the layer digests itself."""
    name = ollama_name(repo, remote_path)
    return create_ollama_pull(db, agent, name)

def create_ollama_pull(db, agent, name):
    """Queue a native pull; Ollama verifies the model layers."""
    source_ref = "ollama:" + name
    existing = db.execute(f"SELECT {','.join(FIELDS)} FROM download_jobs WHERE source_ref=? AND agent=? AND state IN (?,?)",
                          (source_ref, agent, *ACTIVE)).fetchone()
    if existing:
        return dict(zip(FIELDS, existing))
    now, job_id = int(time.time()), uuid.uuid4().hex
    db.execute("""INSERT INTO download_jobs (id,agent,device,path,provider,url,file_name,state,created_at,updated_at,source_ref)
        VALUES (?,?,?,'','ollama',NULL,?,'queued',?,?,?)""", (job_id, agent, agent + ":ollama", name, now, now, source_ref))
    return dict(zip(FIELDS, db.execute(f"SELECT {','.join(FIELDS)} FROM download_jobs WHERE id=?", (job_id,)).fetchone()))

LEMONADE_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")

def lemonade_model(repo, remote_path):
    """Return (model_name, checkpoint) for registering a Hugging Face GGUF with Lemonade Server.
    The checkpoint names the exact file; the user. prefix marks it as a user-added model."""
    file_name = _single_gguf(remote_path, "Lemonade")
    if len(file_name.parts) > 1:  # Lemonade finds a file by name in the repository's top folder only
        raise HTTPException(422, "Lemonade can't import a file from a subfolder of the repository; choose one from the top folder")
    owner, model = repo.split("/", 1)
    # The owner keeps two uploaders' identically named files apart; the repo name is
    # skipped when the filename already starts with it ("Qwen3-8B-GGUF" / "Qwen3-8B-Q4_K_M").
    parts = [owner, file_name.stem]
    if not file_name.stem.lower().startswith(model.lower().removesuffix("-gguf")):
        parts.insert(1, model)
    stem = LEMONADE_UNSAFE.sub("-", "-".join(parts)).strip("-._")
    return "user." + (stem[:150].rstrip("-._") or "model"), f"{repo}:{file_name.name}"

def create_lemonade(db, agent, repo, remote_path, size_bytes=None, files=None):
    """Queue a Lemonade pull (and load) of a Hugging Face GGUF file. The checkpoint rides in url.

    The agent adds the repository's vision projector to the pull, so the size counts it too."""
    name, checkpoint = lemonade_model(repo, remote_path)
    projector = pick_projector([f for f in files or [] if "/" not in str(f.get("path"))])
    if size_bytes and projector:
        size_bytes += projector.get("size_bytes") or 0
    source_ref = "lemonade:" + name
    existing = db.execute(f"SELECT {','.join(FIELDS)} FROM download_jobs WHERE source_ref=? AND agent=? AND state IN (?,?)",
                          (source_ref, agent, *ACTIVE)).fetchone()
    if existing:
        return dict(zip(FIELDS, existing))
    now, job_id = int(time.time()), uuid.uuid4().hex
    db.execute("""INSERT INTO download_jobs (id,agent,device,path,provider,url,file_name,size_bytes,state,created_at,updated_at,source_ref)
        VALUES (?,?,?,'','lemonade',?,?,?,'queued',?,?,?)""",
        (job_id, agent, agent + ":lemonade", checkpoint, name, size_bytes, now, now, source_ref))
    return dict(zip(FIELDS, db.execute(f"SELECT {','.join(FIELDS)} FROM download_jobs WHERE id=?", (job_id,)).fetchone()))

# Projector precision to fetch when a repository offers several: F16 is what llama.cpp's own repos ship.
PROJECTOR_ORDER = ("f16", "bf16", "q8_0", "f32")

def pick_projector(files):
    """The repository's vision projector (mmproj-*.gguf) to download with a model, or None.
    Prefers F16, then BF16, Q8_0, F32, then the smallest; only files with a published hash."""
    found = [f for f in files if isinstance(f.get("path"), str) and f.get("sha256")
             and PurePosixPath(f["path"]).suffix.lower() == ".gguf" and "mmproj" in PurePosixPath(f["path"]).stem.lower()]
    def rank(f):
        stem = PurePosixPath(f["path"]).stem.lower()
        order = next((i for i, tag in enumerate(PROJECTOR_ORDER) if re.search(rf"(?<![a-z0-9]){tag}(?![a-z0-9])", stem)),
                     len(PROJECTOR_ORDER))
        return order, f.get("size_bytes") or 0, f["path"]
    return min(found, key=rank) if found else None

def projector_name(model_file_name):
    """mmproj-<model id>.gguf: the name llama-swap's model files (agent/llamaswap.py) pair with the model."""
    return "mmproj-" + model_file_name

def create_llamacpp(db, agent, repo, item, files=None):
    """Queue a Hugging Face GGUF download into the PC's llama.cpp models folder.

    llama-server's router lists every .gguf in that folder under its file name, so the file
    name is the model name apps use. Hash-verified like a ComfyUI download.
    When the repository has a vision projector, it is queued too (first, so it is there when the model
    lands), saved as mmproj-<model file name> so it is paired with this model."""
    file_name = _single_gguf(item.get("path"), "llama.cpp").name
    if not SAFE_NAME.fullmatch(file_name) or not item.get("sha256"):
        raise HTTPException(422, "Unsafe file name or no published hash")
    projector = pick_projector(files or [])
    if projector and SAFE_NAME.fullmatch(projector_name(file_name)):
        _queue_llamacpp_file(db, agent, repo, projector, projector_name(file_name))
    return _queue_llamacpp_file(db, agent, repo, item, file_name)

def _queue_llamacpp_file(db, agent, repo, item, file_name):
    source_ref = "llamacpp:" + file_name
    existing = db.execute(f"SELECT {','.join(FIELDS)} FROM download_jobs WHERE source_ref=? AND agent=? AND state IN (?,?)",
                          (source_ref, agent, *ACTIVE)).fetchone()
    if existing:
        return dict(zip(FIELDS, existing))
    url = "https://huggingface.co/" + quote(repo, safe="/") + "/resolve/main/" + quote(item["path"], safe="/")
    now, job_id = int(time.time()), uuid.uuid4().hex
    db.execute("""INSERT INTO download_jobs (id,agent,device,path,provider,url,file_name,expected_sha,size_bytes,
        state,created_at,updated_at,source_ref) VALUES (?,?,?,'','llamacpp',?,?,?,?,'queued',?,?,?)""",
        (job_id, agent, agent + ":llamacpp", url, file_name, item["sha256"].lower(), item.get("size_bytes"),
         now, now, source_ref))
    return dict(zip(FIELDS, db.execute(f"SELECT {','.join(FIELDS)} FROM download_jobs WHERE id=?", (job_id,)).fetchone()))

LMSTUDIO_QUANT = re.compile(r"(?i)(?<![a-z0-9])(IQ[1-4]_(?:XXS|XS|S|M|NL)|Q[2-8]_[K0-9]+(?:_[SML])?|BF16|F16|F32)(?![a-z0-9])")

def lmstudio_quantization(remote_path):
    file_name = _single_gguf(remote_path, "LM Studio")
    match = LMSTUDIO_QUANT.search(file_name.stem)
    if not match:
        raise HTTPException(422, "LM Studio needs a GGUF filename with a supported quantization such as Q4_K_M")
    return match.group(1).upper()

def create_lmstudio(db, agent, repo, remote_path, files):
    """Queue LM Studio's native Hugging Face repository + quantization download."""
    quantization = lmstudio_quantization(remote_path)
    matches = [f for f in files if f.get("path") == remote_path]
    if len(matches) != 1:
        raise HTTPException(404, "File not found in that Hugging Face repository")
    same_quant = []
    for item in files:
        path = item.get("path") or ""
        if not path.lower().endswith(".gguf"):
            continue
        match = LMSTUDIO_QUANT.search(PurePosixPath(path).stem)
        if match and match.group(1).upper() == quantization:
            same_quant.append(item)
    if len(same_quant) != 1:
        raise HTTPException(422, "LM Studio selects by quantization; this repository has more than one matching GGUF")
    source_ref = f"lmstudio:{repo}:{quantization}"
    existing = db.execute(f"SELECT {','.join(FIELDS)} FROM download_jobs WHERE source_ref=? AND agent=? AND state IN (?,?)",
                          (source_ref, agent, *ACTIVE)).fetchone()
    if existing:
        return dict(zip(FIELDS, existing))
    now, job_id = int(time.time()), uuid.uuid4().hex
    db.execute("""INSERT INTO download_jobs (id,agent,device,path,provider,url,file_name,size_bytes,state,created_at,updated_at,source_ref)
        VALUES (?,?,?,'','lmstudio',?,?,?,'queued',?,?,?)""",
        (job_id, agent, agent + ":lmstudio", "https://huggingface.co/" + quote(repo, safe="/"), quantization,
         same_quant[0].get("size_bytes"), now, now, source_ref))
    return dict(zip(FIELDS, db.execute(f"SELECT {','.join(FIELDS)} FROM download_jobs WHERE id=?", (job_id,)).fetchone()))


def is_projector_path(remote_path):
    """A single (non-split) vision projector GGUF, such as mmproj-F16.gguf."""
    name = PurePosixPath(remote_path or "")
    return name.suffix.lower() == ".gguf" and "mmproj" in name.stem.lower() and not SPLIT_GGUF.search(name.stem)

def create_unsloth(db, agent, repo, remote_path, files):
    """Queue an Unsloth download of one GGUF model file, or of one vision projector on its own.

    Unsloth fetches the repository's vision projector (F16 first, like pick_projector) with every model
    variant, so a model job's size counts it too. A projector picked by itself is fetched as that one file."""
    if not is_projector_path(remote_path):
        _single_gguf(remote_path, "Unsloth")
    matches = [f for f in files if f.get("path") == remote_path]
    if len(matches) != 1:
        raise HTTPException(404, "File not found in that Hugging Face repository")
    size = matches[0].get("size_bytes")
    projector = None if is_projector_path(remote_path) else pick_projector(files)
    if projector and size and projector.get("size_bytes"):
        size += projector["size_bytes"]
    source_ref = f"unsloth:{repo}:{remote_path}"
    existing = db.execute(f"SELECT {','.join(FIELDS)} FROM download_jobs WHERE source_ref=? AND agent=? AND state IN (?,?)",
                          (source_ref, agent, *ACTIVE)).fetchone()
    if existing:
        return dict(zip(FIELDS, existing))
    now, job_id = int(time.time()), uuid.uuid4().hex
    db.execute("""INSERT INTO download_jobs (id,agent,device,path,provider,url,file_name,size_bytes,state,created_at,updated_at,source_ref)
        VALUES (?,?,?,'','unsloth',?,?,?,'queued',?,?,?)""",
        (job_id, agent, agent + ':unsloth', repo, remote_path, size, now, now, source_ref))
    return dict(zip(FIELDS, db.execute(f"SELECT {','.join(FIELDS)} FROM download_jobs WHERE id=?", (job_id,)).fetchone()))

def create_lmstudio_action(db, agent, device, path, action, model_key, instance_id=None, context_length=None):
    if action not in ("load", "unload"):
        raise HTTPException(422, "Unsupported LM Studio action")
    provider = "lmstudio-" + action
    payload = {"instance_id": instance_id, "context_length": context_length}
    source_ref = f"{provider}:{device}:{path}:{instance_id or context_length or ''}"
    existing = db.execute(f"SELECT {','.join(FIELDS)} FROM download_jobs WHERE source_ref=? AND agent=? AND state IN (?,?)",
                          (source_ref, agent, *ACTIVE)).fetchone()
    if existing:
        return dict(zip(FIELDS, existing))
    now, job_id = int(time.time()), uuid.uuid4().hex
    db.execute("""INSERT INTO download_jobs (id,agent,device,path,provider,url,file_name,state,created_at,updated_at,source_ref)
        VALUES (?,?,?,?,?,?,?,'queued',?,?,?)""",
        (job_id, agent, device, path, provider, json.dumps(payload, separators=(",", ":")), model_key, now, now, source_ref))
    return dict(zip(FIELDS, db.execute(f"SELECT {','.join(FIELDS)} FROM download_jobs WHERE id=?", (job_id,)).fetchone()))

def create_llamacpp_action(db, agent, device, path, action, model_id):
    """Queue a load or unload of a model in llama-server's router; the agent calls /models/load or /unload."""
    if action not in ("load", "unload"):
        raise HTTPException(422, "Unsupported llama.cpp action")
    provider, source_ref = "llamacpp-" + action, f"llamacpp-{action}:{device}:{path}"
    existing = db.execute(f"SELECT {','.join(FIELDS)} FROM download_jobs WHERE source_ref=? AND agent=? AND state IN (?,?)",
                          (source_ref, agent, *ACTIVE)).fetchone()
    if existing:
        return dict(zip(FIELDS, existing))
    now, job_id = int(time.time()), uuid.uuid4().hex
    db.execute("""INSERT INTO download_jobs (id,agent,device,path,provider,file_name,state,created_at,updated_at,source_ref)
        VALUES (?,?,?,?,?,?,'queued',?,?,?)""", (job_id, agent, device, path, provider, model_id, now, now, source_ref))
    return dict(zip(FIELDS, db.execute(f"SELECT {','.join(FIELDS)} FROM download_jobs WHERE id=?", (job_id,)).fetchone()))

def create_new(db, agent, url, file_name, expected_sha, size_bytes, folder, source_ref, provider, base_model=None, trigger_words=None):
    """Queue a download of a model that is not on the PC yet, into a fixed ComfyUI folder."""
    from .browse import valid_folder
    if not valid_folder(folder) or not SAFE_NAME.fullmatch(file_name or "") or not expected_sha:
        raise HTTPException(422, "Unsupported folder, unsafe file name or no published hash")
    existing = db.execute(f"SELECT {','.join(FIELDS)} FROM download_jobs WHERE source_ref=? AND agent=? AND state IN (?,?)",
                          (source_ref, agent, *ACTIVE)).fetchone()
    if existing:
        return dict(zip(FIELDS, existing))
    now = int(time.time())
    job_id = uuid.uuid4().hex
    tw_val = trigger_words if (isinstance(trigger_words, str) or trigger_words is None) else json.dumps(trigger_words)
    db.execute("""INSERT INTO download_jobs (id,agent,device,path,provider,url,file_name,expected_sha,size_bytes,
        state,created_at,updated_at,target_folder,source_ref,base_model,trigger_words) VALUES (?,?,?,'',?,?,?,?,?,'queued',?,?,?,?,?,?)""",
        (job_id, agent, agent + ":comfyui", provider, url, file_name, expected_sha, size_bytes, now, now, folder, source_ref, base_model, tw_val))
    return dict(zip(FIELDS, db.execute(f"SELECT {','.join(FIELDS)} FROM download_jobs WHERE id=?", (job_id,)).fetchone()))
