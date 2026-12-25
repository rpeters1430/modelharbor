"""ModelHarbor API: inventory, source checks, and the job queues the PC's agents work through."""
import hmac
import json
import os
import re
import sqlite3
import time
from contextlib import asynccontextmanager, closing
from pathlib import Path
from pathlib import PurePosixPath
from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from .intelligence import enrich
from .providers import search as provider_search
from urllib.parse import quote
from .hf_repository import list_model_files, validate_repo
from .hf_inspect import inspect_huggingface, recommend_primary
from .suggest_matches import suggest_matches, link_huggingface
from . import gguf_meta
from . import benchmarks, browse, converts, deletes, downloads, extensions, fit, credentials, hf_repository, llamaserver, llm_config, workflow_audit
from .sources import CIVITAI_HOSTS, _civitai_model, _file_sha, fetch
from .sources import annotate, ignore_key, civitai_check, civitai_link, civitai_unlink, civitai_versions, ensure_tables as ensure_source_tables, start_worker
from .hash_matches import ensure_tables, queue_job, claim_job, finish_job, get_job, select_match, selected_for_inventory

DB = Path(os.environ.get("MODELHARBOR_DB", "/data/modelharbor.sqlite3"))
TOKEN = os.environ.get("MODELHARBOR_AGENT_TOKEN", "")
# Optional. With DASHBOARD_TOKEN set, the agent token only works on the routes the PC's agents use, and the
# dashboard token on everything else; without it the agent token does both, as before. VIEWER_TOKEN is
# read-only: it can look at the dashboard but not queue, change or delete anything.
DASHBOARD_TOKEN = os.environ.get("MODELHARBOR_DASHBOARD_TOKEN", "")
VIEWER_TOKEN = os.environ.get("MODELHARBOR_VIEWER_TOKEN", "")

@asynccontextmanager
async def lifespan(_app):
    if os.environ.get("MODELHARBOR_SOURCE_CHECKS", "1") != "0":
        start_worker(connect, list_model_files)
    yield

app = FastAPI(title="ModelHarbor", version="0.1.0", lifespan=lifespan)
STATIC = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC), name="static")

@app.middleware("http")
async def revalidate_dashboard(request, call_next):
    response = await call_next(request)
    # Browsers otherwise keep running an old dashboard after an image update; ETags keep this cheap.
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response

# Routes the PC's agents call: report inventory and status, claim jobs, and report their progress and results.
AGENT_ROUTES = re.compile(r"^(?:POST /api/(?:inventory|workflows/inventory|extensions/inventory|agents/heartbeat|agents/status)"
                          r"|GET /api/agents/[^/]+/scan-request"
                          r"|GET /api/(?:hash-jobs|downloads|converts|deletes|benchmarks|model-config|extensions)/next"
                          r"|GET /api/downloads/cleanup-next"
                          r"|POST /api/(?:hash-jobs|downloads|converts|deletes|benchmarks|model-config|extensions)/[^/]+/result"
                          r"|POST /api/downloads/[^/]+/(?:progress|cleanup-result))$")
# Read-only requests a viewer token may make besides GETs: analysing a workflow stores nothing.
VIEWER_POSTS = {"/api/workflows/audit"}


def _same(value, token):
    return bool(token) and hmac.compare_digest((value or "").encode(), token.encode())


def token_roles(value):
    """The roles a token grants: "agent", "dashboard" and/or "viewer"."""
    roles = set()
    if _same(value, TOKEN):
        roles.add("agent")
        if not DASHBOARD_TOKEN:
            roles.add("dashboard")
    if _same(value, DASHBOARD_TOKEN):
        roles.add("dashboard")
    if _same(value, VIEWER_TOKEN):
        roles.add("viewer")
    return roles


@app.middleware("http")
async def check_token_role(request, call_next):
    """Each route still calls authorize(); this adds which kind of token may use it."""
    path = request.url.path
    if path.startswith("/api/") and path != "/api/health":
        roles = token_roles(request.headers.get("x-modelharbor-token"))
        route = request.method + " " + path
        if roles and AGENT_ROUTES.match(route):
            if "agent" not in roles:
                return JSONResponse({"detail": "Only the PC's agent token can use this route"}, status_code=403)
        elif roles and "dashboard" not in roles:
            if "viewer" not in roles or not (request.method == "GET" or path in VIEWER_POSTS):
                return JSONResponse({"detail": "This token is read-only" if "viewer" in roles else
                                     "The agent token can't use the dashboard; use the dashboard token"}, status_code=403)
    return await call_next(request)


@app.get("/api/session")
def session_info(x_modelharbor_token: str | None = Header(default=None)):
    """What the dashboard's token may do, so it can hide buttons a read-only token can't use."""
    authorize(x_modelharbor_token)
    roles = token_roles(x_modelharbor_token)
    return {"role": "dashboard" if "dashboard" in roles else "viewer" if "viewer" in roles else "agent"}

@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(STATIC / "index.html")

@app.get("/manifest.webmanifest", include_in_schema=False)
def manifest():
    return FileResponse(STATIC / "manifest.webmanifest", media_type="application/manifest+json")

@app.get("/sw.js", include_in_schema=False)
def service_worker():
    # Served from the root so its scope covers the whole dashboard.
    return FileResponse(STATIC / "sw.js", media_type="text/javascript", headers={"Cache-Control": "no-cache"})

class ModelRecord(BaseModel):
    device: str = Field(min_length=1, max_length=100)
    path: str = Field(min_length=1, max_length=4096)
    name: str = Field(min_length=1, max_length=512)
    kind: str = Field(min_length=1, max_length=64)
    size_bytes: int = Field(ge=0)
    modified_ns: int = Field(ge=0)
    file_id: str | None = Field(default=None, max_length=64)
    # File SHA-256 for ComfyUI files; registry manifest digest for Ollama models.
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    # SHA-256 of a safetensors file's tensor data only (Civitai AutoV3), unchanged by metadata edits.
    weights_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    trigger_words: list[str] | str | None = None
    base_model_guess: str | None = Field(default=None, max_length=100)
    meta_title: str | None = Field(default=None, max_length=250)
    # LLM servers: where the model came from (Lemonade "owner/repo:variant" or a local path).
    checkpoint: str | None = Field(default=None, max_length=1024)
    update_available: bool | None = None
    runtime_meta: dict | None = None

class Hardware(BaseModel):
    gpu: str | None = Field(default=None, max_length=120)
    vendor: str | None = Field(default=None, pattern=r"^(nvidia|amd|intel|other)$")
    vram_bytes: int | None = Field(default=None, ge=0)
    ram_bytes: int | None = Field(default=None, ge=0)

class LemonadeInfo(BaseModel):
    host: str | None = Field(default=None, max_length=253)
    gpu: str | None = Field(default=None, max_length=120)
    vendor: str | None = Field(default=None, pattern=r"^(nvidia|amd|intel|other)$")
    vram_bytes: int | None = Field(default=None, ge=0)
    ram_bytes: int | None = Field(default=None, ge=0)
    free_bytes: int | None = Field(default=None, ge=0)

class LMStudioInfo(BaseModel):
    status: str | None = Field(default=None, pattern=r"^(connected|unavailable|disabled)$")
    error: str | None = Field(default=None, max_length=250)
    host: str | None = Field(default=None, max_length=253)
    gpu: str | None = Field(default=None, max_length=120)
    vendor: str | None = Field(default=None, pattern=r"^(nvidia|amd|intel|other)$")
    vram_bytes: int | None = Field(default=None, ge=0)
    ram_bytes: int | None = Field(default=None, ge=0)

class OllamaInfo(BaseModel):
    host: str | None = Field(default=None, max_length=253)
    local: bool | None = None  # Ollama runs on the agent's own PC, so the agent's hardware is Ollama's

class Heartbeat(BaseModel):
    device: str = Field(min_length=1, max_length=100)
    comfyui_count: int = Field(ge=0)
    ollama_count: int | None = Field(default=None, ge=0)
    lemonade_count: int | None = Field(default=None, ge=0)
    lemonade: LemonadeInfo | None = None  # the Lemonade PC, which may not be the agent's PC
    lmstudio_count: int | None = Field(default=None, ge=0)
    lmstudio: LMStudioInfo | None = None
    unsloth_count: int | None = Field(default=None, ge=0)
    unsloth: LMStudioInfo | None = None
    llamaserver_count: int | None = Field(default=None, ge=0)
    llamaserver: LMStudioInfo | None = None  # a llama-server in router mode, which may not be on the agent's PC
    llamacpp_count: int | None = Field(default=None, ge=0)  # GGUF files in the llama.cpp models folder
    ollama: OllamaInfo | None = None
    hardware: Hardware | None = None

class Inventory(BaseModel):
    device: str
    models: list[ModelRecord]

# shortcut: database paths this process already set up; a file deleted while running needs a restart.
_migrated = set()

def connect():
    DB.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB, timeout=30)
    if DB not in _migrated:
        _use_wal(db)
        _migrate(db)
        _migrated.add(DB)
    return db

def _use_wal(db):
    """Write-ahead logging: the agents' job polls and the dashboard keep reading while the source checks or an
    inventory upload write. The setting is stored in the database file, so this runs once per process.
    MODELHARBOR_SQLITE_WAL=0 keeps the old rollback journal, for a database on a network share (NFS or SMB),
    where WAL's shared memory file does not work."""
    if os.environ.get("MODELHARBOR_SQLITE_WAL", "1") == "0":
        return
    try:
        db.execute("PRAGMA journal_mode=WAL")
    except sqlite3.OperationalError:  # another connection holds a lock; the next process start tries again
        pass

def _migrate(db):
    db.execute("""CREATE TABLE IF NOT EXISTS models (
        device TEXT NOT NULL, path TEXT NOT NULL, name TEXT NOT NULL,
        kind TEXT NOT NULL, size_bytes INTEGER NOT NULL, modified_ns INTEGER NOT NULL,
        PRIMARY KEY (device, path))""")
    columns = [row[1] for row in db.execute("PRAGMA table_info(models)")]
    for column in ("file_id", "sha256", "weights_sha256", "trigger_words", "base_model_guess", "meta_title",
                   "checkpoint", "update_available", "runtime_meta"):
        if column not in columns:
            db.execute(f"ALTER TABLE models ADD COLUMN {column} TEXT")
    db.execute("""CREATE TABLE IF NOT EXISTS agent_heartbeats
        (device TEXT PRIMARY KEY, last_seen INTEGER NOT NULL,
         comfyui_count INTEGER NOT NULL, ollama_count INTEGER)""")
    heartbeat_columns = [row[1] for row in db.execute("PRAGMA table_info(agent_heartbeats)")]
    if "hardware" not in heartbeat_columns:
        db.execute("ALTER TABLE agent_heartbeats ADD COLUMN hardware TEXT")  # JSON from the agent
    if "lemonade_count" not in heartbeat_columns:
        db.execute("ALTER TABLE agent_heartbeats ADD COLUMN lemonade_count INTEGER")
    if "lemonade" not in heartbeat_columns:
        db.execute("ALTER TABLE agent_heartbeats ADD COLUMN lemonade TEXT")  # JSON from the agent
    if "lmstudio_count" not in heartbeat_columns:
        db.execute("ALTER TABLE agent_heartbeats ADD COLUMN lmstudio_count INTEGER")
    if "lmstudio" not in heartbeat_columns:
        db.execute("ALTER TABLE agent_heartbeats ADD COLUMN lmstudio TEXT")
    if "llamacpp_count" not in heartbeat_columns:
        db.execute("ALTER TABLE agent_heartbeats ADD COLUMN llamacpp_count INTEGER")
    if "ollama" not in heartbeat_columns:
        db.execute("ALTER TABLE agent_heartbeats ADD COLUMN ollama TEXT")  # JSON: where Ollama runs
    if "unsloth_count" not in heartbeat_columns:
        db.execute("ALTER TABLE agent_heartbeats ADD COLUMN unsloth_count INTEGER")
    if "unsloth" not in heartbeat_columns:
        db.execute("ALTER TABLE agent_heartbeats ADD COLUMN unsloth TEXT")
    if "llamaserver_count" not in heartbeat_columns:
        db.execute("ALTER TABLE agent_heartbeats ADD COLUMN llamaserver_count INTEGER")
    if "llamaserver" not in heartbeat_columns:
        db.execute("ALTER TABLE agent_heartbeats ADD COLUMN llamaserver TEXT")  # JSON from the agent
    db.execute("""CREATE TABLE IF NOT EXISTS agent_status (
        device TEXT PRIMARY KEY, phase TEXT NOT NULL, done INTEGER, total INTEGER,
        done_bytes INTEGER, total_bytes INTEGER, current TEXT, message TEXT,
        started_at INTEGER, updated_at INTEGER, worker_seen INTEGER, scan_requested_at INTEGER)""")
    ensure_tables(db)
    ensure_source_tables(db)
    downloads.ensure_tables(db)
    credentials.ensure_tables(db)
    deletes.ensure_tables(db)
    converts.ensure_tables(db)
    benchmarks.ensure_tables(db)
    llm_config.ensure_tables(db)
    workflow_audit.ensure_tables(db)
    extensions.ensure_tables(db)
    db.commit()

class WorkflowDependencyRecord(BaseModel):
    name: str = Field(min_length=1, max_length=512)
    kind: str = Field(default="model", max_length=60)
    nodes: list[str] = Field(default_factory=list, max_length=100)
    url: str | None = Field(default=None, max_length=512)
    directory: str | None = Field(default=None, max_length=60)

class WorkflowRecord(BaseModel):
    device: str = Field(min_length=1, max_length=100)
    path: str = Field(min_length=1, max_length=4096)
    name: str = Field(min_length=1, max_length=512)
    relative_path: str = Field(min_length=1, max_length=1024)
    size_bytes: int = Field(ge=0)
    modified_ns: int = Field(ge=0)
    dependencies: list[WorkflowDependencyRecord] = Field(default_factory=list, max_length=500)
    node_types: list[dict] = Field(default_factory=list, max_length=2000)

class WorkflowInventory(BaseModel):
    device: str = Field(min_length=1, max_length=100)
    workflows: list[WorkflowRecord] = Field(default_factory=list, max_length=2000)

@app.post("/api/workflows/inventory")
def workflow_inventory(payload: WorkflowInventory, x_modelharbor_token: str | None = Header(default=None)):
    """Store ComfyUI workflows discovered by an agent on its PC."""
    authorize(x_modelharbor_token)
    if any(w.device != payload.device for w in payload.workflows):
        raise HTTPException(422, "Invalid workflow inventory")
    with closing(connect()) as db:
        with db:
            workflow_audit.save_workflows(
                db, payload.device,
                [w.model_dump(exclude_none=True) for w in payload.workflows],
            )
    return {"device": payload.device, "count": len(payload.workflows)}

@app.get("/api/workflows")
def list_workflows(device: str = "", x_modelharbor_token: str | None = Header(default=None)):
    """List installed ComfyUI workflows with live missing/installed model status."""
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        return {"workflows": workflow_audit.list_workflows(db, device)}

@app.get("/api/workflows/candidates")
def workflow_candidates(name: str = Query(min_length=1, max_length=512), kind: str = "", url: str = "", agent: str = "",
                        x_modelharbor_token: str | None = Header(default=None)):
    """Find downloadable models from Civitai and Hugging Face for a missing workflow dependency."""
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        shas, hw = browse.local_shas(db), _hardware(db, agent)
    return workflow_audit.find_candidates(name, kind=kind, url=url, shas=shas, hw=hw)

class WorkflowAuditRequest(BaseModel):
    workflow: dict
    device: str = ""

@app.post("/api/workflows/audit")
def audit_workflow(payload: WorkflowAuditRequest, x_modelharbor_token: str | None = Header(default=None)):
    """Analyze a client-supplied workflow without storing or executing it."""
    authorize(x_modelharbor_token)
    if len(json.dumps(payload.workflow)) > 2_000_000:
        raise HTTPException(413, "Workflow exceeds 2 MB")
    with closing(connect()) as db:
        rows = db.execute("SELECT device,path,name FROM models WHERE device LIKE '%:comfyui'").fetchall()
        return workflow_audit.audit(payload.workflow,
            [{"device": row[0], "path": row[1], "name": row[2]} for row in rows], payload.device, db=db)

class ExtensionPackRecord(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    path: str = Field(min_length=1, max_length=4096)
    repo_url: str | None = Field(default=None, max_length=512)

class ExtensionInventory(BaseModel):
    device: str = Field(min_length=1, max_length=100)
    packs: list[ExtensionPackRecord] = Field(default_factory=list, max_length=1000)
    node_types: list[str] | None = Field(default=None, max_length=20000)

class ExtensionInstallRequest(BaseModel):
    agent: str = Field(min_length=1, max_length=100)
    repo_url: str = Field(min_length=1, max_length=512)
    pack_name: str | None = Field(default=None, max_length=120)

class ExtensionResultRequest(BaseModel):
    agent: str = Field(min_length=1, max_length=100)
    state: str = Field(pattern=r"^(done|failed)$")
    error: str | None = Field(default=None, max_length=500)
    installed_path: str | None = Field(default=None, max_length=4096)
    note: str | None = Field(default=None, max_length=500)

@app.post("/api/extensions/inventory")
def extension_inventory(payload: ExtensionInventory, x_modelharbor_token: str | None = Header(default=None)):
    """Store ComfyUI custom_nodes packs and optional /object_info node types reported by an agent."""
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        with db:
            extensions.save_inventory(
                db, payload.device,
                [p.model_dump() for p in payload.packs],
                payload.node_types,
            )
    return {"device": payload.device, "packs": len(payload.packs),
            "node_types": len(payload.node_types) if payload.node_types is not None else None}

@app.get("/api/extensions/jobs")
def extension_jobs(x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        return {"jobs": extensions.list_jobs(db)}

@app.post("/api/extensions/install", status_code=202)
def install_extension(payload: ExtensionInstallRequest, x_modelharbor_token: str | None = Header(default=None)):
    """Queue a ComfyUI custom node extension install on a connected PC."""
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        with db:
            return extensions.create_job(db, payload.agent, payload.repo_url, payload.pack_name)

@app.get("/api/extensions/next")
def next_extension_job(agent: str = Query(min_length=1, max_length=100),
                       x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        with db:
            job = extensions.claim_next(db, agent)
    if not job:
        return JSONResponse(status_code=204, content=None)
    return job

@app.post("/api/extensions/{job_id}/result")
def finish_extension_job(job_id: int, payload: ExtensionResultRequest,
                         x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        with db:
            return extensions.finish_job(db, job_id, payload.agent, payload.state,
                                         payload.error, payload.installed_path, payload.note)

@app.get("/api/health")
def health():
    return {"status": "ok"}

@app.get("/api/models")
def models(x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        fields = ("device","path","name","kind","size_bytes","modified_ns","file_id","sha256","trigger_words","base_model_guess","meta_title",
                  "checkpoint","update_available","runtime_meta")
        rows = db.execute(f"SELECT {','.join(fields)} FROM models ORDER BY device,kind,name").fetchall()
        hidden = _unreachable_runtimes(db)
        records = [dict(zip(fields, row)) for row in rows if row[0] not in hidden]
        for record in records:
            try:
                record["runtime_meta"] = json.loads(record["runtime_meta"]) if record["runtime_meta"] else None
            except (TypeError, ValueError):
                record["runtime_meta"] = None
        return enrich(annotate(db, records))

def _unreachable_runtimes(db):
    """Inventory devices ("pc:lemonade") of LLM servers the agent could not reach on its last sync.
    The agent keeps their old list so it returns when the server is back; until then it is not shown."""
    hidden = set()
    for device, ollama, lemonade, lmstudio, llamacpp, unsloth, router in db.execute(
            "SELECT device,ollama_count,lemonade_count,lmstudio,llamacpp_count,unsloth,llamaserver FROM agent_heartbeats"):
        if ollama is None:
            hidden.add(device + ":ollama")
        # The agent clears llama.cpp's list when it is not configured, so None means its folder was missing.
        if llamacpp is None:
            hidden.add(device + ":llamacpp")
        if lemonade is None:
            hidden.add(device + ":lemonade")
        # The LM Studio count is kept across failed syncs, so its reported status decides.
        try:
            if lmstudio and json.loads(lmstudio).get("status") != "connected":
                hidden.add(device + ":lmstudio")
        except (TypeError, ValueError, AttributeError):
            pass
        try:
            if unsloth and json.loads(unsloth).get("status") != "connected":
                hidden.add(device + ":unsloth")
        except (TypeError, ValueError, AttributeError):
            hidden.add(device + ":unsloth")
        if router and llamaserver.json_object(router).get("status") != "connected":
            hidden.add(device + ":llamaserver")
    return hidden

def authorize(value):
    """Any configured token; check_token_role decides which routes each kind may use."""
    if not token_roles(value):
        raise HTTPException(status_code=401, detail="Unauthorized")

@app.post("/api/inventory")
def inventory(payload: Inventory, x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    if len(payload.models) > 100000 or any(m.device != payload.device for m in payload.models):
        raise HTTPException(status_code=422, detail="Invalid inventory")
    with closing(connect()) as db:
        with db:
            if payload.device.endswith(":llamaserver"):
                sizes = llamaserver.known_sizes(db, payload.device)
                for m in payload.models:
                    m.size_bytes = m.size_bytes or sizes.get(m.path.casefold(), 0)
                    llamaserver.apply_estimate(m)
            db.execute("DELETE FROM models WHERE device=?", (payload.device,))
            db.executemany("""INSERT INTO models (device,path,name,kind,size_bytes,modified_ns,file_id,sha256,weights_sha256,trigger_words,base_model_guess,meta_title,checkpoint,update_available,runtime_meta)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                [(m.device,m.path,m.name,m.kind,m.size_bytes,m.modified_ns,m.file_id,m.sha256,m.weights_sha256,json.dumps(m.trigger_words) if isinstance(m.trigger_words, list) else m.trigger_words,m.base_model_guess,m.meta_title,
                  m.checkpoint,None if m.update_available is None else int(m.update_available),
                  json.dumps(m.runtime_meta, separators=(",", ":")) if m.runtime_meta is not None else None) for m in payload.models])
            db.execute("""UPDATE selected_matches SET local_size=(SELECT size_bytes FROM models WHERE models.device=selected_matches.device AND models.path=selected_matches.path), local_modified_ns=(SELECT modified_ns FROM models WHERE models.device=selected_matches.device AND models.path=selected_matches.path) WHERE EXISTS (SELECT 1 FROM models WHERE models.device=selected_matches.device AND models.path=selected_matches.path)""")
    return {"device": payload.device, "count": len(payload.models)}

@app.post("/api/agents/heartbeat")
def heartbeat(payload: Heartbeat, x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        with db:
            hardware = payload.hardware and payload.hardware.model_dump_json()
            lemonade = payload.lemonade and payload.lemonade.model_dump_json()
            lmstudio = payload.lmstudio and payload.lmstudio.model_dump_json()
            ollama = payload.ollama and payload.ollama.model_dump_json()
            unsloth = payload.unsloth and payload.unsloth.model_dump_json()
            db.execute("""INSERT INTO agent_heartbeats (device,last_seen,comfyui_count,ollama_count,lemonade_count,lemonade,hardware,lmstudio_count,lmstudio,llamacpp_count,ollama)
                VALUES (?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(device) DO UPDATE SET last_seen=excluded.last_seen,
                ollama=COALESCE(excluded.ollama,agent_heartbeats.ollama),
                comfyui_count=excluded.comfyui_count,ollama_count=excluded.ollama_count,
                lemonade_count=excluded.lemonade_count,
                lemonade=COALESCE(excluded.lemonade,agent_heartbeats.lemonade),
                hardware=COALESCE(excluded.hardware,agent_heartbeats.hardware),
                lmstudio_count=COALESCE(excluded.lmstudio_count,agent_heartbeats.lmstudio_count),
                lmstudio=COALESCE(excluded.lmstudio,agent_heartbeats.lmstudio),
                llamacpp_count=excluded.llamacpp_count""",
                (payload.device, int(time.time()), payload.comfyui_count, payload.ollama_count,
                 payload.lemonade_count, lemonade, hardware, payload.lmstudio_count, lmstudio, payload.llamacpp_count, ollama))
            if payload.unsloth is not None:
                db.execute("UPDATE agent_heartbeats SET unsloth_count=?,unsloth=? WHERE device=?",
                           (payload.unsloth_count, unsloth, payload.device))
            if payload.llamaserver is not None:
                db.execute("UPDATE agent_heartbeats SET llamaserver_count=?,llamaserver=? WHERE device=?",
                           (payload.llamaserver_count, payload.llamaserver.model_dump_json(), payload.device))
    return {"ok": True}

@app.get("/api/agents")
def agents(x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        rows = db.execute("""SELECT h.device,h.last_seen,h.comfyui_count,h.ollama_count,
            s.phase,s.done,s.total,s.done_bytes,s.total_bytes,s.current,s.message,s.started_at,s.updated_at,
            s.worker_seen,s.scan_requested_at,h.hardware,h.lemonade_count,h.lemonade,h.lmstudio_count,h.lmstudio,h.llamacpp_count,h.unsloth_count,h.unsloth,h.llamaserver_count,h.llamaserver
            FROM agent_heartbeats h LEFT JOIN agent_status s ON s.device=h.device ORDER BY h.device""").fetchall()
    now = int(time.time())
    result = []
    for r in rows:
        worker_seen = r[13] or 0
        status = dict(zip(("phase", "done", "total", "done_bytes", "total_bytes", "current", "message",
                           "started_at", "updated_at"), r[4:13])) if r[12] else None  # None until a sync reports
        result.append({"device": r[0], "last_seen": r[1], "online": now - max(r[1], worker_seen) <= 3900,
            "comfyui_count": r[2], "ollama_count": r[3], "lemonade_count": r[16],
            "lemonade": json.loads(r[17]) if r[17] else None, "status": status,
            "lmstudio_count": r[18], "lmstudio": json.loads(r[19]) if r[19] else None, "llamacpp_count": r[20],
            "unsloth_count": r[21], "unsloth": json.loads(r[22]) if r[22] else None,
            "llamaserver_count": r[23], "llamaserver": json.loads(r[24]) if r[24] else None,
            # The worker polls every ~20 s, so two minutes of silence means it is not running.
            "worker_running": now - worker_seen <= 120, "worker_seen": worker_seen or None,
            "scan_requested": bool(r[14]), "hardware": json.loads(r[15]) if r[15] else None})
    return result

@app.delete("/api/agents/{device}")
def remove_agent(device: str, x_modelharbor_token: str | None = Header(default=None)):
    """Forget an offline PC and its app records; never request filesystem deletion."""
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        with db:
            # Serialize the online check with heartbeats and worker polls.
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("""SELECT h.last_seen,COALESCE(s.worker_seen,0)
                FROM agent_heartbeats h LEFT JOIN agent_status s ON s.device=h.device
                WHERE h.device=?""", (device,)).fetchone()
            if row is None:
                raise HTTPException(404, "Unknown device")
            if int(time.time()) - max(row) <= 3900:
                raise HTTPException(409, "This device is online. Stop its agent before removing it.")
            sources = (device, *(device + ":" + runtime for runtime in
                                ("comfyui", "ollama", "lemonade", "lmstudio", "llamacpp", "unsloth", "llamaserver")))
            placeholders = ",".join("?" for _ in sources)
            removed = db.execute(f"DELETE FROM models WHERE device IN ({placeholders})", sources).rowcount
            for table in ("selected_matches", "hash_jobs", "comfyui_workflows", "comfyui_extensions", "comfyui_node_types"):
                db.execute(f"DELETE FROM {table} WHERE device IN ({placeholders})", sources)
            for table in ("download_jobs", "delete_jobs", "convert_jobs", "model_config_jobs", "model_benchmarks"):
                db.execute(f"DELETE FROM {table} WHERE agent=? OR device IN ({placeholders})", (device, *sources))
            db.execute("DELETE FROM extension_jobs WHERE agent=?", (device,))
            # LLM server models are marked local only by device and path (ignore_key), not by hash.
            for source in sources:
                db.execute("DELETE FROM match_ignored WHERE substr(sha256,1,?)=?",
                           (len(ignore_key(source, "", None)), ignore_key(source, "", None)))
            db.execute("DELETE FROM agent_status WHERE device=?", (device,))
            db.execute("DELETE FROM agent_heartbeats WHERE device=?", (device,))
    return {"ok": True, "device": device, "models_removed": removed}

def _hardware(db, agent, column="hardware"):
    """The agent PC's hardware, or with column="lemonade"/"lmstudio" that LLM runtime's PC,
    as the agent last reported it."""
    row = db.execute(f"SELECT {column} FROM agent_heartbeats WHERE device=?", (agent,)).fetchone() if agent else None
    return json.loads(row[0]) if row and row[0] else None

def _custom_hardware(vram_gb: float | None, ram_gb: float | None, vendor: str | None, gpu: str | None = None):
    if vram_gb is None and ram_gb is None:
        return None
    v = (vendor or "other").lower()
    if v not in ("nvidia", "amd", "intel", "other"):
        v = "other"
    return {
        "gpu": gpu or (f"{vram_gb:g} GB {v.upper()}" if vram_gb else "Custom PC"),
        "vendor": v,
        "vram_bytes": int(max(0.0, vram_gb or 0.0) * fit.GB),
        "ram_bytes": int(max(0.0, ram_gb or 0.0) * fit.GB),
    }

@app.get("/api/hardware/guide")
def hardware_guide_endpoint(vram_gb: float = Query(default=0, ge=0, le=1024),
                            ram_gb: float = Query(default=16, ge=0, le=4096),
                            vendor: str = Query(default="nvidia"),
                            gpu: str = Query(default="", max_length=120),
                            x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    return fit.hardware_guide(vram_gb, ram_gb, vendor, gpu or None)

def _llm_hardware(db, agent):
    """Hardware reported for a remote LLM runtime, when the agent can identify it."""
    return _hardware(db, agent, "lemonade") or _hardware(db, agent, "lmstudio")

def _runtime_hardware(db, agent):
    """The PC each LLM server runs on. llama.cpp's models folder and Ollama are on the agent's own PC;
    Lemonade and LM Studio report their own hardware, which may be another PC's."""
    hw = _hardware(db, agent)
    ollama = _hardware(db, agent, "ollama")
    unsloth = _hardware(db, agent, "unsloth")
    if not unsloth or unsloth.get("status") != "connected" or not (unsloth.get("vram_bytes") or unsloth.get("ram_bytes")):
        unsloth = None
    router = _hardware(db, agent, "llamaserver")
    if not router or router.get("status") != "connected" or not (router.get("vram_bytes") or router.get("ram_bytes")):
        router = None
    # Ollama on another machine (ollama_url): its hardware is unknown, so its files go unrated.
    return {"llamacpp": hw, "ollama": None if ollama and ollama.get("local") is False else hw, "lemonade": _hardware(db, agent, "lemonade"),
            "lmstudio": _hardware(db, agent, "lmstudio"), "unsloth": unsloth, "llamaserver": router}

class AgentStatus(BaseModel):
    device: str = Field(min_length=1, max_length=100)
    phase: str = Field(pattern=r"^(scanning|hashing|uploading|idle|error)$")
    done: int | None = Field(default=None, ge=0)
    total: int | None = Field(default=None, ge=0)
    done_bytes: int | None = Field(default=None, ge=0)
    total_bytes: int | None = Field(default=None, ge=0)
    current: str | None = Field(default=None, max_length=1024)
    message: str | None = Field(default=None, max_length=300)

@app.post("/api/agents/status")
def agent_status(payload: AgentStatus, x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    now = int(time.time())
    with closing(connect()) as db:
        with db:
            db.execute("""INSERT INTO agent_status (device,phase,done,total,done_bytes,total_bytes,current,message,
                started_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?) ON CONFLICT(device) DO UPDATE SET
                phase=excluded.phase,done=excluded.done,total=excluded.total,done_bytes=excluded.done_bytes,
                total_bytes=excluded.total_bytes,current=excluded.current,message=excluded.message,
                started_at=CASE WHEN excluded.phase='scanning' AND agent_status.phase!='scanning'
                    THEN excluded.started_at ELSE COALESCE(agent_status.started_at,excluded.started_at) END,
                updated_at=excluded.updated_at""",
                (payload.device, payload.phase, payload.done, payload.total, payload.done_bytes,
                 payload.total_bytes, payload.current, payload.message, now, now))
    return {"ok": True}

@app.post("/api/agents/{device}/scan", status_code=202)
def request_scan(device: str, x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        with db:
            if not db.execute("SELECT 1 FROM agent_heartbeats WHERE device=?", (device,)).fetchone():
                raise HTTPException(404, "Unknown device")
            db.execute("""INSERT INTO agent_status (device,phase,scan_requested_at) VALUES (?,'idle',?)
                ON CONFLICT(device) DO UPDATE SET scan_requested_at=excluded.scan_requested_at""",
                (device, int(time.time())))
    return {"ok": True}

@app.get("/api/agents/{device}/scan-request")
def take_scan_request(device: str, x_modelharbor_token: str | None = Header(default=None)):
    """Polled by the agent's background worker; also records that the worker is alive."""
    authorize(x_modelharbor_token)
    now = int(time.time())
    with closing(connect()) as db:
        with db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT scan_requested_at FROM agent_status WHERE device=?", (device,)).fetchone()
            db.execute("""INSERT INTO agent_status (device,phase,worker_seen) VALUES (?,'idle',?)
                ON CONFLICT(device) DO UPDATE SET worker_seen=excluded.worker_seen,scan_requested_at=NULL""",
                (device, now))
    return {"scan": bool(row and row[0])}

@app.get("/api/discovery/{provider}")
def discover(provider: str, q: str, x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    return {"provider": provider, "query": q, "verified": False,
            "results": provider_search(provider, q)}

def _gguf_shape(repo, files):
    """The LLM's shape read from one of its GGUFs (all quants of a model share it), or None."""
    path = next((f["path"] for f in files if fit.importable_gguf(f["path"])), None)
    return gguf_meta.read_header(repo, path) if path else None

@app.get("/api/huggingface/repository")
def huggingface_repository(repo: str, q: str = "", agent: str = "",
                           context: int = Query(default=fit.DEFAULT_CONTEXT, ge=512, le=1_048_576),
                           vram_gb: float | None = Query(default=None, ge=0, le=1024),
                           ram_gb: float | None = Query(default=None, ge=0, le=4096),
                           vendor: str | None = Query(default=None),
                           x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    custom = _custom_hardware(vram_gb, ram_gb, vendor)
    with closing(connect()) as db:
        shas, hw, llm_hw, lmstudio_hw = browse.local_shas(db), custom or _hardware(db, agent), custom or _llm_hardware(db, agent), custom or _hardware(db, agent, "lmstudio")
        runtime_hw = _runtime_hardware(db, agent)
    if custom:
        runtime_hw = {k: (v or custom) for k, v in runtime_hw.items()}
    listing = browse.mark_huggingface(list_model_files(repo, q), shas)
    shape = _gguf_shape(repo, listing["files"])
    listing = fit.annotate_listing(listing, hw, llm_hw, lmstudio_hw, runtime_hw, context, shape and shape["kv_bytes_per_token"],
                                     bool(shape.get("experts")) if shape else None,
                                     kv_fixed=shape and shape.get("kv_fixed_bytes"))
    listing["gguf"], listing["context"] = shape, context
    return listing

@app.get("/api/huggingface/inspect")
def huggingface_inspect(url: str, agent: str = "",
                        context: int = Query(default=fit.DEFAULT_CONTEXT, ge=512, le=1_048_576),
                        vram_gb: float | None = Query(default=None, ge=0, le=1024),
                        ram_gb: float | None = Query(default=None, ge=0, le=4096),
                        vendor: str | None = Query(default=None),
                        x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    try:
        data = inspect_huggingface(url)
    except (OSError, ValueError) as exc:
        raise HTTPException(502, f"Hugging Face is unavailable right now: {exc}") from exc
    custom = _custom_hardware(vram_gb, ram_gb, vendor)
    with closing(connect()) as db:
        shas, hw, llm_hw = browse.local_shas(db), custom or _hardware(db, agent), custom or _llm_hardware(db, agent)
        lmstudio_hw, runtime_hw = custom or _hardware(db, agent, "lmstudio"), _runtime_hardware(db, agent)
    if custom:
        runtime_hw = {k: (v or custom) for k, v in runtime_hw.items()}
    # Reading the header costs one small ranged request; only worth it for a model an LLM server runs.
    shape = _gguf_shape(data["repository"], data["files"]) if data.get("model_type") == "LLM" else None
    data["gguf"], data["context"] = shape, context
    annotated = fit.annotate_listing(browse.mark_huggingface({"files": data["files"]}, shas), hw, llm_hw, lmstudio_hw,
                                     runtime_hw, context, shape and shape["kv_bytes_per_token"],
                                     bool(shape.get("experts")) if shape else None,
                                     kv_fixed=shape and shape.get("kv_fixed_bytes"))
    data["files"] = annotated["files"]
    if data.get("primary_file"):
        match = next((f for f in data["files"] if f["path"] == data["primary_file"]["path"]), None)
        if match:
            data["primary_file"] = match
    return recommend_primary(data)

class VerifyRequest(BaseModel):
    device: str = Field(min_length=1,max_length=100)
    path: str = Field(min_length=1,max_length=4096)
    repository: str = Field(min_length=3,max_length=193)
    remote_path: str = Field(min_length=1,max_length=1024)

class HashReport(BaseModel):
    device: str = Field(min_length=1,max_length=100)
    sha256: str | None = Field(default=None,max_length=64)
    error: str | None = Field(default=None,max_length=300)

@app.post("/api/hash-jobs",status_code=202)
def create_hash_job(payload: VerifyRequest,x_modelharbor_token: str | None=Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        with db:
            known = db.execute("SELECT sha256 FROM models WHERE device=? AND path=?",(payload.device,payload.path)).fetchone()
            # The agent already hashed this file during inventory, so no worker round trip is needed.
            return queue_job(db,payload.device,payload.path,payload.repository,payload.remote_path,known and known[0])

@app.get("/api/hash-jobs/next")
def next_hash_job(device: str,x_modelharbor_token: str | None=Header(default=None)):
    authorize(x_modelharbor_token)
    if not 1 <= len(device) <= 100 or not device.endswith(":comfyui"):
        raise HTTPException(422,"Unsupported device")
    with closing(connect()) as db:
        with db:
            return {"job":claim_job(db,device)}

@app.post("/api/hash-jobs/{job_id}/result")
def report_hash(job_id: str,payload: HashReport,x_modelharbor_token: str | None=Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        with db:
            return finish_job(db,job_id,payload.device,payload.sha256,payload.error)

@app.get("/api/hash-jobs/{job_id}")
def hash_status(job_id: str,x_modelharbor_token: str | None=Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        return get_job(db,job_id)

@app.post("/api/hash-jobs/{job_id}/select")
def confirm_hash_match(job_id: str,x_modelharbor_token: str | None=Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        with db:
            return select_match(db,job_id)

@app.get("/api/selected-matches")
def selected_matches(x_modelharbor_token: str | None=Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        return selected_for_inventory(db)

class DownloadRequest(BaseModel):
    device: str = Field(min_length=1, max_length=100)
    path: str = Field(min_length=1, max_length=4096)

class DownloadProgress(BaseModel):
    agent: str = Field(min_length=1, max_length=100)
    bytes_done: int = Field(ge=0)
    runtime_job_id: str | None = Field(default=None, max_length=200)

class DownloadResult(BaseModel):
    agent: str = Field(min_length=1, max_length=100)
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    error: str | None = Field(default=None, max_length=300)
    result_path: str | None = Field(default=None, max_length=4096)

@app.post("/api/downloads", status_code=202)
def create_download(payload: DownloadRequest, x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        with db:
            return downloads.create(db, payload.device, payload.path)

@app.post("/api/downloads/update-all", status_code=202)
def update_all_downloads(x_modelharbor_token: str | None = Header(default=None)):
    """Queue a download of every available update, as if each model's Download update button was pressed."""
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        with db:
            return downloads.update_all(db, _unreachable_runtimes(db))

@app.get("/api/downloads")
def list_downloads(x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        return downloads.recent(db)


class ProviderTokenInput(BaseModel):
    token: str = Field(min_length=1, max_length=512)

# The one place for the download sites' tokens: the dashboard's Tokens dialog. The NAS keeps them encrypted,
# uses the Hugging Face token for its own file listings, and hands each job's token to the PC's agent.
TOKEN_TESTS = {
    "civitai": ("https://civitai.com/api/v1/models?limit=1", "Civitai"),
    "huggingface": ("https://huggingface.co/api/whoami-v2", "Hugging Face"),
}

@app.get("/api/settings/{provider}")
def provider_token_status(provider: str, x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        saved = credentials.configured(db, provider)
    from_env = provider == "huggingface" and bool(os.environ.get("MODELHARBOR_HF_TOKEN", "").strip())
    return {"configured": saved or from_env, "saved": saved, "from_environment": from_env and not saved}

@app.put("/api/settings/{provider}")
def provider_token_save(provider: str, payload: ProviderTokenInput, x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        with db:
            credentials.set_token(db, payload.token, provider)
    hf_repository.clear_cache()
    return {"configured": True, "saved": True}

@app.delete("/api/settings/{provider}")
def provider_token_remove(provider: str, x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        with db:
            credentials.delete_token(db, provider)
    hf_repository.clear_cache()
    return {"configured": False, "saved": False}

@app.post("/api/settings/{provider}/test")
def provider_token_test(provider: str, x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        secret = credentials.get_token(db, provider)
    if not secret and provider == "huggingface":
        secret = os.environ.get("MODELHARBOR_HF_TOKEN", "").strip() or None
    url, site = TOKEN_TESTS[provider]
    if not secret:
        raise HTTPException(409, f"No {site} token saved")
    import urllib.request
    import urllib.error
    try:
        req = urllib.request.Request(url, headers={"Authorization": "Bearer " + secret, "User-Agent": "ModelHarbor/1.0"})
        with urllib.request.urlopen(req, timeout=12) as response:
            if response.status != 200:
                raise HTTPException(502, f"{site} test failed")
            body = response.read(200_000)
    except urllib.error.HTTPError as exc:
        raise HTTPException(400, f"{site} rejected the token") from exc
    except urllib.error.URLError as exc:
        raise HTTPException(503, f"{site} is unreachable") from exc
    if provider == "huggingface":
        try:
            name = json.loads(body).get("name")
        except (ValueError, AttributeError):
            name = None
        return {"reachable": True, "note": f"Token works (account: {name}). Gated models also need you to accept "
                                           "their licence on huggingface.co." if name else "Token works"}
    return {"reachable": True, "note": "API reachable; download permissions may differ"}

def _saved_hf_token():
    try:
        with closing(connect()) as db:
            return credentials.get_token(db, "huggingface")
    except (HTTPException, sqlite3.Error, OSError):
        return None

hf_repository.saved_token = _saved_hf_token

def _job_tokens(db, job):
    """The token the PC's agent needs for this download, from the dashboard's Tokens dialog."""
    url = job.get("url") or ""
    if job["provider"] == "civitai":
        job["civitai_token"] = credentials.get_token(db, "civitai")
    elif job["provider"] == "unsloth" or url.startswith("https://huggingface.co/"):
        job["hf_token"] = credentials.get_token(db, "huggingface") or os.environ.get("MODELHARBOR_HF_TOKEN", "").strip() or None
    return job

@app.get("/api/downloads/next")
def next_download(agent: str, x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        with db:
            job = downloads.claim(db, agent)
            return {"job": job and _job_tokens(db, job)}

@app.post("/api/downloads/{job_id}/progress")
def download_progress(job_id: str, payload: DownloadProgress, x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        with db:
            return downloads.progress(db, job_id, payload.agent, payload.bytes_done, payload.runtime_job_id)

@app.post("/api/downloads/{job_id}/result")
def download_result(job_id: str, payload: DownloadResult, x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        with db:
            return downloads.finish(db, job_id, payload.agent, payload.sha256, payload.error, payload.result_path)

class CivitaiLink(BaseModel):
    device: str = Field(min_length=1, max_length=100)
    path: str = Field(min_length=1, max_length=4096)
    model_id: int | None = Field(default=None, ge=1)
    version_id: int | None = Field(default=None, ge=1)
    file_id: int | None = Field(default=None, ge=1)

def _local_hashes(db, device, path):
    """(sha256, weights_sha256, size_bytes) of an inventory file."""
    row = db.execute("SELECT sha256,weights_sha256,size_bytes FROM models WHERE device=? AND path=?", (device, path)).fetchone()
    if not row:
        raise HTTPException(404, "Model not found in inventory")
    if not row[0]:
        raise HTTPException(409, "This file has not been hashed yet; wait for the agent's next sync")
    return row

def _local_sha(db, device, path):
    return _local_hashes(db, device, path)[0]

@app.get("/api/civitai/check")
def civitai_check_file(device: str, path: str, q: str, host: str = "",
                       x_modelharbor_token: str | None = Header(default=None)):
    """Search Civitai and say for every result whether it contains this exact file."""
    authorize(x_modelharbor_token)
    q = q.strip()
    if not 3 <= len(q) <= 120:
        raise HTTPException(422, "Search must contain 3–120 characters")
    if host and host not in CIVITAI_HOSTS:
        raise HTTPException(422, "Unsupported Civitai host")
    with closing(connect()) as db:
        sha, weights, size = _local_hashes(db, device, path)
    try:
        return civitai_check(q, sha, weights, size, name=path.replace("\\", "/").rsplit("/", 1)[-1], host=host or None)
    except (OSError, ValueError) as exc:
        raise HTTPException(502, "Civitai is unavailable right now") from exc

@app.get("/api/civitai/models/{model_id}")
def civitai_model_versions(model_id: int, device: str, path: str, host: str | None = None,
                           x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        sha, weights, _ = _local_hashes(db, device, path)
    try:
        result = civitai_versions(model_id, sha, weights=weights, host=host)
    except (OSError, ValueError) as exc:
        raise HTTPException(502, "Civitai is unavailable right now") from exc
    if not result:
        raise HTTPException(404, "Civitai model not found")
    return result

@app.post("/api/civitai/link")
def link_civitai(payload: CivitaiLink, x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    if not (payload.model_id and payload.version_id and payload.file_id):
        raise HTTPException(422, "Choose a model, version and file")
    with closing(connect()) as db:
        with db:
            sha, weights, _ = _local_hashes(db, payload.device, payload.path)
            try:
                result = civitai_link(db, sha, payload.model_id, payload.version_id, payload.file_id, weights=weights)
            except (OSError, ValueError) as exc:
                raise HTTPException(502, "Civitai is unavailable right now") from exc
            if result:  # a linked file is no longer local only
                db.execute("DELETE FROM match_ignored WHERE sha256=?", (sha,))
    if not result:
        raise HTTPException(404, "That file is not part of the chosen Civitai version")
    return result

@app.post("/api/civitai/unlink")
def unlink_civitai(payload: CivitaiLink, x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        with db:
            civitai_unlink(db, _local_sha(db, payload.device, payload.path))
    return {"ok": True}

class HuggingFaceLink(BaseModel):
    device: str = Field(min_length=1, max_length=100)
    path: str = Field(min_length=1, max_length=4096)
    repository: str = Field(min_length=3, max_length=193)
    remote_path: str = Field(min_length=1, max_length=1024)

@app.post("/api/huggingface/link")
def link_hf_model(payload: HuggingFaceLink, x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        with db:
            result = link_huggingface(db, payload.device, payload.path, payload.repository, payload.remote_path)
            db.execute("DELETE FROM match_ignored WHERE sha256 IN (?, (SELECT sha256 FROM models WHERE device=? AND path=?))",
                       (ignore_key(payload.device, payload.path, None), payload.device, payload.path))
            return result

class ModelRef(BaseModel):
    device: str = Field(min_length=1, max_length=100)
    path: str = Field(min_length=1, max_length=4096)

@app.post("/api/huggingface/unlink")
def unlink_hf_model(payload: ModelRef, x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        with db:
            db.execute("DELETE FROM selected_matches WHERE device=? AND path=?", (payload.device, payload.path))
    return {"ok": True}

@app.get("/api/models/suggest-match")
def suggest_model_match(device: str, path: str, x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        return suggest_matches(db, device, path)

class CleanupResult(BaseModel):
    agent: str = Field(min_length=1, max_length=100)
    error: str | None = Field(default=None, max_length=300)

@app.post("/api/downloads/{job_id}/delete-old", status_code=202)
def delete_old_version(job_id: str, x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        with db:
            return downloads.request_cleanup(db, job_id)

@app.get("/api/downloads/cleanup-next")
def next_cleanup(agent: str, x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        with db:
            return {"job": downloads.claim_cleanup(db, agent)}

@app.post("/api/downloads/{job_id}/cleanup-result")
def cleanup_result(job_id: str, payload: CleanupResult, x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        with db:
            return downloads.finish_cleanup(db, job_id, payload.agent, payload.error)

@app.get("/api/browse/huggingface")
def browse_huggingface(q: str = "", type: str = "", sort: str = "Trending", base: str = "",
                       x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    try:
        return browse.search_huggingface(q, type, sort, base=base)
    except (OSError, ValueError) as exc:
        raise HTTPException(502, "Hugging Face is unavailable right now") from exc

@app.get("/api/browse/llamacpp")
def browse_llamacpp(agent: str = "", kind: str = "chat", runtime: str = "llamaserver",
                    context: int = Query(default=fit.DEFAULT_CONTEXT, ge=512, le=1_048_576),
                    x_modelharbor_token: str | None = Header(default=None)):
    """Popular GGUF models with the file of each that suits the llama.cpp PC best."""
    authorize(x_modelharbor_token)
    if runtime not in ("llamaserver", "llamacpp"):
        raise HTTPException(422, "Unsupported runtime")
    with closing(connect()) as db:
        hw, shas = _runtime_hardware(db, agent)[runtime], browse.local_shas(db)
    try:
        return llamaserver.picks(kind, runtime, hw, context, list_model_files, shas=shas, read_header=_gguf_shape)
    except (OSError, ValueError) as exc:
        raise HTTPException(502, "Hugging Face is unavailable right now") from exc

@app.get("/api/browse/modelscope")
def browse_modelscope(q: str = "", type: str = "", sort: str = "Most Downloaded", cursor: str = "1",
                      x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    if not cursor.isdigit():
        raise HTTPException(422, "Invalid page cursor")
    try:
        return browse.search_modelscope(q, type, sort, int(cursor))
    except (OSError, ValueError) as exc:
        raise HTTPException(502, "ModelScope is unavailable right now") from exc

@app.get("/api/modelscope/repository")
def modelscope_repository(repo: str, agent: str = "", x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        shas, hw = browse.local_shas(db), _hardware(db, agent)
    try:
        return fit.annotate_listing(browse.mark_huggingface(browse.list_modelscope_files(repo), shas), hw)
    except (OSError, ValueError) as exc:
        raise HTTPException(502, "ModelScope is unavailable right now") from exc

@app.get("/api/browse/civitai")
def browse_civitai(q: str = "", type: str = "", base: str = "", sort: str = "Most Downloaded", cursor: str = "",
                   agent: str = "", host: str = "",
                   vram_gb: float | None = Query(default=None, ge=0, le=1024),
                   ram_gb: float | None = Query(default=None, ge=0, le=4096),
                   vendor: str | None = Query(default=None),
                   x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    custom = _custom_hardware(vram_gb, ram_gb, vendor)
    with closing(connect()) as db:
        shas, hw = browse.local_shas(db), custom or _hardware(db, agent)
    try:
        return browse.search_civitai(q, type, base, sort, cursor, shas, hw=hw, host=host or None)
    except (OSError, ValueError) as exc:
        raise HTTPException(502, "Civitai is unavailable right now") from exc

@app.get("/api/ollama/inspect")
def inspect_ollama(model: str, x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    name = downloads.parse_ollama_model(model)
    page = name if "/" in name else "library/" + name
    return {"name": name, "url": "https://ollama.com/" + quote(page, safe="/:")}

class NewDownload(BaseModel):
    ollama_model: str | None = Field(default=None, max_length=512)
    agent: str = Field(min_length=1, max_length=100)
    provider: str = Field(pattern=r"^(civitai|huggingface|modelscope|ollama|lemonade|lmstudio|llamacpp|unsloth|llamaserver)$")
    model_id: int | None = Field(default=None, ge=1)
    version_id: int | None = Field(default=None, ge=1)
    file_id: int | None = Field(default=None, ge=1)
    repository: str | None = Field(default=None, max_length=193)
    remote_path: str | None = Field(default=None, max_length=1024)
    folder: str | None = Field(default=None, max_length=40)
    base_model: str | None = Field(default=None, max_length=100)
    trigger_words: list[str] | str | None = None

@app.post("/api/downloads/new", status_code=202)
def new_download(payload: NewDownload, x_modelharbor_token: str | None = Header(default=None)):
    """Download a model that is not on the PC. URL, file name and hash come from the provider, not the client."""
    authorize(x_modelharbor_token)
    extra = {}
    if payload.provider == "ollama" and payload.ollama_model is not None:
        name = downloads.parse_ollama_model(payload.ollama_model)
        with closing(connect()) as db:
            with db:
                return downloads.create_ollama_pull(db, payload.agent, name)
    if payload.provider in ("ollama", "lemonade", "lmstudio", "llamacpp", "unsloth", "llamaserver"):  # a Hugging Face GGUF for the PC's LLM server
        repo = validate_repo(payload.repository or "")
        files = list_model_files(repo)["files"]
        if not any(f["path"] == payload.remote_path for f in files):
            raise HTTPException(404, "File not found in that repository")
        selected_name = PurePosixPath(payload.remote_path or "").name.casefold()
        same_name = [f for f in files if PurePosixPath(f["path"]).name.casefold() == selected_name]
        if len(same_name) > 1:
            if payload.provider in ("ollama", "lemonade", "llamacpp"):
                runtime = {"ollama": "Ollama", "lemonade": "Lemonade", "llamacpp": "llama.cpp"}[payload.provider]
                raise HTTPException(422, f"{runtime}'s Hugging Face import identifies files by filename; this repository has duplicate filenames")
        with closing(connect()) as db:
            with db:
                if payload.provider == "llamacpp":
                    item = next(f for f in files if f["path"] == payload.remote_path)
                    return downloads.create_llamacpp(db, payload.agent, repo, item, files)
                if payload.provider == "llamaserver":
                    return llamaserver.create_download(db, payload.agent, repo, payload.remote_path, files)
                if payload.provider == "lemonade":
                    size = next(f.get("size_bytes") for f in files if f["path"] == payload.remote_path)
                    return downloads.create_lemonade(db, payload.agent, repo, payload.remote_path, size, files)
                if payload.provider == "lmstudio":
                    return downloads.create_lmstudio(db, payload.agent, repo, payload.remote_path, files)
                if payload.provider == "unsloth":
                    return downloads.create_unsloth(db, payload.agent, repo, payload.remote_path, files)
                return downloads.create_ollama(db, payload.agent, repo, payload.remote_path)
    if payload.provider == "civitai":
        try:
            model = _civitai_model(payload.model_id or 0, fetch)
        except (OSError, ValueError) as exc:
            raise HTTPException(502, "Civitai is unavailable right now") from exc
        version = next((v for v in model.get("modelVersions") or [] if v.get("id") == payload.version_id), None)
        file = version and next((f for f in version.get("files") or [] if f.get("id") == payload.file_id), None)
        if not file:
            raise HTTPException(404, "That file is not part of the chosen Civitai version")
        args = (f"https://civitai.com/api/download/models/{payload.version_id}?fileId={payload.file_id}",
                str(file.get("name") or ""), _file_sha(file), int(float(file.get("sizeKB") or 0) * 1024),
                browse.folder_for(model.get("type"), file.get("type"), version.get("baseModel")), f"civitai:{payload.file_id}")
    elif payload.provider == "modelscope":
        repo = validate_repo(payload.repository or "")
        try:
            listing = browse.list_modelscope_files(repo)
        except (OSError, ValueError) as exc:
            raise HTTPException(502, "ModelScope is unavailable right now") from exc
        item = next((f for f in listing["files"] if f["path"] == payload.remote_path), None)
        if not item:
            raise HTTPException(404, "File not found in that repository")
        args = (browse.modelscope_url(repo, item["path"]), item["name"], item["sha256"], item["size_bytes"],
                payload.folder or "loras", f"modelscope:{repo}/{item['path']}")
    else:
        repo = validate_repo(payload.repository or "")
        item = next((f for f in list_model_files(repo)["files"] if f["path"] == payload.remote_path), None)
        if not item:
            raise HTTPException(404, "File not found in that repository")
        if not item.get("sha256") and item.get("sha256_hidden"):
            raise HTTPException(422, "This is a gated repository: Hugging Face hides its files' SHA-256 unless asked with "
                                     "a token whose account accepted the licence. Add your Hugging Face token in the dashboard's "
                                     "Tokens (top right), and accept the licence on huggingface.co.")
        args = ("https://huggingface.co/" + quote(repo, safe="/") + "/resolve/main/" + quote(item["path"], safe="/"),
                item["name"], item["sha256"], item["size_bytes"], payload.folder or "loras", f"huggingface:{repo}/{item['path']}")
        bm = payload.base_model or (payload.folder.partition("/")[2] if payload.folder and "/" in payload.folder else None)
        extra = {"base_model": bm, "trigger_words": payload.trigger_words}
    # ComfyUI's checkpoint loader can't read GGUF: a GGUF there is almost always an LLM saved by mistake.
    if payload.provider != "civitai" and args[1].lower().endswith(".gguf") and args[4].partition("/")[0] == "checkpoints":
        raise HTTPException(422, "GGUF files don't go in checkpoints. Save an LLM into llama.cpp, Ollama, Lemonade or "
                                 "LM Studio, or a ComfyUI-GGUF diffusion model into diffusion_models")
    with closing(connect()) as db:
        with db:
            return downloads.create_new(db, payload.agent, *args, payload.provider, **extra)

class LMStudioActionRequest(BaseModel):
    device: str = Field(min_length=1, max_length=100)
    path: str = Field(min_length=1, max_length=4096)
    action: str = Field(pattern=r"^(load|unload)$")
    instance_id: str | None = Field(default=None, max_length=512)
    context_length: int | None = Field(default=None, ge=1, le=1_000_000)

@app.post("/api/lmstudio/actions", status_code=202)
def lmstudio_action(payload: LMStudioActionRequest, x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    if not payload.device.endswith(":lmstudio"):
        raise HTTPException(422, "Choose an LM Studio model")
    with closing(connect()) as db:
        with db:
            row = db.execute("SELECT kind,runtime_meta FROM models WHERE device=? AND path=?",
                             (payload.device, payload.path)).fetchone()
            if not row or not row[0].startswith("lmstudio/"):
                raise HTTPException(404, "LM Studio model not found in inventory")
            try:
                meta = json.loads(row[1]) if row[1] else {}
            except (TypeError, ValueError):
                meta = {}
            heartbeat = db.execute("SELECT last_seen,lmstudio FROM agent_heartbeats WHERE device=?", (payload.device.rsplit(":", 1)[0],)).fetchone()
            try:
                runtime_status = json.loads(heartbeat[1]).get("status") if heartbeat and heartbeat[1] else None
            except (TypeError, ValueError, AttributeError):
                runtime_status = None
            if runtime_status != "connected" or not heartbeat or int(time.time()) - heartbeat[0] > 3900:
                raise HTTPException(409, "LM Studio is not currently reachable from the PC's agent")
            model_key = meta.get("model_key")
            if not isinstance(model_key, str) or not model_key:
                raise HTTPException(409, "LM Studio model key is missing; refresh its inventory")
            instances = meta.get("loaded_instances") if isinstance(meta.get("loaded_instances"), list) else []
            if payload.action == "load":
                maximum = meta.get("max_context_length")
                if instances:
                    raise HTTPException(409, "This model is already loaded in LM Studio")
                if not payload.context_length or not isinstance(maximum, int) or payload.context_length > maximum:
                    raise HTTPException(422, "Choose a context length at or below LM Studio's reported model limit")
                instance_id = None
            else:
                if not payload.instance_id or not any(isinstance(x, dict) and x.get("id") == payload.instance_id for x in instances):
                    raise HTTPException(409, "That loaded model instance is no longer in the inventory; refresh first")
                instance_id = payload.instance_id
                payload.context_length = None
            return downloads.create_lmstudio_action(db, downloads.physical_device(payload.device), payload.device,
                payload.path, payload.action, model_key, instance_id, payload.context_length)

class LlamaCppActionRequest(BaseModel):
    device: str = Field(min_length=1, max_length=100)
    path: str = Field(min_length=1, max_length=4096)
    action: str = Field(pattern=r"^(load|unload)$")

@app.post("/api/llamacpp/actions", status_code=202)
def llamacpp_action(payload: LlamaCppActionRequest, x_modelharbor_token: str | None = Header(default=None)):
    """Load or unload a model in llama-server's router mode, through the PC's agent."""
    authorize(x_modelharbor_token)
    if not payload.device.endswith(":llamacpp"):
        raise HTTPException(422, "Choose a llama.cpp model")
    agent = downloads.physical_device(payload.device)
    with closing(connect()) as db:
        with db:
            row = db.execute("SELECT kind,runtime_meta,name FROM models WHERE device=? AND path=?",
                             (payload.device, payload.path)).fetchone()
            if not row or not row[0].startswith("llamacpp/"):
                raise HTTPException(404, "llama.cpp model not found in inventory")
            try:
                meta = json.loads(row[1]) if row[1] else {}
            except (TypeError, ValueError):
                meta = {}
            status = meta.get("status")
            if status in (None, "unknown"):
                raise HTTPException(409, "The PC's agent can't reach llama-server; check llamacpp_url in its config")
            if payload.action == "load" and status in ("loaded", "loading"):
                raise HTTPException(409, "This model is already " + status + " in llama.cpp")
            if payload.action == "unload" and status not in ("loaded", "loading", "sleeping"):
                raise HTTPException(409, "This model isn't loaded in llama.cpp")
            heartbeat = db.execute("SELECT last_seen FROM agent_heartbeats WHERE device=?", (agent,)).fetchone()
            if not heartbeat or int(time.time()) - heartbeat[0] > 3900:
                raise HTTPException(409, "The PC's agent hasn't synced recently")
            model_id = meta.get("model_id") or (row[2][:-5] if row[2].lower().endswith(".gguf") else row[2])
            return downloads.create_llamacpp_action(db, agent, payload.device, payload.path, payload.action, model_id)

@app.post("/api/llamaserver/actions", status_code=202)
def llamaserver_action(payload: LlamaCppActionRequest, x_modelharbor_token: str | None = Header(default=None)):
    """Load or unload a model on a llama-server in router mode, through the PC's agent."""
    authorize(x_modelharbor_token)
    if not payload.device.endswith(":llamaserver"):
        raise HTTPException(422, "Choose a llama-server model")
    agent = downloads.physical_device(payload.device)
    with closing(connect()) as db:
        with db:
            row = db.execute("SELECT runtime_meta FROM models WHERE device=? AND path=? AND kind LIKE 'llamaserver/%'",
                             (payload.device, payload.path)).fetchone()
            if not row:
                raise HTTPException(404, "llama-server model not found in inventory")
            heartbeat = db.execute("SELECT last_seen,llamaserver FROM agent_heartbeats WHERE device=?", (agent,)).fetchone()
            if (not heartbeat or llamaserver.json_object(heartbeat[1]).get("status") != "connected"
                    or int(time.time()) - heartbeat[0] > 3900):
                raise HTTPException(409, "llama-server is not currently reachable from the PC's agent")
            meta = llamaserver.json_object(row[0])
            status, model_id = meta.get("status"), meta.get("model_id")
            if not isinstance(model_id, str) or not model_id:
                raise HTTPException(409, "The llama-server model is not identified; rescan first")
            if payload.action == "load" and status not in ("unloaded", "failed", "downloaded"):
                raise HTTPException(409, f"This model can't be loaded now ({status})")
            if payload.action == "unload" and status not in ("loaded", "loading", "sleeping"):
                raise HTTPException(409, "This model isn't loaded")
            return llamaserver.create_action(db, payload.device, payload.path, payload.action, model_id)

class ConvertRequest(BaseModel):
    device: str = Field(min_length=1, max_length=100)
    path: str = Field(min_length=1, max_length=4096)
    delete_source: bool = False

class ConvertResult(BaseModel):
    agent: str = Field(min_length=1, max_length=100)
    error: str | None = Field(default=None, max_length=300)
    path: str | None = Field(default=None, min_length=1, max_length=4096)
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    size_bytes: int | None = Field(default=None, ge=0)
    modified_ns: int | None = Field(default=None, ge=0)
    source_deleted: bool = False
    source_error: str | None = Field(default=None, max_length=300)

@app.post("/api/converts", status_code=202)
def convert_model(payload: ConvertRequest, x_modelharbor_token: str | None = Header(default=None)):
    """Queue an int8_convrot conversion of a ComfyUI file on its PC. The original is kept unless delete_source is set,
    and even then the agent deletes it only after the converted copy is verified."""
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        with db:
            return converts.request(db, payload.device, payload.path, payload.delete_source)

@app.get("/api/converts")
def list_converts(x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        return converts.recent(db)

@app.get("/api/converts/next")
def next_convert(agent: str, x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        with db:
            return {"job": converts.claim(db, agent)}

@app.post("/api/converts/{job_id}/result")
def convert_result(job_id: str, payload: ConvertResult, x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    result = payload.model_dump(include={"path", "sha256", "size_bytes", "modified_ns"})
    complete = all(v is not None for v in result.values())
    with closing(connect()) as db:
        with db:
            return converts.finish(db, job_id, payload.agent, payload.error, result if complete else None,
                                   payload.source_deleted, payload.source_error)

class DeleteRequest(BaseModel):
    device: str = Field(min_length=1, max_length=100)
    path: str = Field(min_length=1, max_length=4096)

class DeleteResult(BaseModel):
    agent: str = Field(min_length=1, max_length=100)
    error: str | None = Field(default=None, max_length=300)

@app.post("/api/models/delete", status_code=202)
def delete_model(payload: DeleteRequest, x_modelharbor_token: str | None = Header(default=None)):
    """Queue permanent deletion of a ComfyUI file (and its hard links) on its PC."""
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        with db:
            return deletes.request(db, payload.device, payload.path)

@app.get("/api/deletes/next")
def next_delete(agent: str, x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        with db:
            return {"job": deletes.claim(db, agent)}

@app.get("/api/deletes/{job_id}")
def delete_status(job_id: str, x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        return deletes.get(db, job_id)

@app.post("/api/deletes/{job_id}/result")
def delete_result(job_id: str, payload: DeleteResult, x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        with db:
            return deletes.finish(db, job_id, payload.agent, payload.error)

class MatchIgnore(BaseModel):
    device: str = Field(min_length=1, max_length=100)
    path: str = Field(min_length=1, max_length=4096)
    ignored: bool


class BenchmarkRequest(BaseModel):
    device: str = Field(min_length=1, max_length=100)
    path: str = Field(min_length=1, max_length=4096)
    prompt: str | None = Field(default=None, max_length=1000)


class BenchmarkResult(BaseModel):
    agent: str = Field(min_length=1, max_length=100)
    tokens_per_sec: float | None = Field(default=None, ge=0)
    ttft_ms: float | None = Field(default=None, ge=0)
    prompt_tokens_per_sec: float | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    duration_ms: int | None = Field(default=None, ge=0)
    error: str | None = Field(default=None, max_length=300)


@app.get("/api/benchmarks")
def list_benchmarks_endpoint(device: str = "", path: str = "", x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        return {"benchmarks": benchmarks.list_benchmarks(db, device or None, path or None)}


@app.post("/api/benchmarks", status_code=202)
def create_benchmark_endpoint(payload: BenchmarkRequest, x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        with db:
            return benchmarks.create(db, payload.device, payload.path, payload.prompt)


@app.get("/api/benchmarks/next")
def next_benchmark_endpoint(agent: str, x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        with db:
            return {"job": benchmarks.claim(db, agent)}


@app.post("/api/benchmarks/{job_id}/result")
def finish_benchmark_endpoint(job_id: str, payload: BenchmarkResult, x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        with db:
            return benchmarks.finish(
                db, job_id, payload.agent, payload.tokens_per_sec, payload.ttft_ms,
                payload.prompt_tokens_per_sec, payload.output_tokens, payload.duration_ms, payload.error,
            )


class ModelConfigRequest(BaseModel):
    device: str = Field(min_length=1, max_length=100)
    path: str = Field(min_length=1, max_length=4096)
    context_length: int | None = Field(default=None, ge=llm_config.MIN_CONTEXT, le=llm_config.MAX_CONTEXT)
    thinking: str | None = Field(default=None, pattern=r"^(on|off|auto)$")


class ModelConfigResult(BaseModel):
    agent: str = Field(min_length=1, max_length=100)
    error: str | None = Field(default=None, max_length=300)
    applied_context_length: int | None = Field(default=None, ge=1, le=llm_config.MAX_CONTEXT)
    applied_thinking: str | None = Field(default=None, pattern=r"^(on|off|auto)$")


@app.post("/api/model-config", status_code=202)
def create_model_config(payload: ModelConfigRequest, x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        with db:
            return llm_config.create(db, payload.device, payload.path, payload.context_length, payload.thinking)


@app.get("/api/model-config")
def list_model_configs(device: str = "", path: str = "", x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        return {"jobs": llm_config.recent(db, device or None, path or None)}


@app.get("/api/model-config/next")
def next_model_config(agent: str, x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        with db:
            return {"job": llm_config.claim(db, agent)}


@app.get("/api/model-config/{job_id}")
def get_model_config(job_id: str, x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        return llm_config.get(db, job_id)


@app.post("/api/model-config/{job_id}/result")
def finish_model_config(job_id: str, payload: ModelConfigResult, x_modelharbor_token: str | None = Header(default=None)):
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        with db:
            return llm_config.finish(
                db, job_id, payload.agent, payload.error,
                payload.applied_context_length, payload.applied_thinking,
            )

@app.post("/api/match-ignore")
def match_ignore(payload: MatchIgnore, x_modelharbor_token: str | None = Header(default=None)):
    """Mark a file as local only (not on any site) or put it back on the Unmatched list. Keyed by hash,
    or by device and path for LLM server models, which have none."""
    authorize(x_modelharbor_token)
    with closing(connect()) as db:
        with db:
            if payload.device.endswith((":lemonade", ":lmstudio", ":unsloth", ":llamaserver")):
                row = db.execute("SELECT sha256 FROM models WHERE device=? AND path=?", (payload.device, payload.path)).fetchone()
                if not row:
                    raise HTTPException(404, "Model not found in inventory")
                sha = ignore_key(payload.device, payload.path, row[0])
            else:
                sha = _local_sha(db, payload.device, payload.path)
            if payload.ignored:
                db.execute("INSERT OR IGNORE INTO match_ignored VALUES (?,?)", (sha, int(time.time())))
            else:
                db.execute("DELETE FROM match_ignored WHERE sha256=?", (sha,))
    return {"ignored": payload.ignored}
