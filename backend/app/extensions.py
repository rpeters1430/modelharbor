"""ComfyUI custom node / extension inventory, missing-node lookup, and install job queue."""
import json
import re
import time
from fastapi import HTTPException
from .sources import fetch

GITHUB_REPO = re.compile(r"^https://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?/?$")
SAFE_PACK = re.compile(r"^[A-Za-z0-9._-]{1,120}$")
MANAGER_NODE_MAP_URL = "https://raw.githubusercontent.com/ltdrdata/ComfyUI-Manager/main/extension-node-map.json"
CACHE_TTL = 6 * 3600
_NODE_MAP_CACHE = {"ts": 0.0, "map": {}}
STALE_SECONDS = 3600
# Built into ComfyUI's interface: never in /object_info, and no extension is needed for them.
FRONTEND_NODES = {"Note", "MarkdownNote", "Reroute", "PrimitiveNode"}


def ensure_tables(db):
    db.execute("""CREATE TABLE IF NOT EXISTS comfyui_extensions (
        device TEXT NOT NULL,
        name TEXT NOT NULL,
        path TEXT NOT NULL,
        repo_url TEXT,
        PRIMARY KEY (device, name)
    )""")
    db.execute("""CREATE TABLE IF NOT EXISTS comfyui_node_types (
        device TEXT NOT NULL,
        node_type TEXT NOT NULL,
        PRIMARY KEY (device, node_type)
    )""")
    db.execute("""CREATE TABLE IF NOT EXISTS extension_jobs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        agent TEXT NOT NULL,
        pack_name TEXT NOT NULL,
        repo_url TEXT NOT NULL,
        state TEXT NOT NULL,
        error TEXT,
        installed_path TEXT,
        note TEXT,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL
    )""")


def normalize_github_url(url):
    match = GITHUB_REPO.fullmatch((url or "").strip())
    return "https://github.com/" + match.group(1) if match else None


def save_inventory(db, device, packs, node_types=None):
    db.execute("DELETE FROM comfyui_extensions WHERE device=?", (device,))
    db.executemany(
        "INSERT INTO comfyui_extensions (device,name,path,repo_url) VALUES (?,?,?,?)",
        [(device, p["name"], p["path"], normalize_github_url(p.get("repo_url"))) for p in packs],
    )
    if node_types is not None:
        db.execute("DELETE FROM comfyui_node_types WHERE device=?", (device,))
        db.executemany(
            "INSERT OR IGNORE INTO comfyui_node_types (device,node_type) VALUES (?,?)",
            [(device, n) for n in node_types if n],
        )


def load_node_map(get=fetch):
    """Fetch and cache ComfyUI-Manager's node_type -> extension packs map."""
    now = time.monotonic()
    if _NODE_MAP_CACHE["map"] and now - _NODE_MAP_CACHE["ts"] < CACHE_TTL:
        return _NODE_MAP_CACHE["map"]
    try:
        body = get(MANAGER_NODE_MAP_URL)
        raw = json.loads(body) if body else {}
    except (OSError, ValueError, HTTPException):
        return _NODE_MAP_CACHE["map"]
    if not isinstance(raw, dict):
        return _NODE_MAP_CACHE["map"]
    node_map = {}
    for repo_url, entry in raw.items():
        norm = normalize_github_url(repo_url)
        if not norm or norm.casefold() == "https://github.com/comfyanonymous/comfyui":
            continue
        if not isinstance(entry, list) or not entry or not isinstance(entry[0], list):
            continue
        meta = entry[1] if len(entry) > 1 and isinstance(entry[1], dict) else {}
        pack_name = norm.rsplit("/", 1)[-1]
        title = str(meta.get("title_aux") or pack_name)[:120]
        pack_info = {"repo_url": norm, "pack_name": pack_name, "title": title}
        for node_type in entry[0]:
            if isinstance(node_type, str) and node_type:
                node_map.setdefault(node_type, []).append(pack_info)
    _NODE_MAP_CACHE["ts"] = now
    _NODE_MAP_CACHE["map"] = node_map
    return node_map


def audit_nodes(db, device, workflow_nodes, get=fetch):
    """Identify missing custom nodes and the GitHub extension packs that provide them."""
    if not workflow_nodes:
        return {"missing_extensions": [], "unrecognized_nodes": [], "total_nodes": 0, "missing_extension_count": 0}
    target_device = device if not device or device.endswith(":comfyui") else device + ":comfyui"
    if target_device:
        ext_rows = db.execute("SELECT name,repo_url FROM comfyui_extensions WHERE device=?", (target_device,)).fetchall()
        node_rows = db.execute("SELECT node_type FROM comfyui_node_types WHERE device=?", (target_device,)).fetchall()
    else:
        ext_rows = db.execute("SELECT name,repo_url FROM comfyui_extensions").fetchall()
        node_rows = db.execute("SELECT node_type FROM comfyui_node_types").fetchall()

    installed_names = {r[0].casefold() for r in ext_rows}
    installed_urls = {r[1].casefold() for r in ext_rows if r[1]}
    installed_nodes = {r[0] for r in node_rows}

    node_map = load_node_map(get=get)
    missing_by_repo = {}
    unrecognized = []

    for item in workflow_nodes:
        node_type = item.get("type") if isinstance(item, dict) else str(item)
        if not node_type or node_type in FRONTEND_NODES:
            continue
        cnr_id = item.get("cnr_id") if isinstance(item, dict) else None
        aux_id = item.get("aux_id") if isinstance(item, dict) else None
        if installed_nodes and node_type in installed_nodes:
            continue
        if cnr_id == "comfy-core":
            continue

        candidates = []
        if aux_id:
            aux_url = normalize_github_url(f"https://github.com/{aux_id}")
            if aux_url:
                candidates.append({"repo_url": aux_url, "pack_name": aux_url.rsplit("/", 1)[-1], "title": aux_url.rsplit("/", 1)[-1]})
        candidates.extend(node_map.get(node_type) or [])

        if candidates:
            if any(c["repo_url"].casefold() in installed_urls or c["pack_name"].casefold() in installed_names for c in candidates):
                continue
            chosen = candidates[0]
            key = chosen["repo_url"].casefold()
            if key not in missing_by_repo:
                missing_by_repo[key] = {**chosen, "nodes": [node_type]}
            elif node_type not in missing_by_repo[key]["nodes"]:
                missing_by_repo[key]["nodes"].append(node_type)
        elif installed_nodes:
            unrecognized.append(node_type)

    missing_extensions = sorted(missing_by_repo.values(), key=lambda x: x["title"].casefold())
    return {
        "missing_extensions": missing_extensions,
        "unrecognized_nodes": unrecognized,
        "total_nodes": len(workflow_nodes),
        "missing_extension_count": len(missing_extensions),
    }


def _row_to_job(row):
    keys = ("id", "agent", "pack_name", "repo_url", "state", "error", "installed_path", "note", "created_at", "updated_at")
    return dict(zip(keys, row))


def create_job(db, agent, repo_url, pack_name=None):
    norm = normalize_github_url(repo_url)
    if not norm:
        raise HTTPException(422, "Extension URL must be a valid https://github.com/<owner>/<repo> URL")
    folder = (pack_name or norm.rsplit("/", 1)[-1]).strip()
    if not SAFE_PACK.fullmatch(folder) or folder in (".", ".."):
        raise HTTPException(422, "Invalid extension folder name")
    now = int(time.time())
    existing = db.execute(
        "SELECT id,agent,pack_name,repo_url,state,error,installed_path,note,created_at,updated_at FROM extension_jobs WHERE agent=? AND repo_url=? AND state IN ('queued','running')",
        (agent, norm),
    ).fetchone()
    if existing:
        return _row_to_job(existing)
    cur = db.execute(
        """INSERT INTO extension_jobs (agent,pack_name,repo_url,state,created_at,updated_at)
           VALUES (?,?,?,'queued',?,?)""",
        (agent, folder, norm, now, now),
    )
    row = db.execute(
        "SELECT id,agent,pack_name,repo_url,state,error,installed_path,note,created_at,updated_at FROM extension_jobs WHERE id=?",
        (cur.lastrowid,),
    ).fetchone()
    return _row_to_job(row)


def list_jobs(db):
    rows = db.execute(
        "SELECT id,agent,pack_name,repo_url,state,error,installed_path,note,created_at,updated_at FROM extension_jobs ORDER BY id DESC LIMIT 50"
    ).fetchall()
    return [_row_to_job(r) for r in rows]


def claim_next(db, agent):
    now = int(time.time())
    db.execute("UPDATE extension_jobs SET state='failed', error='Timed out', updated_at=? WHERE state='running' AND updated_at<?",
               (now, now - STALE_SECONDS))
    row = db.execute(
        "SELECT id,agent,pack_name,repo_url,state,error,installed_path,note,created_at,updated_at FROM extension_jobs WHERE agent=? AND state='queued' ORDER BY id LIMIT 1",
        (agent,),
    ).fetchone()
    if not row:
        return None
    db.execute("UPDATE extension_jobs SET state='running', updated_at=? WHERE id=?", (now, row[0]))
    job = _row_to_job(row)
    job["state"] = "running"
    job["updated_at"] = now
    return job


def finish_job(db, job_id, agent, state, error=None, installed_path=None, note=None):
    if state not in ("done", "failed"):
        raise HTTPException(422, "Invalid job state")
    now = int(time.time())
    cur = db.execute(
        "UPDATE extension_jobs SET state=?, error=?, installed_path=?, note=?, updated_at=? WHERE id=? AND agent=?",
        (state, error, installed_path, note, now, job_id, agent),
    )
    if cur.rowcount == 0:
        raise HTTPException(404, "Unknown extension job")
    row = db.execute(
        "SELECT id,agent,pack_name,repo_url,state,error,installed_path,note,created_at,updated_at FROM extension_jobs WHERE id=?",
        (job_id,),
    ).fetchone()
    return _row_to_job(row)
