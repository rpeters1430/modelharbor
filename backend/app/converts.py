"""Shrink a model that does not fit the GPU to ComfyUI's int8_convrot format, on its PC, when the user asks.

The agent re-hashes the source, converts with ComfyUI's own Python and quantizer into a new file next to it, and
never changes the source while converting. The new file inherits the source's identity (Civitai or Hugging Face
link). If the user asked for it, the agent then deletes the source, but only after the converted copy read back
correctly and the source's SHA-256 still matches."""
import time
import uuid
from fastapi import HTTPException
from .downloads import _request_scan
from .fit import COMPACT

FIELDS = ("id", "agent", "device", "path", "sha256", "state", "error", "result_path", "result_sha",
          "result_size", "created_at", "updated_at", "delete_source", "source_deleted", "source_error")
# Diffusion models and text encoders only: their transformer blocks are what int8_convrot is made for.
KINDS = {"diffusion", "text_encoder"}



def ensure_tables(db):
    # state: queued -> running -> done | failed
    db.execute("""CREATE TABLE IF NOT EXISTS convert_jobs (
        id TEXT PRIMARY KEY, agent TEXT NOT NULL, device TEXT NOT NULL, path TEXT NOT NULL, sha256 TEXT NOT NULL,
        state TEXT NOT NULL, error TEXT, result_path TEXT, result_sha TEXT, result_size INTEGER,
        created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL)""")
    have = {r[1] for r in db.execute("PRAGMA table_info(convert_jobs)")}
    for column, kind in (("delete_source", "INTEGER NOT NULL DEFAULT 0"), ("source_deleted", "INTEGER NOT NULL DEFAULT 0"),
                         ("source_error", "TEXT")):
        if column not in have:
            db.execute(f"ALTER TABLE convert_jobs ADD COLUMN {column} {kind}")


def ineligible(name, kind):
    """Why this file cannot be converted, or None."""
    if kind not in KINDS:
        return "Only diffusion models and text encoders can be converted"
    if not name.lower().endswith(".safetensors"):
        return "Only .safetensors files can be converted"
    if COMPACT.search(name):
        return "This file is already 8-bit or smaller"
    return None


def get(db, job_id):
    row = db.execute(f"SELECT {','.join(FIELDS)} FROM convert_jobs WHERE id=?", (job_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Unknown conversion")
    return dict(zip(FIELDS, row))


def recent(db, limit=30):
    return [dict(zip(FIELDS, r)) for r in db.execute(
        f"SELECT {','.join(FIELDS)} FROM convert_jobs ORDER BY created_at DESC LIMIT ?", (limit,))]


def request(db, device, path, delete_source=False):
    if not device.endswith(":comfyui"):
        raise HTTPException(422, "Only ComfyUI model files can be converted")
    row = db.execute("SELECT name,kind,sha256,file_id FROM models WHERE device=? AND path=?", (device, path)).fetchone()
    if not row:
        raise HTTPException(404, "Model not found in inventory")
    name, kind, sha, file_id = row
    if reason := ineligible(name, kind):
        raise HTTPException(422, reason)
    if not sha:
        raise HTTPException(409, "This file has not been hashed yet; wait for the agent's next sync")
    # The same file: this path, or another name of it (a hard link). A separate copy with identical contents is
    # its own conversion, so the file the user picked is the one converted, next to itself.
    same_file = [path] + ([r[0] for r in db.execute("SELECT path FROM models WHERE device=? AND file_id=? AND path!=?",
                                                     (device, file_id, path))] if file_id else [])
    active = db.execute(f"""SELECT {','.join(FIELDS)} FROM convert_jobs WHERE device=? AND sha256=?
        AND path IN ({','.join('?' for _ in same_file)}) AND state IN ('queued','running')""",
                        (device, sha, *same_file)).fetchone()
    if active:
        job = dict(zip(FIELDS, active))
        if delete_source and not job["delete_source"]:
            # Found under another name of the file (a hard link): deleting that name would not free the space.
            if job["path"] != path:
                raise HTTPException(409, "This file is already being converted under another name; wait for it to finish")
            # Ticking "delete the original" on a job that has not started yet still counts.
            if job["state"] == "queued":
                db.execute("UPDATE convert_jobs SET delete_source=1 WHERE id=?", (job["id"],))
                return get(db, job["id"])
        return job
    now, job_id = int(time.time()), uuid.uuid4().hex
    db.execute("""INSERT INTO convert_jobs (id,agent,device,path,sha256,state,created_at,updated_at,delete_source)
        VALUES (?,?,?,?,?,'queued',?,?,?)""", (job_id, device.removesuffix(":comfyui"), device, path, sha, now, now,
                                             int(bool(delete_source))))
    return get(db, job_id)


# The agent stops a conversion after 3 hours, so one running much longer was cut off by a crash or restart.
STALE_SECONDS = 4 * 3600
INTERRUPTED = "Interrupted: the PC's background task stopped before it finished. Try again."


def claim(db, agent):
    now = int(time.time())
    db.execute("UPDATE convert_jobs SET state='failed',error=?,updated_at=? WHERE agent=? AND state='running' AND updated_at<?",
               (INTERRUPTED, now, agent, now - STALE_SECONDS))
    row = db.execute("""SELECT id,path,sha256,delete_source FROM convert_jobs WHERE agent=? AND state='queued'
        ORDER BY created_at LIMIT 1""", (agent,)).fetchone()
    if not row or db.execute("UPDATE convert_jobs SET state='running',updated_at=? WHERE id=? AND state='queued'",
                             (int(time.time()), row[0])).rowcount != 1:
        return None
    return {"id": row[0], "path": row[1], "sha256": row[2], "delete_source": bool(row[3])}


def inherit_source(db, source_sha, device, path, sha, size, modified_ns, source_path=None):
    """Give the converted file the source's Civitai or Hugging Face identity, marked as not the same file."""
    columns = [r[1] for r in db.execute("PRAGMA table_info(civitai_files)") if r[1] not in ("sha256", "verified")]
    db.execute(f"""INSERT OR REPLACE INTO civitai_files (sha256,verified,{','.join(columns)})
        SELECT ?,0,{','.join(columns)} FROM civitai_files WHERE sha256=? AND found=1""", (sha, source_sha))
    # Hugging Face links are per path, matched by size and time once the scan sees the new file. The source's own link
    # comes first: it outlives the source's inventory row, which a scan may already have dropped if the source was deleted.
    columns = [r[1] for r in db.execute("PRAGMA table_info(selected_matches)")
               if r[1] not in ("device", "path", "local_size", "local_modified_ns", "selected_at")]
    db.execute(f"""INSERT OR REPLACE INTO selected_matches (device,path,local_size,local_modified_ns,selected_at,{','.join(columns)})
        SELECT ?,?,?,?,?,{','.join(columns)} FROM selected_matches s
        WHERE s.rowid=COALESCE(
            (SELECT rowid FROM selected_matches WHERE device=? AND path=?),
            (SELECT s2.rowid FROM selected_matches s2 JOIN models m ON s2.device=m.device AND s2.path=m.path
             WHERE m.sha256=? LIMIT 1))""",
               (device, path, size, modified_ns, int(time.time()), device, source_path, source_sha))


def finish(db, job_id, agent, error, result=None, source_deleted=False, source_error=None):
    job = get(db, job_id)
    if job["agent"] != agent or job["state"] != "running":
        raise HTTPException(409, "This conversion is no longer running for this agent")
    if not error and not result:
        error = "The agent reported no converted file"
    now = int(time.time())
    if error:
        db.execute("UPDATE convert_jobs SET state='failed',error=?,updated_at=? WHERE id=?", (str(error)[:300], now, job_id))
        return get(db, job_id)
    deleted = bool(source_deleted and job["delete_source"])
    db.execute("""UPDATE convert_jobs SET state='done',error=NULL,result_path=?,result_sha=?,result_size=?,updated_at=?,
        source_deleted=?,source_error=? WHERE id=?""", (result["path"], result["sha256"], result["size_bytes"], now,
                                                      int(deleted), str(source_error)[:300] if source_error else None, job_id))
    inherit_source(db, job["sha256"], job["device"], result["path"], result["sha256"], result["size_bytes"],
                   result["modified_ns"], job["path"])
    if deleted:
        db.execute("DELETE FROM models WHERE device=? AND path=?", (job["device"], job["path"]))
    _request_scan(db, agent)
    return get(db, job_id)
