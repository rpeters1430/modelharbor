"""llama-server in router mode: its download and load jobs, and model picks for llama.cpp."""
import json
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest
from fastapi import HTTPException
from . import browse, downloads, fit, gguf_select

PICK_KINDS = {"chat": ("llm", ""), "code": ("llm", "coder"), "vision": ("llm-vision", "")}
PICK_REPOS = 12
# Trending alone is full of merges, LoRAs and toy models. These publish llama.cpp quants of current models:
# llama.cpp's own maintainers first, whose upload of a model is kept over another's of the same rank.
PICK_AUTHORS = ("ggml-org", "unsloth", "bartowski", "lmstudio-community")


def json_object(value):
    """A stored JSON object as a dict, {} when absent or unreadable."""
    try:
        data = json.loads(value) if value else {}
    except (TypeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def model_name(repo, files, remote_path):
    """("owner/repo:QUANT", total size) for a chosen file, or 422."""
    item = next((f for f in gguf_select.annotate([dict(f) for f in files]) if f["path"] == remote_path), None)
    if not item or not item.get("llamaserver"):
        raise HTTPException(422, "llama-server downloads by quant, and this file's quant does not name one model "
                                 "in the repository")
    return repo + ":" + item["llamaserver"]["tag"], item["llamaserver"]["size_bytes"]


def _insert(db, agent, device, path, provider, file_name, source_ref, size=None):
    columns = ",".join(downloads.FIELDS)
    existing = db.execute(f"SELECT {columns} FROM download_jobs WHERE source_ref=? AND agent=? AND state IN (?,?)",
                          (source_ref, agent, *downloads.ACTIVE)).fetchone()
    if existing:
        return dict(zip(downloads.FIELDS, existing))
    now, job_id = int(time.time()), uuid.uuid4().hex
    db.execute("""INSERT INTO download_jobs (id,agent,device,path,provider,file_name,size_bytes,state,created_at,
        updated_at,source_ref) VALUES (?,?,?,?,?,?,?,'queued',?,?,?)""",
        (job_id, agent, device, path, provider, file_name, size, now, now, source_ref))
    return dict(zip(downloads.FIELDS, db.execute(f"SELECT {columns} FROM download_jobs WHERE id=?", (job_id,)).fetchone()))


def create_download(db, agent, repo, remote_path, files):
    name, size = model_name(repo, files, remote_path)
    return _insert(db, agent, agent + ":llamaserver", "", "llamaserver", name, "llamaserver:" + name, size)


def create_action(db, device, path, action, model_id):
    return _insert(db, downloads.physical_device(device), device, path, "llamaserver-" + action, model_id,
                   f"llamaserver-{action}:{device}:{path}")


def known_sizes(db, device):
    """{path: exact size} last known for this server's models: it reports a size only while a model is loaded."""
    sizes = {"llamaserver://" + name: size for name, size in db.execute(
        """SELECT file_name,size_bytes FROM download_jobs WHERE device=? AND provider='llamaserver' AND state='done'
           AND size_bytes>0 ORDER BY updated_at""", (device,))}
    for path, size, meta in db.execute(
            "SELECT path,size_bytes,runtime_meta FROM models WHERE device=? AND size_bytes>0", (device,)):
        if not json_object(meta).get("size_estimated"):
            sizes[path] = size
    return {path.casefold(): size for path, size in sizes.items()}


def apply_estimate(model):
    """Give an inventory model without an exact size its measured one, marked so it never passes for exact."""
    if model.runtime_meta is None:
        return
    meta = {k: v for k, v in model.runtime_meta.items() if k != "size_estimated"}
    estimate = meta.get("estimated_size")
    if not model.size_bytes and type(estimate) is int and 0 < estimate < 2 ** 60:
        model.size_bytes, meta["size_estimated"] = estimate, True
    model.runtime_meta = meta


def _base_model(item):
    """What a GGUF repository was quantized from, so several uploads of one model count once."""
    tag = next((t for t in item["tags"] if t.startswith("base_model:quantized:")), None)
    return (tag.rsplit(":", 1)[1] if tag else re.sub(r"-gguf$", "", item["id"].split("/")[-1], flags=re.I)).casefold()


def picks(kind, runtime, hw, context, list_files, search=browse.search_huggingface, shas=(), read_header=None):
    """Trending models from known llama.cpp quantizers, each with the file that suits this PC best. What fits
    in VRAM comes first, then by trending rank. Estimates from size and quant, not benchmarks."""
    if kind not in PICK_KINDS:
        raise HTTPException(422, "Unsupported kind")
    hf_kind, query = PICK_KINDS[kind]
    with ThreadPoolExecutor(max_workers=len(PICK_AUTHORS)) as pool:
        lists = list(pool.map(lambda author: search(query, hf_kind, "Trending", author=author)["items"], PICK_AUTHORS))
    repos, seen = [], set()
    # Each publisher's top model, then each one's second, and so on.
    for item in (item for rank in zip_longest(*lists) for item in rank if item):
        base = _base_model(item)
        if item["gated"] or base in seen:
            continue
        seen.add(base)
        repos.append(item)
    repos = repos[:PICK_REPOS]

    def rate(item):
        try:
            files = [dict(f) for f in list_files(item["id"])["files"]]
            shape = read_header(item["id"], files) if read_header else None
        except (HTTPException, OSError, ValueError):
            return None  # one unreadable repository does not spoil the list
        fit.annotate_listing({"files": files}, None, runtime_hw={runtime: hw}, context=context,
                             kv_per_token=(shape or {}).get("kv_bytes_per_token"),
                             kv_fixed=(shape or {}).get("kv_fixed_bytes"),
                             moe=bool(shape.get("experts")) if shape else None)
        pick = fit.recommended_gguf(files, runtime)
        if not pick:
            return None
        return {**{k: item.get(k) for k in ("id", "url", "downloads", "likes", "pipeline_tag")},
                "file": browse.mark_huggingface({"files": [pick]}, shas)["files"][0], "gguf": shape}

    with ThreadPoolExecutor(max_workers=6) as pool:
        rated = [r for r in pool.map(rate, repos) if r]
    order = {"good": 0, "ok": 1, None: 2, "bad": 3}

    def level(result):
        runtimes = result["file"].get("runtimes") or {}
        return (runtimes.get(runtime, {}).get("fit") or {}).get("level")

    return {"items": sorted(rated, key=lambda r: order[level(r)]), "kind": kind, "runtime": runtime, "rated": bool(hw)}
