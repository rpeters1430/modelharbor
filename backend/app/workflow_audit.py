"""Read-only dependency audit and candidate lookup for ComfyUI workflows.

Supports UI workflow nodes and API prompt graphs. Never executes workflow data.
"""
import json
import re
from pathlib import PurePath
from fastapi import HTTPException
from . import browse, extensions
from .fit import rate
from .hf_repository import list_model_files, validate_repo
from .sources import fetch

MODEL_INPUTS = {
    "ckpt_name": "checkpoint", "unet_name": "diffusion", "lora_name": "lora",
    "vae_name": "vae", "clip_name": "text_encoder", "clip_name1": "text_encoder",
    "clip_name2": "text_encoder", "clip_name3": "text_encoder",
    "control_net_name": "controlnet", "upscale_model": "upscaler",
    "model_name": "model", "text_encoder_name": "text_encoder",
}
KIND_FOLDERS = {
    "checkpoint": "checkpoints", "checkpoints": "checkpoints",
    "diffusion": "diffusion_models", "diffusion_models": "diffusion_models", "unet": "diffusion_models",
    "lora": "loras", "loras": "loras",
    "vae": "vae",
    "text_encoder": "text_encoders", "text_encoders": "text_encoders", "clip": "text_encoders",
    "controlnet": "controlnet",
    "upscaler": "upscale_models", "upscale_models": "upscale_models",
    "embedding": "embeddings", "embeddings": "embeddings",
}
EXTENSIONS = (".safetensors", ".sft", ".ckpt", ".pt", ".pth", ".gguf", ".bin", ".onnx")
ALLOWED_URL_PREFIXES = ("https://huggingface.co/", "https://civitai.com/")
AUDIT_NOTE = "UI workflow exports may omit hidden or custom-node dependencies. A filename match is not proof of model compatibility."


def ensure_tables(db):
    db.execute("""CREATE TABLE IF NOT EXISTS comfyui_workflows (
        device TEXT NOT NULL,
        path TEXT NOT NULL,
        name TEXT NOT NULL,
        relative_path TEXT NOT NULL,
        size_bytes INTEGER NOT NULL,
        modified_ns INTEGER NOT NULL,
        dependencies TEXT NOT NULL,
        node_types TEXT NOT NULL DEFAULT '[]',
        PRIMARY KEY (device, path)
    )""")
    cols = {r[1] for r in db.execute("PRAGMA table_info(comfyui_workflows)")}
    if "node_types" not in cols:
        db.execute("ALTER TABLE comfyui_workflows ADD COLUMN node_types TEXT NOT NULL DEFAULT '[]'")


def _safe_name(value):
    if not isinstance(value, str) or len(value) > 512:
        return None
    value = value.strip().replace("\\", "/")
    if "\n" in value or "\r" in value:  # a note that ends with a file name
        return None
    if not value or value.startswith("/") or ".." in value.split("/"):
        return None
    if not value.lower().endswith(EXTENSIONS):
        return None
    return value


def _safe_url(value):
    if not isinstance(value, str) or len(value) > 512:
        return None
    value = value.strip()
    return value if value.startswith(ALLOWED_URL_PREFIXES) else None


def _iter_ui_nodes(nodes):
    if not isinstance(nodes, list):
        return
    for node in nodes:
        if not isinstance(node, dict):
            continue
        title = str(node.get("type") or "Node")[:100]
        props = node.get("properties")
        if isinstance(props, dict) and isinstance(props.get("models"), list):
            for entry in props["models"]:
                if not isinstance(entry, dict):
                    continue
                name = _safe_name(entry.get("name"))
                if name:
                    directory = str(entry.get("directory") or "").strip()[:60] or None
                    yield name, directory or "model", title, _safe_url(entry.get("url")), directory
        widgets = node.get("widgets_values")
        if isinstance(widgets, list):
            for value in widgets:
                name = _safe_name(value)
                if name:
                    yield name, "model", title, None, None
        elif isinstance(widgets, dict):
            for key, value in widgets.items():
                if key in MODEL_INPUTS:
                    name = _safe_name(value)
                    if name:
                        yield name, MODEL_INPUTS[key], title, None, None


def _dependencies(data):
    if not isinstance(data, dict):
        raise HTTPException(422, "Workflow must be a JSON object")
    yield from _iter_ui_nodes(data.get("nodes"))
    definitions = data.get("definitions")
    if isinstance(definitions, dict) and isinstance(definitions.get("subgraphs"), list):
        for subgraph in definitions["subgraphs"]:
            if isinstance(subgraph, dict):
                yield from _iter_ui_nodes(subgraph.get("nodes"))
    graph = data.get("prompt", data)
    if isinstance(graph, dict):
        for node in graph.values():
            if not isinstance(node, dict):
                continue
            title = str(node.get("class_type") or "Node")[:100]
            inputs = node.get("inputs") or {}
            if not isinstance(inputs, dict):
                continue
            for key, value in inputs.items():
                if key in MODEL_INPUTS:
                    name = _safe_name(value)
                    if name:
                        yield name, MODEL_INPUTS[key], title, None, None


def extract_dependencies(data):
    dependencies = {}
    for name, kind, node, url, directory in _dependencies(data):
        key = name.casefold()
        if key not in dependencies:
            entry = {"name": name, "kind": kind, "nodes": [node]}
            if url:
                entry["url"] = url
            if directory:
                entry["directory"] = directory
            dependencies[key] = entry
        else:
            if node not in dependencies[key]["nodes"]:
                dependencies[key]["nodes"].append(node)
            if url and not dependencies[key].get("url"):
                dependencies[key]["url"] = url
            if directory and not dependencies[key].get("directory"):
                dependencies[key]["directory"] = directory
    return list(dependencies.values())


def _iter_ui_node_types(nodes):
    if not isinstance(nodes, list):
        return
    for node in nodes:
        if not isinstance(node, dict):
            continue
        node_type = str(node.get("type") or "").strip()[:120]
        if not node_type:
            continue
        props = node.get("properties") if isinstance(node.get("properties"), dict) else {}
        cnr_id = str(props.get("cnr_id") or "").strip()[:120] or None
        aux_id = str(props.get("aux_id") or "").strip()[:120] or None
        yield node_type, cnr_id, aux_id


def extract_node_types(data):
    if not isinstance(data, dict):
        return []
    raw = []
    subgraph_ids = set()  # a subgraph is used as a node whose type is its id
    raw.extend(_iter_ui_node_types(data.get("nodes")))
    definitions = data.get("definitions")
    if isinstance(definitions, dict) and isinstance(definitions.get("subgraphs"), list):
        for subgraph in definitions["subgraphs"]:
            if isinstance(subgraph, dict):
                subgraph_ids.add(str(subgraph.get("id") or ""))
                raw.extend(_iter_ui_node_types(subgraph.get("nodes")))
    graph = data.get("prompt", data)
    if isinstance(graph, dict):
        for node in graph.values():
            if not isinstance(node, dict):
                continue
            node_type = str(node.get("class_type") or "").strip()[:120]
            if node_type:
                raw.append((node_type, None, None))
    nodes = {}
    for node_type, cnr_id, aux_id in raw:
        if node_type in subgraph_ids:
            continue
        if node_type not in nodes:
            entry = {"type": node_type}
            if cnr_id:
                entry["cnr_id"] = cnr_id
            if aux_id:
                entry["aux_id"] = aux_id
            nodes[node_type] = entry
        else:
            if cnr_id and not nodes[node_type].get("cnr_id"):
                nodes[node_type]["cnr_id"] = cnr_id
            if aux_id and not nodes[node_type].get("aux_id"):
                nodes[node_type]["aux_id"] = aux_id
    return list(nodes.values())


def audit_dependencies(deps, inventory, device=""):
    results = []
    for dep in deps:
        name = dep["name"]
        matches = [m for m in inventory if str(m.get("device", "")).endswith(":comfyui")
                   and (not device or m["device"] == device)
                   and str(m.get("name") or "").casefold() == PurePath(name).name.casefold()]
        exact = [m for m in matches if str(m.get("path") or "").replace("\\", "/").casefold().endswith(name.casefold())]
        chosen = exact or matches
        results.append({**dep, "status": "installed" if exact else "possible_match" if chosen else "missing",
                        "matches": [{"device": m["device"], "path": m["path"]} for m in chosen[:5]]})
    return {"dependencies": results, "total": len(results),
            "missing": sum(x["status"] == "missing" for x in results),
            "note": AUDIT_NOTE}


def audit(data, inventory, device="", db=None):
    res = audit_dependencies(extract_dependencies(data), inventory, device)
    if db is not None:
        res.update(extensions.audit_nodes(db, device, extract_node_types(data)))
    return res


def save_workflows(db, device, workflows):
    db.execute("DELETE FROM comfyui_workflows WHERE device=?", (device,))
    db.executemany(
        """INSERT INTO comfyui_workflows (device,path,name,relative_path,size_bytes,modified_ns,dependencies,node_types)
           VALUES (?,?,?,?,?,?,?,?)""",
        [(w["device"], w["path"], w["name"], w["relative_path"], w["size_bytes"], w["modified_ns"],
          json.dumps(w["dependencies"], separators=(",", ":")),
          json.dumps(w.get("node_types") or [], separators=(",", ":"))) for w in workflows],
    )


def list_workflows(db, device=""):
    query = "SELECT device,path,name,relative_path,size_bytes,modified_ns,dependencies,node_types FROM comfyui_workflows"
    params = ()
    if device:
        target = device if device.endswith(":comfyui") else device + ":comfyui"
        query += " WHERE device=?"
        params = (target,)
    rows = db.execute(query, params).fetchall()
    inv_rows = db.execute("SELECT device,path,name FROM models WHERE device LIKE '%:comfyui'").fetchall()
    inventory = [{"device": r[0], "path": r[1], "name": r[2]} for r in inv_rows]
    items = []
    for wf_device, path, name, rel_path, size_bytes, modified_ns, deps_json, nodes_json in rows:
        try:
            deps = json.loads(deps_json) if deps_json else []
        except ValueError:
            deps = []
        try:
            node_types = json.loads(nodes_json) if nodes_json else []
        except ValueError:
            node_types = []
        audited = audit_dependencies(deps, inventory, device=wf_device)
        ext_audit = extensions.audit_nodes(db, wf_device, node_types)
        items.append({
            "device": wf_device,
            "path": path,
            "name": name,
            "relative_path": rel_path,
            "size_bytes": size_bytes,
            "modified_ns": modified_ns,
            **audited,
            **ext_audit,
        })
    items.sort(key=lambda w: (w["device"].casefold(), w["relative_path"].casefold()))
    return items


def _clean_query(name):
    base = PurePath(name).name
    stem = re.sub(r"\.(safetensors|sft|ckpt|pt|pth|gguf|bin|onnx)$", "", base, flags=re.I)
    cleaned = re.sub(r"[_-]+", " ", stem).strip()
    return (cleaned or base)[:120]


def _hf_repo_from_url(url):
    match = re.match(r"^https://huggingface\.co/([^/]+/[^/]+)(?:/|$)", (url or "").strip())
    if not match:
        return None
    try:
        return validate_repo(match.group(1))
    except HTTPException:
        return None


def find_candidates(name, kind="", url="", shas=None, hw=None, get=fetch, list_hf_files=list_model_files):
    """Search Hugging Face and Civitai for downloadable files matching a workflow dependency."""
    target_name = PurePath(name).name.casefold()
    stem = re.sub(r"\.(safetensors|sft|ckpt|pt|pth|gguf|bin|onnx)$", "", PurePath(name).name, flags=re.I).casefold()
    query = _clean_query(name)
    default_folder = KIND_FOLDERS.get((kind or "").lower(), "checkpoints")
    shas = shas or set()
    candidates = []
    seen_refs = set()

    def add_hf_repo(repo, prioritize_exact=False):
        try:
            listing = list_hf_files(repo)
        except (HTTPException, OSError, ValueError):
            return
        files = listing.get("files") or []
        matched = [f for f in files if f["name"].casefold() == target_name]
        if not matched and prioritize_exact:
            matched = [f for f in files if stem and stem in f["name"].casefold()][:5]
        elif not matched:
            matched = [f for f in files if stem and stem in f["name"].casefold()][:3]
        for f in matched:
            ref = f"huggingface:{repo}/{f['path']}"
            if ref in seen_refs:
                continue
            seen_refs.add(ref)
            sha = (f.get("sha256") or "").lower()
            candidates.append({
                "provider": "huggingface",
                "repository": repo,
                "remote_path": f["path"],
                "name": f["name"],
                "size_bytes": f.get("size_bytes") or 0,
                "folder": default_folder,
                "on_pc": bool(sha) and sha in shas,
                "exact_name_match": f["name"].casefold() == target_name,
                "fit": rate(f["name"], f.get("size_bytes") or 0, hw),
                "url": f"https://huggingface.co/{repo}",
            })

    hint_repo = _hf_repo_from_url(url)
    if hint_repo:
        add_hf_repo(hint_repo, prioritize_exact=True)

    if len(query) >= 2:
        try:
            civitai = browse.search_civitai(query, "", "", "Most Downloaded", "", shas, get=get, hw=hw)
        except (HTTPException, OSError, ValueError):
            civitai = {"items": []}
        civitai_hits = []
        for item in civitai.get("items") or []:
            for version in (item.get("versions") or [])[:2]:
                for f in version.get("files") or []:
                    exact = f["name"].casefold() == target_name
                    if exact or f.get("primary") or (stem and stem in f["name"].casefold()):
                        civitai_hits.append((exact, item, version, f))
        civitai_hits.sort(key=lambda x: (not x[0], not x[3].get("primary")))
        for exact, item, version, f in civitai_hits[:6]:
            ref = f"civitai:{f['id']}"
            if ref in seen_refs:
                continue
            seen_refs.add(ref)
            candidates.append({
                "provider": "civitai",
                "model_id": item["id"],
                "version_id": version["id"],
                "file_id": f["id"],
                "name": f["name"],
                "model_name": item["name"],
                "version_name": version["name"],
                "base_model": version.get("base_model"),
                "size_bytes": f.get("size_bytes") or 0,
                "folder": f.get("folder") or default_folder,
                "on_pc": bool(f.get("on_pc")),
                "exact_name_match": exact,
                "fit": f.get("fit"),
                "url": item.get("url"),
            })

        try:
            hf = browse.search_huggingface(query, "", "Most Downloaded", get=get)
        except (HTTPException, OSError, ValueError):
            hf = {"items": []}
        for repo in (hf.get("items") or [])[:3]:
            if repo["id"] != hint_repo:
                add_hf_repo(repo["id"])

    candidates.sort(key=lambda c: (not c["exact_name_match"], c["on_pc"]))
    return {
        "query": query,
        "target": PurePath(name).name,
        "default_folder": default_folder,
        "candidates": candidates[:12],
    }
