"""Read-only ComfyUI installed workflow scanner (Windows and Linux)."""
import argparse
import json
import os
from pathlib import Path

MODEL_INPUTS = {
    "ckpt_name": "checkpoint", "unet_name": "diffusion", "lora_name": "lora",
    "vae_name": "vae", "clip_name": "text_encoder", "clip_name1": "text_encoder",
    "clip_name2": "text_encoder", "clip_name3": "text_encoder",
    "control_net_name": "controlnet", "upscale_model": "upscaler",
    "model_name": "model", "text_encoder_name": "text_encoder",
}
EXTENSIONS = (".safetensors", ".sft", ".ckpt", ".pt", ".pth", ".gguf", ".bin", ".onnx")
MAX_WORKFLOW_BYTES = 2_000_000
# Built into ComfyUI's interface: never in /object_info, and no extension is needed for them.
FRONTEND_NODES = {"Note", "MarkdownNote", "Reroute", "PrimitiveNode"}
ALLOWED_URL_PREFIXES = ("https://huggingface.co/", "https://civitai.com/")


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
    if value.startswith(ALLOWED_URL_PREFIXES):
        return value
    return None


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


def extract_dependencies(data):
    """Extract deduplicated model dependencies from a ComfyUI workflow JSON dict."""
    if not isinstance(data, dict):
        return []
    raw = []
    raw.extend(_iter_ui_nodes(data.get("nodes")))
    definitions = data.get("definitions")
    if isinstance(definitions, dict) and isinstance(definitions.get("subgraphs"), list):
        for subgraph in definitions["subgraphs"]:
            if isinstance(subgraph, dict):
                raw.extend(_iter_ui_nodes(subgraph.get("nodes")))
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
                        raw.append((name, MODEL_INPUTS[key], title, None, None))
    deps = {}
    for name, kind, node, url, directory in raw:
        key = name.casefold()
        if key not in deps:
            entry = {"name": name, "kind": kind, "nodes": [node]}
            if url:
                entry["url"] = url
            if directory:
                entry["directory"] = directory
            deps[key] = entry
        else:
            if node not in deps[key]["nodes"]:
                deps[key]["nodes"].append(node)
            if url and not deps[key].get("url"):
                deps[key]["url"] = url
            if directory and not deps[key].get("directory"):
                deps[key]["directory"] = directory
    return list(deps.values())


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
    """Extract deduplicated node types (with optional cnr_id/aux_id) from a ComfyUI workflow."""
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
        if node_type in subgraph_ids or node_type in FRONTEND_NODES:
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


def discover_workflow_dirs(models_dirs=None):
    """Infer ComfyUI workflow directories from configured or discovered ComfyUI models dirs."""
    dirs = []
    seen = set()
    for m_dir in models_dirs or []:
        comfy_root = Path(m_dir).parent
        candidates = [comfy_root / "user" / "default" / "workflows"]
        user_dir = comfy_root / "user"
        if user_dir.is_dir():
            candidates.extend(sorted(user_dir.glob("*/workflows")))
        candidates.append(comfy_root / "workflows")
        for candidate in candidates:
            if candidate.is_dir() and not candidate.is_symlink():
                resolved = str(candidate.resolve())
                if resolved not in seen:
                    seen.add(resolved)
                    dirs.append(str(candidate))
    return dirs


def scan(root: Path, device: str):
    """Scan a ComfyUI workflows folder for .json workflows without executing any workflow data."""
    found = []
    if not root.is_dir():
        raise ValueError(f"Workflow folder does not exist: {root}")
    for base, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and not (Path(base) / d).is_symlink())
        for filename in sorted(files):
            if filename.startswith(".") or not filename.lower().endswith(".json"):
                continue
            path = Path(base) / filename
            if path.is_symlink():
                continue
            try:
                stat = path.stat()
            except OSError:
                continue
            if stat.st_size <= 0 or stat.st_size > MAX_WORKFLOW_BYTES:
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            deps = extract_dependencies(data)
            node_types = extract_node_types(data)
            found.append({
                "device": device,
                "path": str(path),
                "name": filename,
                "relative_path": path.relative_to(root).as_posix(),
                "size_bytes": stat.st_size,
                "modified_ns": stat.st_mtime_ns,
                "dependencies": deps,
                "node_types": node_types,
            })
    return found


def main():
    p = argparse.ArgumentParser(description="Preview the ComfyUI workflows the agent would find")
    p.add_argument("--workflows-dir", type=Path, required=True)
    args = p.parse_args()
    workflows = scan(args.workflows_dir, "preview:comfyui")
    print(f"Found {len(workflows)} workflows")
    for wf in workflows[:20]:
        print(wf["relative_path"], f"({len(wf['dependencies'])} model refs)")


if __name__ == "__main__":
    main()
