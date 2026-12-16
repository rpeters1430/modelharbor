"""Lemonade Server inventory collection, system info, and per-model context/thinking updates."""
import argparse
import hashlib
import os
import re
from urllib.parse import urlsplit
import requests

try:
    import llamaswap
except ImportError:
    from . import llamaswap

DEFAULT_URL = "http://127.0.0.1:13305"  # Lemonade 9+; older releases listened on :8000

def auth_headers():
    """Lemonade started with an API key wants it as a bearer token. Like other keys, it lives in
    the agent's environment (LEMONADE_API_KEY), never in config files or on the NAS."""
    key = os.environ.get("LEMONADE_API_KEY")
    return {"Authorization": "Bearer " + key} if key else {}

def raise_for_status(response):
    if response.status_code in (401, 403):
        raise ValueError(f"Lemonade refused the request (HTTP {response.status_code}); "
                         "set LEMONADE_API_KEY in the agent's environment to the server's API key")
    response.raise_for_status()

def _vram(gpu):
    value = float(gpu.get("vram_gb") or gpu.get("vram") or 0)
    return round(value if value > 1e6 else value * 2**30)  # some Lemonade builds report bytes under "vram_gb"

def system_info(session, base_url):
    """The Lemonade machine's GPU, RAM and free model storage, for sizing LLM downloads.
    Lemonade may run on another PC than the agent, so the agent's own hardware does not apply."""
    response = session.get(base_url.rstrip("/") + "/api/v1/system-info", headers=auth_headers(), timeout=20)
    raise_for_status(response)
    body = response.json()
    devices = body.get("devices") or {}
    gpus = [(vendor, g) for vendor in ("nvidia", "amd") for g in devices.get(vendor + "_gpu") or []
            if isinstance(g, dict) and g.get("available") and g.get("name")]
    gpus.sort(key=lambda vg: (bool(vg[1].get("integrated")), -_vram(vg[1])))  # discrete, biggest first
    memory = re.match(r"\s*([\d.]+)\s*GB", str(body.get("Physical Memory") or ""))
    storage = body.get("model_storage") or {}
    info = {"host": urlsplit(base_url).hostname,
            "ram_bytes": int(float(memory[1]) * 2**30) if memory else None,
            "free_bytes": int(storage["free_bytes"]) if isinstance(storage.get("free_bytes"), (int, float)) else None}
    if gpus:
        vendor, gpu = gpus[0]
        info.update(gpu=str(gpu["name"])[:120], vendor=vendor, vram_bytes=_vram(gpu) or None)
    return info


def _loaded_models(session, base_url):
    """Best-effort {model_name: recipe_options_dict} for currently loaded models from GET /api/v1/health."""
    try:
        res = session.get(base_url.rstrip("/") + "/api/v1/health", headers=auth_headers(), timeout=10)
        if getattr(res, "status_code", 200) >= 400:
            return {}
        body = res.json()
    except (requests.RequestException, ValueError, AttributeError):
        return {}
    if not isinstance(body, dict):
        return {}
    loaded = {}
    for entry in body.get("all_models_loaded") or []:
        if isinstance(entry, dict) and isinstance(entry.get("model_name"), str):
            opts = entry.get("recipe_options") if isinstance(entry.get("recipe_options"), dict) else {}
            loaded[entry["model_name"]] = opts
    single = body.get("model_loaded")
    if isinstance(single, str) and single and single not in loaded:
        loaded[single] = {}
    return loaded


def _build_runtime_meta(item, name, recipe, loaded_map):
    labels = [str(x) for x in (item.get("labels") or []) if isinstance(x, str)]
    opts = dict(item.get("recipe_options") if isinstance(item.get("recipe_options"), dict) else {})
    is_loaded = name in loaded_map
    if is_loaded and isinstance(loaded_map[name], dict):
        for k, v in loaded_map[name].items():
            opts.setdefault(k, v)
    raw_ctx = opts.get("ctx_size")
    ctx_size = raw_ctx if isinstance(raw_ctx, int) and not isinstance(raw_ctx, bool) and raw_ctx > 0 else None
    raw_args = str(opts.get("llamacpp_args") or "").strip()
    parsed = llamaswap.parse_llama_args(raw_args) if raw_args else {"context_length": None, "thinking": None}
    lower_labels = {lbl.lower() for lbl in labels}
    thinking_supported = ("reasoning" in lower_labels or "thinking" in lower_labels
                          or parsed["thinking"] in ("on", "off"))
    return {
        "runtime": "lemonade",
        "model_name": name,
        "recipe": recipe,
        "labels": labels or None,
        "context_length": ctx_size or parsed["context_length"],
        "thinking": parsed["thinking"] or "auto",
        "thinking_supported": thinking_supported,
        "loaded": is_loaded,
        "llamacpp_args": raw_args or None,
        "config_editable": True,
        "thinking_editable": recipe == "llamacpp" and thinking_supported,
    }


def collect(session, base_url, device, include_meta=False):
    """List the models Lemonade has downloaded (GET /api/v1/models shows only local ones by default)."""
    response = session.get(base_url.rstrip("/") + "/api/v1/models", headers=auth_headers(), timeout=20)
    raise_for_status(response)
    loaded_map = _loaded_models(session, base_url) if include_meta else {}
    records = []
    for item in response.json().get("data", []):
        checkpoint = str((item.get("checkpoints") or {}).get("main") or item.get("checkpoint") or "")[:1024] or None
        name = item.get("id")
        if not name or item.get("downloaded") is False or item.get("recipe") == "cloud":
            continue
        try:
            size = max(0, int(float(item.get("size") or 0) * 2**30))  # Lemonade reports GiB, 2 decimals
        except (TypeError, ValueError):
            size = 0
        recipe = str(item.get("recipe") or "unknown")[:50]
        record = {
            "device": device, "path": "lemonade://" + name,
            "name": name, "kind": "lemonade/" + recipe,
            "size_bytes": size, "modified_ns": 0,
            "sha256": None,  # Lemonade publishes no file digest
            # "owner/repo:variant" when Lemonade pulled it from Hugging Face, else the local .gguf path.
            "checkpoint": checkpoint,
            "update_available": bool(item.get("update_available")),
            # Lemonade lists one file under several names ("gemma4-12b", "extra.gemma4-12b", "gemma4:12b").
            # The same file id makes the dashboard count it once, like a hard link.
            "file_id": checkpoint and "ckpt:" + hashlib.sha256(checkpoint.casefold().encode()).hexdigest()[:40],
        }
        if include_meta:
            record["runtime_meta"] = _build_runtime_meta(item, name, recipe, loaded_map)
        records.append(record)
    return records


def _error_detail(response):
    if response.status_code in (401, 403):
        return f"HTTP {response.status_code}; set LEMONADE_API_KEY in the agent's environment"
    try:
        body = response.json()
    except ValueError:
        return f"HTTP {response.status_code}"
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            err = err.get("message")
        return str(err or body.get("message") or f"HTTP {response.status_code}")[:200]
    return f"HTTP {response.status_code}"


def update_config(session, base_url, model_name, context_length=None, thinking=None):
    """Persist context_length and/or thinking (--reasoning on|off) in Lemonade via /api/v1/load
    with save_options=True, unloading first if already loaded so the new settings apply immediately."""
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("Missing Lemonade model name")
    base = base_url.rstrip("/") + "/api/v1/"
    headers = auth_headers()
    existing_args = ""
    recipe = None
    try:
        models_res = session.get(base + "models", headers=headers, timeout=20)
        raise_for_status(models_res)
        for item in (models_res.json() or {}).get("data") or []:
            if isinstance(item, dict) and item.get("id") == model_name:
                recipe = item.get("recipe")
                opts = item.get("recipe_options") if isinstance(item.get("recipe_options"), dict) else {}
                existing_args = str(opts.get("llamacpp_args") or "").strip()
                break
    except (requests.RequestException, ValueError):
        pass
    if thinking is not None and recipe and recipe != "llamacpp":
        raise ValueError("Thinking toggle is only supported for Lemonade llama.cpp models")
    loaded = _loaded_models(session, base_url)
    if model_name in loaded:
        try:
            session.post(base + "unload", json={"model_name": model_name}, headers=headers, timeout=(10, 120))
        except requests.RequestException:
            pass
    payload = {"model_name": model_name, "save_options": True}
    if context_length is not None:
        payload["ctx_size"] = int(context_length)
    applied_thinking = None
    if thinking is not None:
        new_tokens = llamaswap.apply_llama_args(existing_args, thinking=thinking)
        payload["llamacpp_args"] = " ".join(llamaswap._shell(t) for t in new_tokens)
        applied_thinking = thinking
    res = session.post(base + "load", json=payload, headers=headers, timeout=(30, 900))
    if res.status_code >= 400:
        raise ValueError(f"Lemonade could not update {model_name}: {_error_detail(res)}")
    return {"context_length": context_length, "thinking": applied_thinking}


def main():
    # Preview only: modelharbor_agent.py uploads, under the device name in its config.
    parser = argparse.ArgumentParser(description="Preview the Lemonade Server models the agent would find")
    parser.add_argument("--lemonade-url", default=DEFAULT_URL)
    parser.add_argument("--dry-run", action="store_true", help="Accepted for older instructions; this script never uploads")
    args = parser.parse_args()
    with requests.Session() as session:
        models = collect(session, args.lemonade_url, "preview:lemonade")
    print(f"Found {len(models)} Lemonade models")
    for model in models:
        print(model["name"], model["kind"], model["size_bytes"])

if __name__ == "__main__":
    main()
