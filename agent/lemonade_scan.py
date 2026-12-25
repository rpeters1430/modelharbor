"""Lemonade Server inventory collection, system info, per-model context/thinking updates, and deletes."""
import argparse
import hashlib
import os
import re
from urllib.parse import quote, urlsplit
import requests

try:
    import llamaswap
except ImportError:
    from . import llamaswap

DEFAULT_URL = "http://127.0.0.1:13305"  # Lemonade 9+; older releases listened on :8000
CONTEXT_RECIPES = ("llamacpp", "flm", "ryzenai-llm")  # the recipes with a ctx_size option
# "owner/repo" or "owner/repo:variant": Lemonade downloaded it. Anything else is a path on that PC.
HF_CHECKPOINT = re.compile(r"[A-Za-z0-9][\w.-]{0,95}/[A-Za-z0-9][\w.-]{0,95}(?::[\w .()+,-]{1,200})?")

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


def _vision(item, labels):
    """{"state": "ready" | "missing", "file": name or None} for a vision model, None for a text-only one.

    The "vision" label is not proof: Lemonade can set it on a model registered without its projector (mmproj),
    and that model cannot read images. So this reports the file itself."""
    checkpoints = item.get("checkpoints") if isinstance(item.get("checkpoints"), dict) else {}
    projector = checkpoints.get("mmproj")
    if not isinstance(projector, str) or not projector:
        return {"state": "missing", "file": None} if "vision" in labels else None
    present = next((c.get("present") for c in item.get("checkpoint_status") or []
                    if isinstance(c, dict) and c.get("type") == "mmproj"), True)
    return {"state": "ready" if present else "missing", "file": re.split(r"[:/\\]", projector)[-1][:200]}


def _build_runtime_meta(item, name, recipe, loaded_map):
    labels = [str(x) for x in (item.get("labels") or []) if isinstance(x, str)]
    opts = dict(item.get("recipe_options") if isinstance(item.get("recipe_options"), dict) else {})
    is_loaded = name in loaded_map
    if opts.get("ctx_size") == -1:
        del opts["ctx_size"]  # "automatic": a loaded model reports the size Lemonade chose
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
    max_ctx = item.get("max_context_window")
    return {
        "runtime": "lemonade",
        "model_name": name,
        "recipe": recipe,
        "labels": labels or None,
        "vision": _vision(item, lower_labels),
        "context_length": ctx_size or parsed["context_length"],
        "max_context_length": max_ctx if isinstance(max_ctx, int) and not isinstance(max_ctx, bool) and max_ctx > 0 else None,
        "thinking": parsed["thinking"] or "auto",
        "thinking_supported": thinking_supported,
        "loaded": is_loaded,
        "llamacpp_args": raw_args or None,
        "config_editable": recipe in CONTEXT_RECIPES,
        "thinking_editable": recipe == "llamacpp" and thinking_supported,
    }


def _main_checkpoint(item):
    return str((item.get("checkpoints") or {}).get("main") or item.get("checkpoint") or "")[:1024] or None


def collect(session, base_url, device, include_meta=False):
    """List the models Lemonade has downloaded (GET /api/v1/models shows only local ones by default)."""
    response = session.get(base_url.rstrip("/") + "/api/v1/models", headers=auth_headers(), timeout=20)
    raise_for_status(response)
    loaded_map = _loaded_models(session, base_url) if include_meta else {}
    records = []
    for item in response.json().get("data", []):
        checkpoint = _main_checkpoint(item)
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


def public_name(name):
    """Lemonade registers added models as "user.X" but lists them as "X", and accepts either name."""
    return name.removeprefix("user.") if isinstance(name, str) else name


def _find_model(session, base, model_name):
    """The model's entry in GET /api/v1/models, or None when Lemonade no longer has it."""
    response = session.get(base + "models", headers=auth_headers(), timeout=20)
    raise_for_status(response)
    items = [i for i in (response.json() or {}).get("data") or [] if isinstance(i, dict)]
    return (next((i for i in items if i.get("id") == model_name), None)
            or next((i for i in items if public_name(i.get("id")) == public_name(model_name)), None))


def unload_if_loaded(session, base_url, model_name):
    """Unload one model so the next load starts with its current files and settings."""
    if public_name(model_name) not in {public_name(n) for n in _loaded_models(session, base_url)}:
        return False
    response = session.post(base_url.rstrip("/") + "/api/v1/unload", json={"model_name": model_name},
                            headers=auth_headers(), timeout=(10, 120))
    if response.status_code >= 400:
        raise ValueError(f"Lemonade could not unload {model_name}: {_error_detail(response)}")
    return True


def load(session, base_url, model_name, **options):
    response = session.post(base_url.rstrip("/") + "/api/v1/load", json={"model_name": model_name, **options},
                            headers=auth_headers(), timeout=(30, 900))
    if response.status_code >= 400:
        raise ValueError(_error_detail(response))


def update_config(session, base_url, model_name, context_length=None, thinking=None):
    """Save context_length and/or thinking (--reasoning on|off) in Lemonade, then reload the model with them.

    /models/{id}/options merges into the saved options. /load with save_options replaces them all, so on an
    older Lemonade without the options route the options already saved are sent along."""
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("Missing Lemonade model name")
    base = base_url.rstrip("/") + "/api/v1/"
    # Without the saved options a change could wipe the user's own llama.cpp arguments, so an error stops here.
    item = _find_model(session, base, model_name)
    if not item:
        raise ValueError(f"Lemonade no longer lists {model_name}; rescan the PC")
    recipe = item.get("recipe")
    if recipe not in CONTEXT_RECIPES:
        raise ValueError(f"Lemonade's {recipe} models have no context length or thinking setting")
    if thinking is not None and recipe != "llamacpp":
        raise ValueError("Thinking toggle is only supported for Lemonade llama.cpp models")
    saved = item.get("recipe_options") if isinstance(item.get("recipe_options"), dict) else {}
    changes = {}
    if context_length is not None:
        changes["ctx_size"] = int(context_length)
    if thinking is not None:
        tokens = llamaswap.apply_llama_args(str(saved.get("llamacpp_args") or ""), thinking=thinking)
        # null removes the saved value, so the model follows Lemonade's own default again.
        changes["llamacpp_args"] = " ".join(llamaswap._shell(t) for t in tokens) or None
    response = session.post(base + "models/" + quote(model_name, safe="") + "/options", json=changes,
                            headers=auth_headers(), timeout=(10, 60))
    options = {}
    if response.status_code in (404, 405):
        options = {**saved, **changes, "save_options": True}
        if options.get("llamacpp_args", "") is None:
            options["llamacpp_args"] = ""
    elif response.status_code >= 400:
        raise ValueError(f"Lemonade could not update {model_name}: {_error_detail(response)}")
    unload_if_loaded(session, base_url, model_name)
    try:
        load(session, base_url, model_name, **options)
    except ValueError as exc:
        saved_first = "" if options else "The settings were saved, but "
        raise ValueError(f"{saved_first}Lemonade could not load {model_name}: {exc}") from exc
    return {"context_length": context_length, "thinking": thinking}


def delete(session, base_url, meta):
    """Delete a model Lemonade downloaded. Lemonade unloads it, and keeps files another of its models uses.

    The checkpoint must still be the inventoried one, and must name a Hugging Face repository: a path is the
    user's own file, which is not Lemonade's to delete."""
    name, checkpoint = meta.get("model_name"), meta.get("checkpoint")
    if not isinstance(name, str) or not name or not isinstance(checkpoint, str):
        raise ValueError("The Lemonade model is not identified; rescan the PC")
    if not HF_CHECKPOINT.fullmatch(checkpoint):
        raise ValueError("Lemonade uses this file from a folder of yours; delete the file there")
    base = base_url.rstrip("/") + "/api/v1/"
    item = _find_model(session, base, name)
    if not item or item.get("downloaded") is False:
        return  # already gone
    if _main_checkpoint(item) != checkpoint:
        raise ValueError("This Lemonade model changed since it was inventoried; nothing was deleted")
    response = session.post(base + "delete", json={"model_name": item["id"]}, headers=auth_headers(), timeout=(10, 300))
    try:
        body = response.json()
    except ValueError:
        body = None
    if response.status_code >= 400 or (isinstance(body, dict) and (body.get("status") == "error" or body.get("error"))):
        raise ValueError(f"Lemonade could not delete {name}: {_error_detail(response)}")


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
