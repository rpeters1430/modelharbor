"""Ollama inventory collection, metadata inspection (/api/show, /api/ps), and context editing (/api/create)."""
import argparse
import re
import shlex
import requests

THINKING_TEMPLATE = re.compile(r"<think>|enable_thinking|reasoning_content|reasoning_effort|<\|channel\|>|\[THINK\]|\.Thinking", re.I)


def parse_parameters(text):
    """Parse Ollama's /api/show `parameters` string into a dict usable with /api/create."""
    params = {}
    if not isinstance(text, str) or not text.strip():
        return params
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            parts = shlex.split(line)
        except ValueError:
            parts = line.split(None, 1)
        if len(parts) < 2:
            continue
        key, raw = parts[0], " ".join(parts[1:]) if len(parts) > 2 else parts[1]
        val = _coerce_param(raw)
        if key in params:
            if not isinstance(params[key], list):
                params[key] = [params[key]]
            params[key].append(val)
        else:
            params[key] = val
    return params


def _coerce_param(raw):
    low = raw.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def _running_models(session, base):
    """Best-effort {model_name: {"context_length": int | None}} from GET /api/ps."""
    try:
        res = session.get(base + "/api/ps", timeout=10)
        if getattr(res, "status_code", 200) >= 400:
            return {}
        body = res.json()
    except (requests.RequestException, ValueError, AttributeError):
        return {}
    running = {}
    for item in (body.get("models") if isinstance(body, dict) else []) or []:
        if not isinstance(item, dict):
            continue
        name = item.get("name") or item.get("model")
        if not isinstance(name, str) or not name:
            continue
        ctx = item.get("context_length")
        running[name] = {"context_length": ctx if isinstance(ctx, int) and ctx > 0 else None}
    return running


def _show_model(session, base, name):
    """Best-effort POST /api/show for one model; returns dict or None."""
    try:
        res = session.post(base + "/api/show", json={"model": name}, timeout=15)
        if getattr(res, "status_code", 200) >= 400:
            return None
        body = res.json()
        return body if isinstance(body, dict) else None
    except (requests.RequestException, ValueError, AttributeError):
        return None


def _extract_max_context(model_info):
    if not isinstance(model_info, dict):
        return None
    for key, val in model_info.items():
        if isinstance(key, str) and key.endswith(".context_length") and isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return val
    return None


def _model_meta(show, name, loaded_info=None):
    params = parse_parameters(show.get("parameters")) if show else {}
    configured_ctx = params.get("num_ctx") if isinstance(params.get("num_ctx"), int) and params.get("num_ctx") > 0 else None
    active_ctx = (loaded_info or {}).get("context_length")
    max_ctx = _extract_max_context(show.get("model_info")) if show else None
    caps_raw = show.get("capabilities") if show and isinstance(show.get("capabilities"), list) else None
    caps = [str(c).lower() for c in caps_raw if isinstance(c, str)] if caps_raw is not None else []
    thinking_supported = None
    if caps_raw is not None:
        thinking_supported = "thinking" in caps or isinstance(show.get("thinking"), dict)
    elif show and isinstance(show.get("thinking"), dict):
        thinking_supported = True
    elif show and isinstance(show.get("template"), str):
        thinking_supported = bool(THINKING_TEMPLATE.search(show["template"]))
    return {
        "runtime": "ollama",
        "model_name": name,
        "context_length": configured_ctx or active_ctx,
        "configured_context_length": configured_ctx,
        "max_context_length": max_ctx,
        "loaded": loaded_info is not None,
        "capabilities": caps or None,
        "thinking_supported": thinking_supported,
        "config_editable": True,
        "thinking_editable": False,
    }


def collect(session, base_url, device, include_meta=False):
    base = base_url.rstrip("/")
    response = session.get(base + "/api/tags", timeout=20)
    response.raise_for_status()
    running = _running_models(session, base) if include_meta else {}
    records = []
    for item in response.json().get("models", []):
        name = item.get("name") or item.get("model")
        if not name:
            continue
        details = item.get("details") or {}
        digest = item.get("digest") or ""
        record = {
            "device": device, "path": "ollama://" + name,
            "name": name, "kind": "ollama/" + str(details.get("family") or "unknown")[:50],
            "size_bytes": max(0, int(item.get("size") or 0)),
            "modified_ns": 0,
            # Manifest digest; the server compares it with the registry to spot updates.
            "sha256": digest if len(digest) == 64 else None,
        }
        if include_meta:
            show = _show_model(session, base, name)
            record["runtime_meta"] = _model_meta(show, name, running.get(name))
        records.append(record)
    return records


def update_context(session, base_url, model_name, context_length):
    """Update an Ollama model's default num_ctx in place via POST /api/create, reloading if currently loaded."""
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("Missing Ollama model name")
    if not isinstance(context_length, int) or isinstance(context_length, bool) or context_length < 512:
        raise ValueError("Ollama context length must be at least 512")
    base = base_url.rstrip("/")
    show = _show_model(session, base, model_name)
    params = parse_parameters(show.get("parameters")) if show else {}
    params["num_ctx"] = context_length
    was_loaded = model_name in _running_models(session, base)
    res = session.post(base + "/api/create",
                       json={"model": model_name, "from": model_name, "parameters": params, "stream": False},
                       timeout=(15, 300))
    if res.status_code >= 400:
        try:
            err = res.json().get("error")
        except ValueError:
            err = None
        raise ValueError(f"Ollama could not update {model_name}: {str(err or f'HTTP {res.status_code}')[:200]}")
    try:
        body = res.json()
    except ValueError:
        body = {}
    if isinstance(body, dict) and body.get("error"):
        raise ValueError(f"Ollama could not update {model_name}: {str(body['error'])[:200]}")
    if was_loaded:
        # Unload and reload so the new num_ctx takes effect immediately in VRAM.
        try:
            session.post(base + "/api/generate",
                         json={"model": model_name, "keep_alive": 0, "stream": False}, timeout=(10, 60))
            session.post(base + "/api/generate",
                         json={"model": model_name, "prompt": "", "keep_alive": "5m", "stream": False}, timeout=(15, 300))
        except requests.RequestException:
            pass
    return {"context_length": context_length}


def main():
    # Preview only: modelharbor_agent.py uploads, under the device name in its config.
    parser = argparse.ArgumentParser(description="Preview the Ollama models the agent would find")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--dry-run", action="store_true", help="Accepted for older instructions; this script never uploads")
    args = parser.parse_args()
    with requests.Session() as session:
        models = collect(session, args.ollama_url, "preview:ollama")
    print(f"Found {len(models)} Ollama models")
    for model in models:
        print(model["name"], model["size_bytes"])

if __name__ == "__main__":
    main()
