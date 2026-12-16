"""Read-only inventory collection for LM Studio's native v1 REST API."""
import os
import socket
from urllib.parse import urlsplit

import requests


def auth_headers():
    """Read the optional LM Studio API key from the agent's environment."""
    key = os.environ.get("LMSTUDIO_API_KEY")
    return {"Authorization": "Bearer " + key} if key else {}


def _api_root(base_url):
    parsed = urlsplit((base_url or "").strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("LM Studio URL must be an http(s) endpoint without embedded credentials")
    if parsed.query or parsed.fragment:
        raise ValueError("LM Studio URL must not contain a query or fragment")
    return base_url.rstrip("/") + "/api/v1/"


def _raise_for_status(response):
    if response.status_code in (401, 403):
        raise ValueError("LM Studio refused the request; set LMSTUDIO_API_KEY in the agent's environment")
    response.raise_for_status()


def endpoint_info(base_url):
    parsed = urlsplit(base_url)
    host = parsed.hostname or ""
    local = host.casefold() in {"localhost", "127.0.0.1", "::1", socket.gethostname().casefold()}
    return {"host": host[:253], "local": local}


def collect(session, base_url, device):
    """Return downloaded LM Studio models, preserving the model key and loaded-instance metadata."""
    response = session.get(_api_root(base_url) + "models", headers=auth_headers(), timeout=20)
    _raise_for_status(response)
    body = response.json()
    if not isinstance(body, dict) or not isinstance(body.get("models"), list):
        raise ValueError("LM Studio returned an unsupported model-list response")

    records = []
    malformed = 0
    for item in body["models"]:
        if not isinstance(item, dict):
            malformed += 1
            continue
        key = item.get("key")
        if not isinstance(key, str) or not key.strip() or len(key) > 1024:
            malformed += 1
            continue
        try:
            size = max(0, int(item.get("size_bytes") or 0))
        except (TypeError, ValueError, OverflowError):
            size = 0
        model_type = item.get("type") if item.get("type") in ("llm", "embedding", "decision") else "unknown"
        loaded = item.get("loaded_instances")
        if not isinstance(loaded, list):
            loaded = []
        instances = []
        for instance in loaded:
            if not isinstance(instance, dict) or not isinstance(instance.get("id"), str):
                continue
            config = instance.get("config") if isinstance(instance.get("config"), dict) else {}
            instances.append({"id": instance["id"][:512], "context_length": config.get("context_length")})
        quantization = item.get("quantization")
        if isinstance(quantization, dict):
            quantization = {k: quantization.get(k) for k in ("name", "bits_per_weight")}
        else:
            quantization = None
        caps = item.get("capabilities") if isinstance(item.get("capabilities"), dict) else None
        max_ctx = item.get("max_context_length")
        max_ctx_int = max_ctx if isinstance(max_ctx, int) and not isinstance(max_ctx, bool) and max_ctx > 0 else None
        active_ctx = next((inst.get("context_length") for inst in instances
                           if isinstance(inst.get("context_length"), int) and inst["context_length"] > 0), None)
        thinking_supported = None
        if isinstance(caps, dict):
            for cap_key in ("reasoning", "thinking"):
                if isinstance(caps.get(cap_key), bool):
                    thinking_supported = caps[cap_key]
                    break
        runtime_meta = {
            "runtime": "lmstudio",
            "model_key": key,
            "type": model_type,
            "architecture": item.get("architecture"),
            "quantization": quantization,
            "params_string": item.get("params_string"),
            "format": item.get("format"),
            "max_context_length": max_ctx,
            "context_length": active_ctx,
            "capabilities": caps,
            "loaded_instances": instances,
            "loaded": bool(instances),
            "thinking_supported": thinking_supported,
            "config_editable": bool(max_ctx_int),
            "thinking_editable": False,
        }
        records.append({
            "device": device,
            "path": "lmstudio://" + key,
            "name": str(item.get("display_name") or key)[:512],
            "kind": "lmstudio/" + model_type,
            "size_bytes": size,
            "modified_ns": 0,
            "file_id": None,
            "sha256": None,
            "checkpoint": key[:1024],
            "base_model_guess": str(item.get("architecture") or "")[:100] or None,
            "meta_title": str(item.get("display_name") or "")[:250] or None,
            "runtime_meta": runtime_meta,
        })
    if not records and malformed:
        raise ValueError("LM Studio returned no usable model records")
    return records


def _error_detail(response):
    if response.status_code in (401, 403):
        return "LM Studio refused the request; set LMSTUDIO_API_KEY in the agent's environment"
    try:
        body = response.json()
    except ValueError:
        return f"LM Studio returned HTTP {response.status_code}"
    if isinstance(body, dict):
        msg = body.get("error") or body.get("message")
        if isinstance(msg, dict):
            msg = msg.get("message")
        return str(msg or f"LM Studio returned HTTP {response.status_code}")[:200]
    return f"LM Studio returned HTTP {response.status_code}"


def update_context(session, base_url, model_key, context_length):
    """Unload any active instances of model_key in LM Studio, then load it with the new context_length."""
    if not isinstance(model_key, str) or not model_key.strip():
        raise ValueError("Missing LM Studio model key")
    if not isinstance(context_length, int) or isinstance(context_length, bool) or context_length < 1:
        raise ValueError("LM Studio requires a positive context length")
    root = _api_root(base_url)
    headers = auth_headers()
    list_res = session.get(root + "models", headers=headers, timeout=20)
    _raise_for_status(list_res)
    body = list_res.json()
    instances = []
    if isinstance(body, dict) and isinstance(body.get("models"), list):
        for item in body["models"]:
            if isinstance(item, dict) and item.get("key") == model_key:
                for inst in item.get("loaded_instances") or []:
                    if isinstance(inst, dict) and isinstance(inst.get("id"), str) and inst["id"]:
                        instances.append(inst["id"])
                break
    for inst_id in instances:
        unload_res = session.post(root + "models/unload", json={"instance_id": inst_id},
                                  headers=headers, timeout=(15, 120))
        if unload_res.status_code >= 400:
            raise ValueError(_error_detail(unload_res))
    load_res = session.post(root + "models/load",
                            json={"model": model_key, "context_length": context_length},
                            headers=headers, timeout=(20, 600))
    if load_res.status_code >= 400:
        raise ValueError(_error_detail(load_res))
    return {"context_length": context_length}


