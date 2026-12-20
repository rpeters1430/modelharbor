"""List, download and delete models on a llama-server in router mode, using only its HTTP API.

Unlike llamacpp_scan, which needs the server's models folder on this PC, the server may run anywhere the
agent can reach. llama-server downloads Hugging Face models into its own cache, and only deletes from there."""
import json
import logging
import os
import re
import time
from urllib.parse import urlsplit

import requests

LOG = logging.getLogger("modelharbor.llamaserver")
DEFAULT_URL = "http://127.0.0.1:8080"
# A model llama-server can be asked to download: a Hugging Face repository and a quant from its file names.
MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}:[A-Za-z0-9_]{1,40}")
STATUSES = {"downloading", "incomplete", "downloaded", "unloaded", "loading", "loaded", "sleeping"}
POLL_SECONDS = 5
PROGRESS_SECONDS = 10
# How long a finished download may take to be listed: the server re-reads its cache on the next request.
MISSING_GRACE = 30
# How long llama-server may stay unreachable (a restart, a network drop) before a download counts as failed.
UNREACHABLE_GRACE = 300


def api_root(base_url):
    base_url = (base_url or "").strip()
    parsed = urlsplit(base_url)
    if (parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password
            or parsed.query or parsed.fragment):
        raise ValueError("llama-server URL must be an HTTP(S) endpoint without credentials, query, or fragment")
    return base_url.rstrip("/").removesuffix("/v1")  # people paste the address their chat app uses


def auth_headers():
    """llama-server's --api-key, from the agent's environment (never agent.json)."""
    key = os.environ.get("LLAMASERVER_API_KEY") or os.environ.get("LLAMACPP_API_KEY")
    return {"Authorization": "Bearer " + key} if key else {}


def _check(response, doing):
    """Raise ValueError with llama-server's own reason unless the request succeeded."""
    if response.status_code in (401, 403):
        raise ValueError("llama-server refused the API key; set LLAMASERVER_API_KEY in the agent's environment")
    if response.status_code >= 400:
        try:
            detail = response.json().get("error")
            detail = detail.get("message") if isinstance(detail, dict) else detail
        except (ValueError, AttributeError):
            detail = None
        raise ValueError(f"llama-server could not {doing}: {str(detail or 'HTTP ' + str(response.status_code))[:200]}")


def _confirm(response, doing):
    _check(response, doing)
    try:
        body = response.json()
    except ValueError:
        body = None
    if not isinstance(body, dict) or body.get("success") is not True:
        raise ValueError(f"llama-server did not confirm that it could {doing}")


def _entries(session, base):
    """The router's model list. Raises ValueError when the server is not in router mode."""
    response = session.get(base + "/models", headers=auth_headers(), timeout=20)
    _check(response, "list its models")
    try:
        body = response.json()
    except ValueError:
        body = None
    if not isinstance(body, dict) or not isinstance(body.get("data"), list):
        raise ValueError("The server did not answer like llama-server; check llamaserver_url")
    entries = [item for item in body["data"] if isinstance(item, dict) and isinstance(item.get("id"), str)]
    # A server started with one model lists it without a status, and has no download or delete.
    if any(not isinstance(item.get("status"), dict) for item in entries):
        raise ValueError("llama-server is not in router mode; start it without a model (-m or -hf)")
    return entries


def _status(item):
    if item["status"].get("failed"):
        return "failed"
    value = item["status"].get("value")
    return value if value in STATUSES else "unknown"


def _find(entries, model):
    # The server upper-cases the quant of a cached model, so ids are compared without case.
    return next((item for item in entries if item["id"].casefold() == model.casefold()), None)


def _removable(item):
    return item.get("can_remove") is True or item.get("source") == "cache"


def _measured(item):
    """The devices in a model's memory report, [] without one. llama-server measures its models only when it runs
    with --models-memory-margin; loaded ("effective") or not ("min"), the weights are the same."""
    memory = item.get("memory") if isinstance(item.get("memory"), dict) else {}
    report = memory.get("min") if isinstance(memory.get("min"), dict) else memory.get("effective")
    devices = report.get("devices") if isinstance(report, dict) else None
    return [d for d in devices if isinstance(d, dict)] if isinstance(devices, list) else []


def _bytes(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and 0 < value < 2 ** 60 else 0


def _vram(entries):
    """Total memory of the GPUs the server's models were measured on, or None. Host memory has no total."""
    gpus = {}
    for item in entries:
        for device in _measured(item):
            if device.get("kind") == "device" and isinstance(device.get("name"), str):
                gpus[device["name"]] = max(gpus.get(device["name"], 0), _bytes(device.get("total")))
    return sum(gpus.values()) or None


def collect(session, base_url, device, skip=()):
    """(inventory records of the router's models, its GPU memory in bytes or None).
    skip: model ids already listed from the PC's models folder."""
    skip = {name.casefold() for name in skip}
    records, seen = [], set()
    entries = _entries(session, api_root(base_url))
    for item in entries:
        mid = item["id"]
        if not mid.strip() or len(mid) > 500 or mid.casefold() in seen:
            LOG.warning("Skipping a llama-server model with an unusable name")
            continue
        if mid.casefold() in skip and not _removable(item):
            continue
        seen.add(mid.casefold())
        # Only a loaded model reports its size; the NAS keeps the last size it was told, and until it has one
        # shows the weights' measured memory, which can differ from the file either way and leaves out an mmproj.
        meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
        size = _bytes(meta.get("size"))
        estimate = sum(_bytes(d.get("model")) for d in _measured(item))
        context = item.get("context_length") or meta.get("n_ctx_train")
        source = item.get("source")
        records.append({"device": device, "path": "llamaserver://" + mid, "name": mid, "kind": "llamaserver/gguf",
                        "size_bytes": size, "modified_ns": 0, "file_id": None, "sha256": None,
                        "checkpoint": mid if MODEL.fullmatch(mid) else None,
                        "runtime_meta": {"runtime": "llamaserver", "model_id": mid, "status": _status(item),
                                         "source": source if source in ("cache", "models_dir", "preset") else None,
                                         "can_remove": _removable(item),
                                         "estimated_size": estimate or None,
                                         "context_length": context if isinstance(context, int) and context > 0 else None}})
    return records, _vram(entries)


def action(session, base_url, which, mid):
    """Load or unload a model."""
    if which not in ("load", "unload") or not mid:
        raise ValueError("Unsupported llama-server action")
    response = session.post(api_root(base_url) + "/models/" + which, json={"model": mid},
                            headers=auth_headers(), timeout=(10, 600))
    _confirm(response, f"{which} {mid}")


def delete(session, base_url, meta):
    """Delete a model from llama-server's cache. A model from a folder or preset is refused by the server too."""
    mid = meta.get("model_id")
    if not isinstance(mid, str) or not mid:
        raise ValueError("The llama-server model is not identified")
    base = api_root(base_url)
    item = _find(_entries(session, base), mid)
    if item is None:
        raise ValueError("llama-server no longer lists this model; rescan to refresh the dashboard")
    if not _removable(item):
        raise ValueError("llama-server only deletes models from its download cache, and this one is from a folder or preset")
    response = session.delete(base + "/models", params={"model": item["id"]}, headers=auth_headers(), timeout=(10, 300))
    _confirm(response, f"delete {mid}")


def _progress(event, model):
    """Bytes of every file downloaded so far, from one server-sent event about this model, or None."""
    if not isinstance(event, dict) or str(event.get("model") or "").casefold() != model.casefold():
        return None
    data = event.get("data") if isinstance(event.get("data"), dict) else {}
    files = data.get("progress") if isinstance(data.get("progress"), dict) else data
    counts = [f["done"] for f in files.values() if isinstance(f, dict) and isinstance(f.get("done"), (int, float))]
    return int(sum(counts)) if counts else None


def _events(session, base):
    """llama-server's event stream, forever. Yields None when nothing arrived, so the caller can poll the list."""
    while True:
        started = time.monotonic()
        try:
            with session.get(base + "/models/sse", headers=auth_headers(), stream=True, timeout=(10, POLL_SECONDS)) as response:
                if response.status_code == 200:
                    for line in response.iter_lines(chunk_size=1):
                        event = None
                        if line.startswith(b"data:"):
                            try:
                                event = json.loads(line[5:])
                            except ValueError:
                                pass
                        yield event
        except requests.RequestException:
            pass  # quiet for POLL_SECONDS, or unreachable: the caller's poll tells which
        time.sleep(max(0.0, POLL_SECONDS - (time.monotonic() - started)))
        yield None


def download(session, base_url, model, report_progress, resuming=False, expected_bytes=None, events=_events,
             clock=time.monotonic):
    """Have llama-server download "owner/repo:QUANT" into its cache, and wait until it lists the model.

    The event stream only supplies progress. The model list decides when the download ended, because events
    are not replayed to a client that connects late."""
    if not MODEL.fullmatch(model or ""):
        raise ValueError("llama-server download must name a Hugging Face repository and quant")
    base = api_root(base_url)
    item = _find(_entries(session, base), model)
    state = _status(item) if item else None
    if item and state not in ("downloading", "incomplete"):
        if not resuming:
            raise ValueError("llama-server already has this model")
        return item["id"]  # finished while the agent was restarting
    if state != "downloading":
        response = session.post(base + "/models", json={"model": model}, headers=auth_headers(), timeout=(10, 120))
        _confirm(response, f"start downloading {model}")
        report_progress(0, "started")
    done, last_report, last_poll, missing_since, unreachable_since = 0, clock(), clock(), None, None
    for event in events(session, base):
        progress = _progress(event, model)
        if progress is not None:
            done = max(done, progress)
        now = clock()
        if now - last_report >= PROGRESS_SECONDS:  # also the sign of life that keeps the job from looking stalled
            report_progress(done, "started")
            last_report = now
        if now - last_poll < POLL_SECONDS:
            continue
        last_poll = now
        try:
            item = _find(_entries(session, base), model)
        except requests.RequestException:
            unreachable_since = now if unreachable_since is None else unreachable_since
            if now - unreachable_since > UNREACHABLE_GRACE:
                raise ValueError("llama-server stopped responding during the download") from None
            continue
        unreachable_since = None
        if item is None:
            missing_since = now if missing_since is None else missing_since
            if now - missing_since > MISSING_GRACE:
                raise ValueError("llama-server dropped the download; check its log "
                                 "(a gated repository needs HF_TOKEN in llama-server's own environment: "
                                 "its download API takes no token, so the dashboard's Tokens can't reach it)")
            continue
        missing_since = None
        state = _status(item)
        if state == "incomplete":
            raise ValueError("llama-server stopped the download before it finished; retry to resume it, or check its log")
        if state == "failed":
            raise ValueError("llama-server could not download the model; check its log")
        if state in ("unloaded", "loading", "loaded", "sleeping", "downloaded"):
            if expected_bytes:
                report_progress(int(expected_bytes), "started")
            return item["id"]
    raise ValueError("llama-server's progress ended before the download did")
