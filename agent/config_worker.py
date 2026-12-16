"""Apply per-model LLM context length and thinking settings queued from the ModelHarbor dashboard."""
import time
import requests

try:
    import llamacpp_scan
    import llamaswap
    import ollama_scan
    import lmstudio_scan
    import lemonade_scan
    from status import post_result
except ImportError:
    from . import llamacpp_scan, llamaswap, ollama_scan, lmstudio_scan, lemonade_scan
    from .status import post_result


def _apply_llamacpp(session, job, cfg, sleep=time.sleep):
    models_dir = cfg.get("llamacpp_models_dir")
    config_dir = cfg.get("llamaswap_config_dir")
    if not config_dir:
        raise ValueError("Set llamaswap_config_dir in agent.json to edit llama.cpp model settings")
    meta = job.get("runtime_meta") if isinstance(job.get("runtime_meta"), dict) else {}
    mid = meta.get("model_id") or llamacpp_scan.model_id(job.get("model_name") or job.get("path") or "")
    url = cfg.get("llamacpp_url", llamacpp_scan.DEFAULT_URL)
    was_loaded = False
    if url:
        try:
            running = llamacpp_scan.swap_running(session, url)
            was_loaded = isinstance(running, dict) and running.get(mid) in ("loaded", "loading")
        except requests.RequestException:
            was_loaded = False
    updated = llamaswap.update_model_config(
        models_dir,
        config_dir,
        mid,
        context_length=job.get("context_length"),
        thinking=job.get("thinking"),
        args=cfg.get("llamaswap_args"),
        ttl=cfg.get("llamaswap_ttl", llamaswap.DEFAULT_TTL),
        server=cfg.get("llamaswap_server", "llama-server"),
    )
    if was_loaded and url:
        try:
            llamacpp_scan.swap_action(session, url, "unload", mid)
        except (requests.RequestException, ValueError):
            pass
        # Give llama-swap -watch-config a moment to pick up the edited YAML before reloading.
        sleep(1.5)
        llamacpp_scan.swap_action(session, url, "load", mid)
    return {
        "applied_context_length": updated.get("context_length"),
        "applied_thinking": updated.get("thinking"),
    }


def _apply_ollama(session, job, cfg):
    if not cfg.get("ollama_enabled", True):
        raise ValueError("Ollama is disabled in the agent configuration")
    if job.get("thinking") is not None:
        raise ValueError("Ollama controls thinking per request rather than as a saved model setting")
    meta = job.get("runtime_meta") if isinstance(job.get("runtime_meta"), dict) else {}
    path = job.get("path") or ""
    model_name = meta.get("model_name") or job.get("model_name") or (
        path[len("ollama://"):] if path.startswith("ollama://") else ""
    )
    res = ollama_scan.update_context(
        session, cfg.get("ollama_url", "http://127.0.0.1:11434"), model_name, job.get("context_length")
    )
    return {"applied_context_length": res.get("context_length"), "applied_thinking": None}


def _apply_lmstudio(session, job, cfg):
    if not cfg.get("lmstudio_enabled", False):
        raise ValueError("LM Studio is disabled in the agent configuration")
    if job.get("thinking") is not None:
        raise ValueError("LM Studio controls thinking per request rather than on load")
    meta = job.get("runtime_meta") if isinstance(job.get("runtime_meta"), dict) else {}
    path = job.get("path") or ""
    model_key = meta.get("model_key") or (
        path[len("lmstudio://"):] if path.startswith("lmstudio://") else job.get("model_name") or ""
    )
    res = lmstudio_scan.update_context(
        session, cfg.get("lmstudio_url", "http://127.0.0.1:1234"), model_key, job.get("context_length")
    )
    return {"applied_context_length": res.get("context_length"), "applied_thinking": None}


def _apply_lemonade(session, job, cfg):
    if not cfg.get("lemonade_enabled", True):
        raise ValueError("Lemonade is disabled in the agent configuration")
    meta = job.get("runtime_meta") if isinstance(job.get("runtime_meta"), dict) else {}
    path = job.get("path") or ""
    model_name = meta.get("model_name") or job.get("model_name") or (
        path[len("lemonade://"):] if path.startswith("lemonade://") else ""
    )
    res = lemonade_scan.update_config(
        session,
        cfg.get("lemonade_url", lemonade_scan.DEFAULT_URL),
        model_name,
        context_length=job.get("context_length"),
        thinking=job.get("thinking"),
    )
    return {
        "applied_context_length": res.get("context_length"),
        "applied_thinking": res.get("thinking"),
    }


def apply_config(session, job, cfg, sleep=time.sleep):
    runtime = job.get("runtime")
    if runtime == "llamacpp":
        return _apply_llamacpp(session, job, cfg, sleep=sleep)
    if runtime == "ollama":
        return _apply_ollama(session, job, cfg)
    if runtime == "lmstudio":
        return _apply_lmstudio(session, job, cfg)
    if runtime == "lemonade":
        return _apply_lemonade(session, job, cfg)
    raise ValueError(f"Unsupported runtime for settings edit: {runtime}")


def process_one(session, server, token, agent, cfg, sleep=time.sleep):
    headers = {"X-ModelHarbor-Token": token}
    base = server.rstrip("/") + "/api/model-config/"
    res = session.get(base + "next", params={"agent": agent}, headers=headers, timeout=20)
    res.raise_for_status()
    job = res.json().get("job")
    if not job:
        return False
    body = {
        "agent": agent,
        "error": None,
        "applied_context_length": None,
        "applied_thinking": None,
    }
    try:
        body.update(apply_config(session, job, cfg, sleep=sleep))
    except (OSError, ValueError, TypeError, KeyError, requests.RequestException) as exc:
        body["error"] = str(exc)[:300]
    post_result(session, base + job["id"] + "/result", headers, body)
    return True
