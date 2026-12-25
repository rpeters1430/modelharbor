"""Run lightweight inference benchmarks for downloaded LLM models on the local PC."""
import json
import time
import requests
import lemonade_scan
import llamacpp_scan
from status import post_result


def _v1_base(url):
    base = (url or "").rstrip("/")
    return base if base.endswith("/v1") else base + "/v1"


def benchmark_ollama(session, ollama_url, model_name, prompt):
    t0 = time.monotonic()
    res = session.post(
        ollama_url.rstrip("/") + "/api/chat",
        json={"model": model_name, "messages": [{"role": "user", "content": prompt}], "stream": False},
        timeout=(15, 300),
    )
    if res.status_code != 200:
        raise ValueError(f"Ollama benchmark failed (HTTP {res.status_code})")
    data = res.json()
    duration_ms = int((time.monotonic() - t0) * 1000)
    eval_count = data.get("eval_count")
    eval_ns = data.get("eval_duration") or 0
    prompt_count = data.get("prompt_eval_count")
    prompt_ns = data.get("prompt_eval_duration") or 0
    load_ns = data.get("load_duration") or 0
    tps = round(eval_count / (eval_ns / 1e9), 2) if eval_count and eval_ns > 0 else None
    ptps = round(prompt_count / (prompt_ns / 1e9), 2) if prompt_count and prompt_ns > 0 else None
    ttft_ms = round((load_ns + prompt_ns) / 1e6, 1) if (load_ns or prompt_ns) else None
    return {
        "tokens_per_sec": tps,
        "ttft_ms": ttft_ms,
        "prompt_tokens_per_sec": ptps,
        "output_tokens": eval_count,
        "duration_ms": duration_ms,
    }


def _reason(res):
    """HTTP status plus the server's own message, when it sent one."""
    try:
        body = res.json()
    except (ValueError, AttributeError, requests.RequestException):
        body = None
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict):
        error = error.get("message")
    return f"HTTP {res.status_code}" + (f": {str(error)[:200]}" if error else "")


def benchmark_openai(session, base_url, model_name, prompt, api_key=None):
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    t0 = time.monotonic()
    first_token_at = None
    chunks = 0
    usage_tokens = None
    with session.post(
        _v1_base(base_url) + "/chat/completions",
        headers=headers,
        json={
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 128,
            "temperature": 0.2,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
        stream=True,
        timeout=(15, 300),
    ) as res:
        if res.status_code != 200:
            raise ValueError(f"Runtime benchmark failed: {_reason(res)}")
        for line in res.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                event = json.loads(payload)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            if event.get("error"):  # a server can fail after it answered 200
                error = event["error"]
                raise ValueError("Runtime benchmark failed: " + str(error.get("message") if isinstance(error, dict) else error)[:200])
            if isinstance(event.get("usage"), dict) and event["usage"].get("completion_tokens") is not None:
                usage_tokens = int(event["usage"]["completion_tokens"])
            choices = event.get("choices") or []
            if choices and isinstance(choices[0], dict):
                delta = choices[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    if first_token_at is None:
                        first_token_at = time.monotonic()
                    chunks += 1
    end = time.monotonic()
    if not chunks and not usage_tokens:
        raise ValueError("Runtime benchmark failed: the model returned no text")
    duration_ms = int((end - t0) * 1000)
    ttft_ms = round((first_token_at - t0) * 1000, 1) if first_token_at is not None else float(duration_ms)
    out_tokens = usage_tokens if usage_tokens is not None else chunks
    gen_seconds = max(0.001, end - (first_token_at or t0))
    tps = round(out_tokens / gen_seconds, 2) if out_tokens else None
    return {
        "tokens_per_sec": tps,
        "ttft_ms": ttft_ms,
        "prompt_tokens_per_sec": None,
        "output_tokens": out_tokens,
        "duration_ms": duration_ms,
    }


def request_name(job):
    """The name the job's server knows the model by, which is not always the name the inventory shows."""
    runtime, name, path = job.get("runtime"), job.get("model_name") or "", job.get("path") or ""
    if runtime == "llamacpp":  # listed by file name; llama-server and llama-swap drop the .gguf
        return llamacpp_scan.model_id(name)
    if runtime == "lmstudio" and path.startswith("lmstudio://"):  # listed by display name
        return path[len("lmstudio://"):]
    return name


def run_benchmark(session, job, urls):
    runtime = job.get("runtime")
    model_name = request_name(job)
    prompt = job.get("prompt") or "Explain quantization in two sentences."
    if runtime == "ollama":
        return benchmark_ollama(session, urls["ollama"], model_name, prompt)
    if runtime in ("llamacpp", "llamaserver", "lmstudio", "lemonade", "unsloth"):
        key = urls.get(f"{runtime}_key")
        if runtime == "lemonade":  # load first, so time to first token measures the model and not the disk
            if model_name not in lemonade_scan._loaded_models(session, urls["lemonade"]):
                lemonade_scan.load(session, urls["lemonade"], model_name)
        return benchmark_openai(session, urls[runtime], model_name, prompt, api_key=key)
    raise ValueError(f"Unsupported benchmark runtime: {runtime}")


def process_one(session, server, token, agent, urls):
    headers = {"X-ModelHarbor-Token": token}
    base = server.rstrip("/") + "/api/benchmarks/"
    res = session.get(base + "next", params={"agent": agent}, headers=headers, timeout=20)
    res.raise_for_status()
    job = res.json().get("job")
    if not job:
        return False
    body = {
        "agent": agent,
        "tokens_per_sec": None,
        "ttft_ms": None,
        "prompt_tokens_per_sec": None,
        "output_tokens": None,
        "duration_ms": None,
        "error": None,
    }
    try:
        body.update(run_benchmark(session, job, urls))
    except (OSError, ValueError, TypeError, KeyError, requests.RequestException) as exc:
        body["error"] = str(exc)[:300]
    post_result(session, base + job["id"] + "/result", headers, body)
    return True
