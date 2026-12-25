"""Tests for the model benchmark job lifecycle and agent benchmark worker."""
import pytest
import os
import sys
from pathlib import Path
os.environ["MODELHARBOR_AGENT_TOKEN"] = "test-token"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))

from fastapi.testclient import TestClient
from backend.app.main import app
import benchmark_worker


class FakeResponse:
    def __init__(self, status=200, body=None, lines=()):
        self.status_code, self._body, self._lines = status, body, list(lines)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise ValueError(f"HTTP {self.status_code}")

    def json(self):
        return self._body

    def iter_lines(self, decode_unicode=True):
        return iter(self._lines)


def test_benchmark_api_lifecycle_and_dedup(tmp_path, monkeypatch):
    from backend.app import main
    monkeypatch.setattr(main, "DB", tmp_path / "bench.sqlite3")
    client, auth = TestClient(app), {"X-ModelHarbor-Token": "test-token"}

    client.post("/api/inventory", headers=auth, json={
        "device": "pc:ollama",
        "models": [{"device": "pc:ollama", "path": "ollama://qwen3:8b", "name": "qwen3:8b",
                    "kind": "ollama/qwen3", "size_bytes": 5_000_000_000, "modified_ns": 1}],
    })
    client.post("/api/inventory", headers=auth, json={
        "device": "pc:comfyui",
        "models": [{"device": "pc:comfyui", "path": "C:/m/loras/a.safetensors", "name": "a.safetensors",
                    "kind": "lora", "size_bytes": 100, "modified_ns": 1}],
    })

    # ComfyUI models are rejected cleanly
    bad = client.post("/api/benchmarks", headers=auth, json={"device": "pc:comfyui", "path": "C:/m/loras/a.safetensors"})
    assert bad.status_code == 409

    # Queuing an Ollama benchmark returns 202 and deduplicates while active
    r1 = client.post("/api/benchmarks", headers=auth, json={"device": "pc:ollama", "path": "ollama://qwen3:8b"})
    r2 = client.post("/api/benchmarks", headers=auth, json={"device": "pc:ollama", "path": "ollama://qwen3:8b"})
    assert r1.status_code == 202 and r1.json()["id"] == r2.json()["id"]
    job_id = r1.json()["id"]

    claimed = client.get("/api/benchmarks/next", params={"agent": "pc"}, headers=auth).json()["job"]
    assert claimed["id"] == job_id and claimed["runtime"] == "ollama"

    done = client.post(f"/api/benchmarks/{job_id}/result", headers=auth, json={
        "agent": "pc", "tokens_per_sec": 48.5, "ttft_ms": 140.0,
        "prompt_tokens_per_sec": 310.0, "output_tokens": 96, "duration_ms": 2100,
    })
    assert done.status_code == 200 and done.json()["state"] == "done"

    history = client.get("/api/benchmarks", params={"device": "pc:ollama", "path": "ollama://qwen3:8b"}, headers=auth).json()["benchmarks"]
    assert len(history) == 1 and history[0]["tokens_per_sec"] == 48.5 and history[0]["ttft_ms"] == 140.0


def test_benchmark_worker_ollama_and_openai():
    posted = []

    class OllamaSession:
        def get(self, *a, **kw):
            return FakeResponse(body={"job": {"id": "b1", "runtime": "ollama", "model_name": "qwen3:8b", "prompt": "hi"}})

        def post(self, url, json=None, **kw):
            if url.endswith("/result"):
                posted.append(json)
                return FakeResponse(body={"ok": True})
            return FakeResponse(body={
                "eval_count": 100, "eval_duration": 2_000_000_000,
                "prompt_eval_count": 20, "prompt_eval_duration": 100_000_000, "load_duration": 50_000_000,
            })

    assert benchmark_worker.process_one(OllamaSession(), "http://s", "tok", "pc", {"ollama": "http://127.0.0.1:11434"}) is True
    assert posted[0]["tokens_per_sec"] == 50.0 and posted[0]["ttft_ms"] == 150.0 and posted[0]["prompt_tokens_per_sec"] == 200.0

    class OpenAISession:
        def post(self, url, **kw):
            return FakeResponse(lines=[
                'data: {"choices":[{"delta":{"content":"Hello"}}]}',
                'data: {"choices":[{"delta":{"content":" world"}}],"usage":{"completion_tokens":42}}',
                'data: [DONE]',
            ])

    res = benchmark_worker.benchmark_openai(OpenAISession(), "http://127.0.0.1:8080", "m", "hi")
    assert res["output_tokens"] == 42 and res["tokens_per_sec"] > 0 and res["ttft_ms"] >= 0


def test_agent_token_can_run_benchmarks_with_a_separate_dashboard_token(tmp_path, monkeypatch):
    from backend.app import main
    monkeypatch.setattr(main, "DB", tmp_path / "roles.sqlite3")
    monkeypatch.setattr(main, "DASHBOARD_TOKEN", "dash")
    client, agent, dash = TestClient(app), {"X-ModelHarbor-Token": "test-token"}, {"X-ModelHarbor-Token": "dash"}
    assert client.post("/api/inventory", headers=agent, json={"device": "pc:ollama", "models": [
        {"device": "pc:ollama", "path": "ollama://m", "name": "m", "kind": "ollama/llm", "size_bytes": 1, "modified_ns": 1}]}).status_code == 200
    made = client.post("/api/benchmarks", headers=dash, json={"device": "pc:ollama", "path": "ollama://m"})
    assert made.status_code == 202
    claimed = client.get("/api/benchmarks/next", params={"agent": "pc"}, headers=agent)
    assert claimed.status_code == 200 and claimed.json()["job"]["id"] == made.json()["id"]
    done = client.post(f"/api/benchmarks/{made.json()['id']}/result", headers=agent, json={"agent": "pc", "tokens_per_sec": 10.0})
    assert done.status_code == 200
    assert client.get("/api/benchmarks/next", params={"agent": "pc"}, headers=dash).status_code == 403


def test_benchmark_asks_each_server_for_the_name_it_knows():
    asked = []

    class Session:
        def post(self, url, json=None, **kw):
            asked.append(json["model"])
            return FakeResponse(lines=['data: {"choices":[{"delta":{"content":"Hi"}}]}', "data: [DONE]"])

    urls = {r: "http://127.0.0.1:1" for r in ("llamacpp", "llamaserver", "lmstudio")}
    for job in ({"runtime": "llamacpp", "model_name": "Qwen3-8B.Q8_0.gguf", "path": "/models/Qwen3-8B.Q8_0.gguf"},
                {"runtime": "lmstudio", "model_name": "Qwen3 8B", "path": "lmstudio://qwen/qwen3-8b"},
                {"runtime": "llamaserver", "model_name": "org/repo:Q4_K_M", "path": "llamaserver://org/repo:Q4_K_M"}):
        benchmark_worker.run_benchmark(Session(), job, urls)
    assert asked == ["Qwen3-8B.Q8_0", "qwen/qwen3-8b", "org/repo:Q4_K_M"]


def test_benchmark_loads_lemonade_first_and_reports_failures():
    calls = []
    class Session:
        lines = ['data: {"choices":[{"delta":{"content":"Hi"}}]}', "data: [DONE]"]
        def get(self, url, **kw):
            return FakeResponse(body={"all_models_loaded": []})
        def post(self, url, **kw):
            calls.append(url)
            return FakeResponse(body={}) if url.endswith("/load") else FakeResponse(lines=self.lines)
    job, session = {"runtime": "lemonade", "model_name": "m"}, Session()
    assert benchmark_worker.run_benchmark(session, job, {"lemonade": "http://l"})["output_tokens"] == 1
    assert calls == ["http://l/api/v1/load", "http://l/v1/chat/completions"]
    for lines, reason in ((['data: {"error":{"message":"out of memory"}}'], "out of memory"), (["data: [DONE]"], "no text")):
        session.lines = lines
        with pytest.raises(ValueError, match=reason):
            benchmark_worker.run_benchmark(session, job, {"lemonade": "http://l"})
