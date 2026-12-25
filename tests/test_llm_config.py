"""Tests for installed LLM context length and thinking mode editing across runtimes."""
import json
import struct
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
import config_worker
import gguf_local
import lemonade_scan
import llamacpp_scan
import llamaswap
import lmstudio_scan
import ollama_scan
from tests.test_api import app  # sets the test token before main is imported
from backend.app import main


def _gguf_bytes(entries):
    """Build a minimal valid GGUF v3 header from [(key, kind, value), ...]."""
    out = bytearray(b"GGUF")
    out += struct.pack("<IQQ", 3, 0, len(entries))
    for key, kind, val in entries:
        kb = key.encode("utf-8")
        out += struct.pack("<Q", len(kb)) + kb + struct.pack("<I", kind)
        if kind == 4:  # uint32
            out += struct.pack("<I", val)
        elif kind == 8:  # string
            vb = val.encode("utf-8")
            out += struct.pack("<Q", len(vb)) + vb
        elif kind == 9:  # array of strings: val = (item_kind, list)
            item_kind, items = val
            out += struct.pack("<IQ", item_kind, len(items))
            for item in items:
                if item_kind == 8:
                    ib = item.encode("utf-8")
                    out += struct.pack("<Q", len(ib)) + ib
                elif item_kind == 4:
                    out += struct.pack("<I", item)
    return bytes(out)


def test_gguf_local_reads_context_and_thinking_past_token_array(tmp_path):
    thinking_gguf = tmp_path / "qwen3-8b.gguf"
    thinking_gguf.write_bytes(_gguf_bytes([
        ("general.architecture", 8, "qwen3"),
        ("qwen3.context_length", 4, 40960),
        ("tokenizer.ggml.tokens", 9, (8, ["tok" + str(i) for i in range(500)])),
        ("tokenizer.chat_template", 8, "{% if enable_thinking %}<think>{% endif %}"),
    ]))
    meta = gguf_local.read_local_gguf(thinking_gguf)
    assert meta == {"architecture": "qwen3", "max_context_length": 40960, "thinking_supported": True}

    plain_gguf = tmp_path / "llama3.gguf"
    plain_gguf.write_bytes(_gguf_bytes([
        ("general.architecture", 8, "llama"),
        ("llama.context_length", 4, 131072),
        ("tokenizer.chat_template", 8, "{{ messages[0].content }}"),
    ]))
    assert gguf_local.read_local_gguf(plain_gguf) == {
        "architecture": "llama", "max_context_length": 131072, "thinking_supported": False
    }

    dummy = tmp_path / "dummy.gguf"
    dummy.write_bytes(b"not a gguf")
    assert gguf_local.read_local_gguf(dummy) == {}


def test_llamaswap_parse_and_apply_args():
    parsed = llamaswap.parse_llama_args("llama-server --port ${PORT} -m /m/a.gguf -c 32768 --reasoning off --jinja")
    assert parsed == {"context_length": 32768, "thinking": "off"}

    assert llamaswap.parse_llama_args(["--ctx-size=65536", "--reasoning-budget", "0"]) == {
        "context_length": 65536, "thinking": "off"
    }
    assert llamaswap.parse_llama_args(["--chat-template-kwargs", '{"enable_thinking": true}']) == {
        "context_length": None, "thinking": "on"
    }

    updated = llamaswap.apply_llama_args(
        ["llama-server", "--port", "${PORT}", "-m", "/m/a.gguf", "-dev", "Vulkan0",
         "-c", "32768", "--reasoning-budget", "0", "--chat-template-kwargs", '{"enable_thinking":false,"foo":1}', "--jinja"],
        context_length=65536,
        thinking="on",
    )
    assert "-dev" in updated and "Vulkan0" in updated and "--jinja" in updated
    assert updated[updated.index("-c") + 1] == "65536"
    assert updated[updated.index("--reasoning") + 1] == "on"
    assert "--reasoning-budget" not in updated
    kw_idx = updated.index("--chat-template-kwargs")
    assert json.loads(updated[kw_idx + 1]) == {"foo": 1}

    # Setting thinking to auto removes explicit --reasoning flag cleanly.
    auto_tokens = llamaswap.apply_llama_args(updated, thinking="auto")
    assert "--reasoning" not in auto_tokens


def test_llamaswap_update_model_config_edits_yaml_and_survives_sync(tmp_path):
    models_dir, config_dir = tmp_path / "models", tmp_path / "swap"
    models_dir.mkdir()
    (models_dir / "qwen3.gguf").write_bytes(_gguf_bytes([
        ("general.architecture", 8, "qwen3"),
        ("qwen3.context_length", 4, 65536),
        ("tokenizer.chat_template", 8, "<think>"),
    ]))
    llamaswap.sync(models_dir, config_dir)

    result = llamaswap.update_model_config(models_dir, config_dir, "qwen3", context_length=16384, thinking="off")
    assert result == {"context_length": 16384, "thinking": "off"}
    text = (config_dir / "qwen3.yaml").read_text()
    assert not llamaswap._untouched(text)
    assert "-c 16384" in text and "--reasoning off" in text

    # A subsequent sync must NOT overwrite our dashboard edit.
    llamaswap.sync(models_dir, config_dir)
    assert (config_dir / "qwen3.yaml").read_text() == text

    # Scan picks up both GGUF metadata and llama-swap settings.
    [rec] = llamacpp_scan.scan(models_dir, "pc:llamacpp", config_dir=config_dir)
    meta = rec["runtime_meta"]
    assert meta["max_context_length"] == 65536
    assert meta["context_length"] == 16384
    assert meta["thinking"] == "off"
    assert meta["thinking_supported"] is True
    assert meta["config_editable"] is True
    assert meta["thinking_editable"] is True


def test_llamaswap_update_handles_block_scalar_yaml(tmp_path):
    models_dir, config_dir = tmp_path / "models", tmp_path / "swap"
    models_dir.mkdir()
    config_dir.mkdir()
    (config_dir / "custom.yaml").write_text(
        'models:\n  "custom":\n    cmd: |\n      llama-server --port ${PORT}\n      -m /m/custom.gguf\n      -c 8192\n    ttl: 300\n'
    )
    res = llamaswap.update_model_config(models_dir, config_dir, "custom", context_length=32768, thinking="on")
    assert res == {"context_length": 32768, "thinking": "on"}
    updated = (config_dir / "custom.yaml").read_text()
    assert "ttl: 300" in updated and "-c 32768" in updated and "--reasoning on" in updated


def test_ollama_collect_with_meta_and_update_context():
    class FakeResp:
        def __init__(self, body, status=200):
            self._body, self.status_code = body, status
        def raise_for_status(self):
            if self.status_code >= 400:
                raise OSError(self.status_code)
        def json(self):
            return self._body

    class FakeOllama:
        def __init__(self):
            self.posts = []
        def get(self, url, timeout=20):
            if url.endswith("/api/tags"):
                return FakeResp({"models": [{"name": "qwen3:8b", "size": 5000, "digest": "a" * 64, "details": {"family": "qwen3"}}]})
            if url.endswith("/api/ps"):
                return FakeResp({"models": [{"name": "qwen3:8b", "context_length": 8192}]})
            raise AssertionError(url)
        def post(self, url, json=None, timeout=20):
            self.posts.append((url, json))
            if url.endswith("/api/show"):
                return FakeResp({
                    "capabilities": ["completion", "tools", "thinking"],
                    "parameters": 'num_ctx 8192\ntemperature 0.6\nstop "<|im_end|>"\nstop "<|endoftext|>"',
                    "model_info": {"qwen3.context_length": 40960},
                })
            if url.endswith("/api/create"):
                return FakeResp({"status": "success"})
            if url.endswith("/api/generate"):
                return FakeResp({"done": True})
            raise AssertionError(url)

    sess = FakeOllama()
    [rec] = ollama_scan.collect(sess, "http://127.0.0.1:11434", "pc:ollama", include_meta=True)
    meta = rec["runtime_meta"]
    assert meta["context_length"] == 8192
    assert meta["max_context_length"] == 40960
    assert meta["thinking_supported"] is True
    assert meta["loaded"] is True
    assert meta["config_editable"] is True
    assert meta["thinking_editable"] is False

    res = ollama_scan.update_context(sess, "http://127.0.0.1:11434", "qwen3:8b", 32768)
    assert res == {"context_length": 32768}
    create_calls = [p for u, p in sess.posts if u.endswith("/api/create")]
    assert len(create_calls) == 1
    assert create_calls[0]["parameters"]["num_ctx"] == 32768
    assert create_calls[0]["parameters"]["temperature"] == 0.6
    assert create_calls[0]["parameters"]["stop"] == ["<|im_end|>", "<|endoftext|>"]
    # Because qwen3:8b was loaded in /api/ps, it was unloaded (keep_alive=0) and reloaded.
    gen_calls = [p for u, p in sess.posts if u.endswith("/api/generate")]
    assert [g["keep_alive"] for g in gen_calls] == [0, "5m"]


def test_lemonade_collect_with_meta_and_update_config():
    class FakeResp:
        def __init__(self, body, status=200):
            self._body, self.status_code = body, status
        def raise_for_status(self):
            if self.status_code >= 400:
                raise OSError(self.status_code)
        def json(self):
            return self._body

    class FakeLemonade:
        def __init__(self):
            self.posts = []
        def get(self, url, headers=None, timeout=20):
            if url.endswith("/api/v1/models"):
                return FakeResp({"data": [{
                    "id": "user.Qwen3-8B",
                    "recipe": "llamacpp",
                    "size": 5.0,
                    "downloaded": True,
                    "labels": ["reasoning", "coding"],
                    "recipe_options": {"ctx_size": 16384, "llamacpp_args": "--temp 0.6 --reasoning on"},
                }]})
            if url.endswith("/api/v1/health"):
                return FakeResp({"all_models_loaded": [{"model_name": "user.Qwen3-8B"}]})
            raise AssertionError(url)
        def post(self, url, json=None, headers=None, timeout=20):
            self.posts.append((url, json))
            return FakeResp({"status": "ok"})

    sess = FakeLemonade()
    [rec] = lemonade_scan.collect(sess, "http://127.0.0.1:13305", "pc:lemonade", include_meta=True)
    meta = rec["runtime_meta"]
    assert meta["context_length"] == 16384
    assert meta["thinking"] == "on"
    assert meta["thinking_supported"] is True
    assert meta["thinking_editable"] is True
    assert meta["loaded"] is True

    res = lemonade_scan.update_config(sess, "http://127.0.0.1:13305", "user.Qwen3-8B", context_length=32768, thinking="off")
    assert res == {"context_length": 32768, "thinking": "off"}
    # Saved by merging, then unloaded and loaded with the saved values.
    assert sess.posts == [
        ("http://127.0.0.1:13305/api/v1/models/user.Qwen3-8B/options",
         {"ctx_size": 32768, "llamacpp_args": "--temp 0.6 --reasoning off"}),
        ("http://127.0.0.1:13305/api/v1/unload", {"model_name": "user.Qwen3-8B"}),
        ("http://127.0.0.1:13305/api/v1/load", {"model_name": "user.Qwen3-8B"})]

    # A context change alone never touches the user's own arguments, also on a Lemonade without the options route.
    class Older(FakeLemonade):
        def post(self, url, json=None, headers=None, timeout=20):
            super().post(url, json)
            return FakeResp({"error": "no route"}, 404) if url.endswith("/options") else FakeResp({"status": "ok"})
    older = Older()
    lemonade_scan.update_config(older, "http://127.0.0.1:13305", "user.Qwen3-8B", context_length=4096)
    assert older.posts[0][1] == {"ctx_size": 4096}
    assert older.posts[-1][1] == {"model_name": "user.Qwen3-8B", "ctx_size": 4096, "save_options": True,
                                  "llamacpp_args": "--temp 0.6 --reasoning on"}

    # Saved options that can't be read stop the change instead of being overwritten.
    class Broken(FakeLemonade):
        def get(self, url, headers=None, timeout=20):
            return FakeResp({}, 500)
    broken = Broken()
    with pytest.raises(OSError):
        lemonade_scan.update_config(broken, "http://127.0.0.1:13305", "user.Qwen3-8B", context_length=4096)
    assert broken.posts == []


def test_lmstudio_update_context_unloads_and_reloads():
    class FakeResp:
        def __init__(self, body, status=200):
            self._body, self.status_code = body, status
        def raise_for_status(self):
            if self.status_code >= 400:
                raise OSError(self.status_code)
        def json(self):
            return self._body

    class FakeLMS:
        def __init__(self):
            self.posts = []
        def get(self, url, headers=None, timeout=20):
            return FakeResp({"models": [{
                "key": "qwen/qwen3-8b",
                "type": "llm",
                "max_context_length": 32768,
                "capabilities": {"reasoning": True},
                "loaded_instances": [{"id": "inst-1", "config": {"context_length": 8192}}],
            }]})
        def post(self, url, json=None, headers=None, timeout=20):
            self.posts.append((url, json))
            return FakeResp({"status": "ok"})

    sess = FakeLMS()
    [rec] = lmstudio_scan.collect(sess, "http://127.0.0.1:1234", "pc:lmstudio")
    assert rec["runtime_meta"]["context_length"] == 8192
    assert rec["runtime_meta"]["thinking_supported"] is True
    assert rec["runtime_meta"]["config_editable"] is True

    res = lmstudio_scan.update_context(sess, "http://127.0.0.1:1234", "qwen/qwen3-8b", 16384)
    assert res == {"context_length": 16384}
    assert sess.posts[0][0].endswith("/api/v1/models/unload")
    assert sess.posts[0][1] == {"instance_id": "inst-1"}
    assert sess.posts[1][0].endswith("/api/v1/models/load")
    assert sess.posts[1][1] == {"model": "qwen/qwen3-8b", "context_length": 16384}


def test_model_config_api_lifecycle_validation_and_roles(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DB", tmp_path / "cfg.sqlite3")
    monkeypatch.setattr(main, "TOKEN", "agent-tok")
    monkeypatch.setattr(main, "DASHBOARD_TOKEN", "dash-tok")
    monkeypatch.setattr(main, "VIEWER_TOKEN", "view-tok")
    client = TestClient(app)
    agent_h = {"X-ModelHarbor-Token": "agent-tok"}
    dash_h = {"X-ModelHarbor-Token": "dash-tok"}
    view_h = {"X-ModelHarbor-Token": "view-tok"}

    client.post("/api/inventory", headers=agent_h, json={
        "device": "pc:llamacpp",
        "models": [{
            "device": "pc:llamacpp", "path": "/m/qwen3.gguf", "name": "qwen3.gguf",
            "kind": "llamacpp/gguf", "size_bytes": 100, "modified_ns": 0,
            "runtime_meta": {
                "runtime": "llamacpp", "model_id": "qwen3", "status": "loaded",
                "context_length": 32768, "max_context_length": 65536,
                "thinking": "auto", "thinking_supported": True,
                "config_editable": True, "thinking_editable": True,
            },
        }, {
            "device": "pc:llamacpp", "path": "/m/plain.gguf", "name": "plain.gguf",
            "kind": "llamacpp/gguf", "size_bytes": 100, "modified_ns": 0,
            "runtime_meta": {
                "runtime": "llamacpp", "model_id": "plain", "status": "unloaded",
                "context_length": 8192, "max_context_length": 32768,
                "thinking": "auto", "thinking_supported": False,
                "config_editable": True, "thinking_editable": False,
            },
        }],
    })
    client.post("/api/inventory", headers=agent_h, json={
        "device": "pc:ollama",
        "models": [{
            "device": "pc:ollama", "path": "ollama://qwen3:8b", "name": "qwen3:8b",
            "kind": "ollama/qwen3", "size_bytes": 100, "modified_ns": 0,
            "runtime_meta": {"runtime": "ollama", "max_context_length": 40960, "thinking_supported": True,
                             "config_editable": True, "thinking_editable": False},
        }],
    })
    client.post("/api/agents/heartbeat", headers=agent_h, json={
        "device": "pc", "comfyui_count": 0, "ollama_count": 1, "llamacpp_count": 2,
    })

    # Viewer cannot queue settings updates; dashboard can.
    assert client.post("/api/model-config", headers=view_h, json={
        "device": "pc:llamacpp", "path": "/m/qwen3.gguf", "context_length": 16384,
    }).status_code == 403

    # Validation checks: empty update, over max_context_length, thinking on unsupported model/runtime.
    assert client.post("/api/model-config", headers=dash_h, json={
        "device": "pc:llamacpp", "path": "/m/qwen3.gguf",
    }).status_code == 422
    assert client.post("/api/model-config", headers=dash_h, json={
        "device": "pc:llamacpp", "path": "/m/qwen3.gguf", "context_length": 131072,
    }).status_code == 422
    assert client.post("/api/model-config", headers=dash_h, json={
        "device": "pc:llamacpp", "path": "/m/plain.gguf", "thinking": "off",
    }).status_code == 422
    assert client.post("/api/model-config", headers=dash_h, json={
        "device": "pc:ollama", "path": "ollama://qwen3:8b", "thinking": "off",
    }).status_code == 422

    # Queue valid job + deduplication + conflict on different target values.
    res = client.post("/api/model-config", headers=dash_h, json={
        "device": "pc:llamacpp", "path": "/m/qwen3.gguf", "context_length": 16384, "thinking": "off",
    })
    assert res.status_code == 202
    job = res.json()
    assert job["state"] == "queued" and job["context_length"] == 16384 and job["thinking"] == "off"
    assert client.post("/api/model-config", headers=dash_h, json={
        "device": "pc:llamacpp", "path": "/m/qwen3.gguf", "context_length": 16384, "thinking": "off",
    }).json()["id"] == job["id"]
    assert client.post("/api/model-config", headers=dash_h, json={
        "device": "pc:llamacpp", "path": "/m/qwen3.gguf", "context_length": 8192,
    }).status_code == 409

    # Dashboard token cannot claim agent routes; agent token can.
    assert client.get("/api/model-config/next", headers=dash_h, params={"agent": "pc"}).status_code == 403
    claimed = client.get("/api/model-config/next", headers=agent_h, params={"agent": "pc"}).json()["job"]
    assert claimed["id"] == job["id"] and claimed["runtime_meta"]["model_id"] == "qwen3"

    # Agent posts result -> backend immediately patches inventory runtime_meta and requests scan.
    done = client.post(f"/api/model-config/{job['id']}/result", headers=agent_h, json={
        "agent": "pc", "error": None, "applied_context_length": 16384, "applied_thinking": "off",
    })
    assert done.status_code == 200 and done.json()["state"] == "done"

    listed = client.get("/api/models", headers=dash_h).json()
    qwen = next(m for m in listed if m["path"] == "/m/qwen3.gguf")
    assert qwen["runtime_meta"]["context_length"] == 16384
    assert qwen["runtime_meta"]["thinking"] == "off"
    assert client.get("/api/agents/pc/scan-request", headers=agent_h).json()["scan"] is True


def test_config_worker_applies_llamacpp_and_reloads_only_when_loaded(tmp_path):
    models_dir, config_dir = tmp_path / "models", tmp_path / "swap"
    models_dir.mkdir()
    (models_dir / "qwen3.gguf").write_bytes(b"x")
    llamaswap.sync(models_dir, config_dir)

    class FakeResp:
        def __init__(self, body, status=200):
            self._body, self.status_code = body, status
        def raise_for_status(self):
            if self.status_code >= 400:
                raise OSError(self.status_code)
        def json(self):
            return self._body

    class WorkerSession:
        def __init__(self, job, loaded):
            self.job, self.loaded = job, loaded
            self.calls, self.result = [], None
        def get(self, url, **kwargs):
            self.calls.append(("GET", url))
            if url.endswith("/api/model-config/next"):
                job, self.job = self.job, None
                return FakeResp({"job": job})
            if url.endswith("/running"):
                return FakeResp({"running": [{"model": "qwen3", "state": "ready"}] if self.loaded else []})
            return FakeResp({})
        def post(self, url, json=None, **kwargs):
            self.calls.append(("POST", url))
            if "/api/model-config/" in url and url.endswith("/result"):
                self.result = json
            return FakeResp({"msg": "ok"})

    cfg = {
        "llamacpp_models_dir": str(models_dir),
        "llamaswap_config_dir": str(config_dir),
        "llamacpp_url": "http://127.0.0.1:9292",
    }
    job = {
        "id": "j1", "runtime": "llamacpp", "model_name": "qwen3.gguf", "path": str(models_dir / "qwen3.gguf"),
        "context_length": 16384, "thinking": "off", "runtime_meta": {"model_id": "qwen3"},
    }
    sleeps = []
    sess = WorkerSession(job, loaded=True)
    assert config_worker.process_one(sess, "http://nas", "tok", "pc", cfg, sleep=sleeps.append) is True
    assert sess.result == {"agent": "pc", "error": None, "applied_context_length": 16384, "applied_thinking": "off"}
    assert ("POST", "http://127.0.0.1:9292/api/models/unload/qwen3") in sess.calls
    assert ("GET", "http://127.0.0.1:9292/upstream/qwen3/health") in sess.calls
    assert sleeps == [1.5]

    # When unloaded, updates YAML without loading the model into VRAM.
    job2 = {**job, "id": "j2", "context_length": 32768, "thinking": "on"}
    sess2 = WorkerSession(job2, loaded=False)
    assert config_worker.process_one(sess2, "http://nas", "tok", "pc", cfg, sleep=sleeps.append) is True
    assert sess2.result == {"agent": "pc", "error": None, "applied_context_length": 32768, "applied_thinking": "on"}
    assert not any("/upstream/" in u for _, u in sess2.calls)
