"""Regression tests for fixes from the December 2026 bug-hunting pass."""
import json
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
import download_worker
from agent.hash_cache import fill_hashes, load
from backend.app import benchmarks, llm_config
from backend.app.hf_repository import list_model_files


@pytest.fixture
def db():
    connection = sqlite3.connect(":memory:")
    connection.execute("""CREATE TABLE models (device TEXT, path TEXT, name TEXT, kind TEXT, size_bytes INTEGER,
        modified_ns INTEGER, runtime_meta TEXT, PRIMARY KEY(device,path))""")
    connection.execute("CREATE TABLE agent_status (device TEXT PRIMARY KEY, phase TEXT, scan_requested_at INTEGER)")
    benchmarks.ensure_tables(connection)
    llm_config.ensure_tables(connection)
    yield connection
    connection.close()


def test_benchmark_history_filters_by_device_alone_and_blank_prompts_use_the_default(db):
    for device in ("pc:ollama", "laptop:ollama"):
        db.execute("INSERT INTO models VALUES (?,'ollama://m','m','ollama/llm',1,1,NULL)", (device,))
    job = benchmarks.create(db, "pc:ollama", "ollama://m", prompt="   ")
    benchmarks.create(db, "laptop:ollama", "ollama://m")
    assert job["prompt"] == benchmarks.DEFAULT_PROMPT
    assert [b["device"] for b in benchmarks.list_benchmarks(db, "pc:ollama")] == ["pc:ollama"]
    assert len(benchmarks.list_benchmarks(db)) == 2


def test_config_history_filters_by_device_alone(db):
    for device in ("pc:ollama", "laptop:ollama"):
        db.execute("INSERT INTO models VALUES (?,'ollama://m','m','ollama/llm',1,1,NULL)", (device,))
        llm_config.create(db, device, "ollama://m", context_length=8192)
    assert [j["device"] for j in llm_config.recent(db, "laptop:ollama")] == ["laptop:ollama"]


def test_lmstudio_context_change_updates_every_loaded_instance(db):
    meta = {"loaded_instances": [{"id": "a", "context_length": 4096}, {"id": "b", "context_length": 4096}]}
    db.execute("INSERT INTO models VALUES ('pc:lmstudio','lmstudio://m','m','lmstudio/llm',1,1,?)", (json.dumps(meta),))
    job = llm_config.create(db, "pc:lmstudio", "lmstudio://m", context_length=8192)
    llm_config.claim(db, "pc")
    llm_config.finish(db, job["id"], "pc")
    stored = json.loads(db.execute("SELECT runtime_meta FROM models").fetchone()[0])
    assert [i["context_length"] for i in stored["loaded_instances"]] == [8192, 8192] and stored["loaded"] is True


def test_hugging_face_hashes_are_lowercase(monkeypatch):
    from backend.app import hf_repository
    entry = {"type": "file", "path": "m.safetensors", "size": 3, "lfs": {"oid": "AB" * 32}}
    monkeypatch.setattr(hf_repository, "_json_page", lambda url: ([entry], None))
    hf_repository.clear_cache()
    assert list_model_files("owner/repo")["files"][0]["sha256"] == "ab" * 32


class Body:
    status_code, headers = 200, {"Content-Type": "application/octet-stream"}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def iter_content(self, size):
        yield b"weights"


class Session:
    def get(self, *a, **k):
        return Body()


def test_agent_accepts_an_uppercase_expected_hash(tmp_path):
    import hashlib
    digest = hashlib.sha256(b"weights").hexdigest()
    job = {"file_name": "new.safetensors", "url": "https://huggingface.co/a/b/resolve/main/new.safetensors",
           "expected_sha": digest.upper(), "size_bytes": 7}
    sha, path = download_worker.download_file(Session(), job, [], lambda done: None, directory=tmp_path)
    assert sha == digest and Path(path).read_bytes() == b"weights"


def test_hash_cache_keeps_an_unreachable_folders_hashes_when_not_pruning(tmp_path):
    cache = tmp_path / "hashes.json"
    record = lambda path: {"path": path, "size_bytes": 1, "modified_ns": 1}
    fill_hashes([record("a.ckpt"), record("b.ckpt")], cache, lambda p: "1" * 64)
    fill_hashes([record("a.ckpt")], cache, lambda p: "1" * 64, prune=False)
    assert set(load(cache)) == {"a.ckpt", "b.ckpt"}
    fill_hashes([record("a.ckpt")], cache, lambda p: "1" * 64)
    assert set(load(cache)) == {"a.ckpt"}
