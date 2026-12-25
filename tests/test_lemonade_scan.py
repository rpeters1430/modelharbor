import hashlib
import pytest
from agent.lemonade_scan import _build_runtime_meta, collect, delete, system_info

class FakeResponse:
    status_code = 200
    def raise_for_status(self):
        pass
    def json(self):
        return {"object": "list", "data": [
            {"id": "user.o-r-model-Q8_0", "recipe": "llamacpp", "size": 4.5, "downloaded": True,
             "checkpoint": "o/r:model-Q8_0.gguf", "checkpoints": {"main": "o/r:model-Q8_0.gguf"}, "update_available": True},
            {"id": "Qwen3-0.6B-GGUF", "recipe": "llamacpp", "size": 0.38, "downloaded": False},
            {"id": "fireworks.kimi", "recipe": "cloud"}]}

class FakeSession:
    def get(self, url, headers, timeout):
        assert url == "http://localhost:13305/api/v1/models"
        assert headers == {"Authorization": "Bearer secret"}
        return FakeResponse()

def test_collect_lists_only_downloaded_local_models(monkeypatch):
    monkeypatch.setenv("LEMONADE_API_KEY", "secret")
    assert collect(FakeSession(), "http://localhost:13305/", "pc:lemonade") == [{
        "device": "pc:lemonade", "path": "lemonade://user.o-r-model-Q8_0", "name": "user.o-r-model-Q8_0",
        "kind": "lemonade/llamacpp", "size_bytes": int(4.5 * 2**30), "modified_ns": 0, "sha256": None,
        "checkpoint": "o/r:model-Q8_0.gguf", "update_available": True,
        "file_id": "ckpt:" + hashlib.sha256(b"o/r:model-q8_0.gguf").hexdigest()[:40]}]


SYSTEM_INFO = {  # shape of a real Lemonade 10 response
    "Physical Memory": "128.00 GB",
    "devices": {"amd_gpu": [{"available": True, "integrated": True, "name": "AMD Radeon(TM) Graphics", "vram_gb": 0.5},
                            {"available": True, "integrated": False, "name": "AMD Radeon RX 9070 XT", "vram_gb": 17179869183.999023}],
                "nvidia_gpu": [{"available": False, "name": ""}]},
    "model_storage": {"free_bytes": 584570695680}}

class InfoSession:
    def get(self, url, headers, timeout):
        assert url == "http://192.168.8.143:13305/api/v1/system-info"
        response = FakeResponse()
        response.json = lambda: SYSTEM_INFO
        return response

def test_system_info_reports_the_lemonade_pcs_discrete_gpu():
    assert system_info(InfoSession(), "http://192.168.8.143:13305") == {
        "host": "192.168.8.143", "ram_bytes": 128 * 2**30, "free_bytes": 584570695680,
        "gpu": "AMD Radeon RX 9070 XT", "vendor": "amd", "vram_bytes": 16 * 2**30}


def test_runtime_meta_reports_limits_and_only_offers_settings_that_exist():
    llm = {"max_context_window": 262144, "recipe_options": {"ctx_size": -1}}
    meta = _build_runtime_meta(llm, "m", "llamacpp", {"m": {"ctx_size": 42080}})
    assert (meta["context_length"], meta["max_context_length"], meta["config_editable"]) == (42080, 262144, True)
    assert _build_runtime_meta({}, "w", "whispercpp", {})["config_editable"] is False


class DeleteSession:
    def __init__(self, checkpoint="o/r:m.gguf", reply=None):
        self.checkpoint, self.reply, self.posts = checkpoint, reply or {"status": "success"}, []
    def get(self, url, headers, timeout):
        response = FakeResponse()
        response.json = lambda: {"data": [{"id": "o-r-m", "downloaded": True, "checkpoints": {"main": self.checkpoint}}]}
        return response
    def post(self, url, json, headers, timeout):
        self.posts.append((url, json))
        response = FakeResponse()
        response.json = lambda: self.reply
        return response

def test_delete_only_removes_the_inventoried_download():
    meta = {"model_name": "o-r-m", "checkpoint": "o/r:m.gguf"}
    session = DeleteSession()
    delete(session, "http://x/", meta)
    assert session.posts == [("http://x/api/v1/delete", {"model_name": "o-r-m"})]
    changed, local = DeleteSession("o/r:other.gguf"), DeleteSession("C:\\AI\\m.gguf")
    with pytest.raises(ValueError, match="changed since"):
        delete(changed, "http://x", meta)
    with pytest.raises(ValueError, match="folder of yours"):
        delete(local, "http://x", {"model_name": "o-r-m", "checkpoint": "C:\\AI\\m.gguf"})
    assert changed.posts == local.posts == []
    with pytest.raises(ValueError, match="in use"):
        delete(DeleteSession(reply={"status": "error", "message": "in use"}), "http://x", meta)
    gone = DeleteSession()
    delete(gone, "http://x", {"model_name": "other", "checkpoint": "o/r:m.gguf"})  # already gone: nothing to do
    assert gone.posts == []


def test_server_queues_lemonade_deletes_and_checks_settings(tmp_path):
    import sqlite3
    from fastapi import HTTPException
    from backend.app import deletes, llm_config
    db = sqlite3.connect(tmp_path / "t.sqlite3")
    db.execute("CREATE TABLE models (device TEXT, path TEXT, name TEXT, kind TEXT, sha256 TEXT, file_id TEXT, checkpoint TEXT, runtime_meta TEXT)")
    db.execute("CREATE TABLE agent_status (device TEXT PRIMARY KEY, phase TEXT, scan_requested_at INTEGER)")
    deletes.ensure_tables(db)
    llm_config.ensure_tables(db)
    for name, recipe, checkpoint in (("m", "llamacpp", "o/r:m.gguf"), ("mine", "llamacpp", "C:\\AI\\mine.gguf"),
                                     ("speech", "whispercpp", "o/w:w.bin")):
        db.execute("INSERT INTO models VALUES ('pc:lemonade',?,?,?,NULL,NULL,?,?)", ("lemonade://" + name, name, "lemonade/" + recipe,
                   checkpoint, '{"config_editable":%s}' % ("true" if recipe == "llamacpp" else "false")))
    job = deletes.request(db, "pc:lemonade", "lemonade://m")
    assert deletes.request(db, "pc:lemonade", "lemonade://m")["id"] == job["id"]  # no duplicate
    with pytest.raises(HTTPException, match="folder on the PC"):
        deletes.request(db, "pc:lemonade", "lemonade://mine")
    claimed = deletes.claim(db, "pc")
    assert (claimed["device"], claimed["runtime_meta"]) == ("pc:lemonade", {"model_name": "m", "checkpoint": "o/r:m.gguf"})
    assert deletes.finish(db, job["id"], "pc", None)["state"] == "done"
    assert db.execute("SELECT COUNT(*) FROM models WHERE name='m'").fetchone()[0] == 0
    with pytest.raises(HTTPException, match="no context length"):
        llm_config.create(db, "pc:lemonade", "lemonade://speech", context_length=4096)


def test_vision_status_follows_the_file_and_not_the_label():
    vision = lambda **item: _build_runtime_meta(item, "m", "llamacpp", {})["vision"]
    files = {"main": "o/r:m.gguf", "mmproj": "o/r:mmproj-f16.gguf"}
    status = lambda present: [{"type": "main", "present": True}, {"type": "mmproj", "present": present}]
    assert vision(checkpoints=files, checkpoint_status=status(True)) == {"state": "ready", "file": "mmproj-f16.gguf"}
    assert vision(checkpoints=files, checkpoint_status=status(False))["state"] == "missing"
    assert vision(labels=["vision"], checkpoints={"main": "o/r:m.gguf"}) == {"state": "missing", "file": None}
    assert vision(labels=["chat"]) is None


def test_only_a_model_with_an_update_is_marked_as_updatable(tmp_path):
    import os, subprocess, sys
    # A fresh process: the app reads its database path when it is imported.
    code = """
from fastapi.testclient import TestClient
from backend.app.main import app
h = {"X-ModelHarbor-Token": "t"}
model = lambda name, update: {"device": "pc:lemonade", "name": name, "path": "lemonade://" + name, "kind": "lemonade/llamacpp", "size_bytes": 1,
                              "modified_ns": 0, "checkpoint": "o/r:" + name + ".gguf", "update_available": update}
with TestClient(app) as client:
    r = client.post("/api/inventory", headers=h, json={"device": "pc:lemonade", "models": [model("old", True), model("new", False)]})
    assert r.status_code == 200, r.text
    found = {m["name"]: bool(m.get("update")) for m in client.get("/api/models", headers=h).json()}
assert found == {"old": True, "new": False}, found
"""
    env = {**os.environ, "MODELHARBOR_DB": str(tmp_path / "t.sqlite3"), "MODELHARBOR_AGENT_TOKEN": "t", "MODELHARBOR_SOURCE_CHECKS": "0"}
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
