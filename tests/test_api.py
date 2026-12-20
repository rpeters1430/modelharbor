import os
import sqlite3
os.environ["MODELHARBOR_AGENT_TOKEN"] = "test-token"
from fastapi.testclient import TestClient
from backend.app.main import app

def test_health():
    assert TestClient(app).get("/api/health").json() == {"status": "ok"}

def test_unsloth_heartbeat_reports_connection_and_hides_offline_inventory(tmp_path, monkeypatch):
    from backend.app import main
    monkeypatch.setattr(main, "DB", tmp_path / "unsloth.sqlite3")
    client, headers = TestClient(app), {"X-ModelHarbor-Token": "test-token"}
    model = {"device": "pc:unsloth", "path": "unsloth://cached-gguf/a/b", "name": "a/b", "kind": "unsloth/gguf", "size_bytes": 1, "modified_ns": 0}
    assert client.post('/api/inventory', headers=headers, json={'device': model['device'], 'models': [model]}).status_code == 200
    beat = {'device': 'pc', 'comfyui_count': 0, 'unsloth_count': 1, 'unsloth': {'status': 'connected', 'host': 'localhost'}}
    assert client.post('/api/agents/heartbeat', headers=headers, json=beat).status_code == 200
    agent = client.get('/api/agents', headers=headers).json()[0]
    assert agent['unsloth_count'] == 1 and agent['unsloth']['status'] == 'connected'
    assert len(client.get('/api/models', headers=headers).json()) == 1
    client.post('/api/agents/heartbeat', headers=headers, json={**beat, 'unsloth_count': None, 'unsloth': {'status': 'unavailable'}})
    assert client.get('/api/models', headers=headers).json() == []

def test_unsloth_delete_job_uses_inventoried_cache_reference(tmp_path, monkeypatch):
    from backend.app import main
    monkeypatch.setattr(main, 'DB', tmp_path / 'unsloth-delete.sqlite3')
    client, headers = TestClient(app), {'X-ModelHarbor-Token': 'test-token'}
    model = {'device': 'pc:unsloth', 'path': 'unsloth://cached-gguf/a/b', 'name': 'a/b', 'kind': 'unsloth/gguf', 'size_bytes': 1, 'modified_ns': 0,
             'runtime_meta': {'repo_id': 'a/b', 'cache_path': 'ref:abc'}}
    client.post('/api/inventory', headers=headers, json={'device': model['device'], 'models': [model]})
    response = client.post('/api/models/delete', headers=headers, json={'device': model['device'], 'path': model['path']})
    assert response.status_code == 202
    job = client.get('/api/deletes/next?agent=pc', headers=headers).json()['job']
    assert job['device'] == 'pc:unsloth' and job['runtime_meta']['cache_path'] == 'ref:abc'

def test_unsloth_download_queues_selected_repository_file(tmp_path, monkeypatch):
    from backend.app import main
    monkeypatch.setattr(main, 'DB', tmp_path / 'unsloth-download.sqlite3')
    monkeypatch.setattr(main, 'list_model_files', lambda repo: {'files': [{'path': 'model-Q4_K_M.gguf', 'size_bytes': 42}]})
    client, headers = TestClient(app), {'X-ModelHarbor-Token': 'test-token'}
    response = client.post('/api/downloads/new', headers=headers, json={'agent': 'pc', 'provider': 'unsloth', 'repository': 'a/b', 'remote_path': 'model-Q4_K_M.gguf'})
    assert response.status_code == 202
    job = client.get('/api/downloads/next?agent=pc', headers=headers).json()['job']
    assert job['provider'] == 'unsloth' and job['url'] == 'a/b' and job['file_name'] == 'model-Q4_K_M.gguf'

def test_unsloth_download_counts_the_projector_and_accepts_one_alone(tmp_path, monkeypatch):
    from backend.app import main
    monkeypatch.setattr(main, 'DB', tmp_path / 'unsloth-projector.sqlite3')
    files = [{'path': 'model-Q4_K_M.gguf', 'size_bytes': 100, 'sha256': 'a' * 64},
             {'path': 'mmproj-F16.gguf', 'size_bytes': 30, 'sha256': 'b' * 64},
             {'path': 'mmproj-F32.gguf', 'size_bytes': 60, 'sha256': 'c' * 64},
             {'path': 'mmproj-00001-of-00002.gguf', 'size_bytes': 1}]
    monkeypatch.setattr(main, 'list_model_files', lambda repo: {'files': files})
    client, headers = TestClient(app), {'X-ModelHarbor-Token': 'test-token'}
    body = {'agent': 'pc', 'provider': 'unsloth', 'repository': 'a/b'}
    model = client.post('/api/downloads/new', headers=headers, json={**body, 'remote_path': 'model-Q4_K_M.gguf'}).json()
    assert model['size_bytes'] == 130  # Unsloth fetches the F16 projector with the model
    projector = client.post('/api/downloads/new', headers=headers, json={**body, 'remote_path': 'mmproj-F16.gguf'})
    assert projector.status_code == 202
    assert (projector.json()['file_name'], projector.json()['size_bytes']) == ('mmproj-F16.gguf', 30)
    split = client.post('/api/downloads/new', headers=headers, json={**body, 'remote_path': 'mmproj-00001-of-00002.gguf'})
    assert split.status_code == 422

def test_auth_required():
    assert TestClient(app).get("/api/models").status_code == 401

def test_inventory_upgrades_old_database(tmp_path, monkeypatch):
    import sqlite3
    from backend.app import main
    db_path = tmp_path / "old.sqlite3"
    old = sqlite3.connect(db_path)
    old.execute("""CREATE TABLE models (device TEXT NOT NULL, path TEXT NOT NULL, name TEXT NOT NULL,
        kind TEXT NOT NULL, size_bytes INTEGER NOT NULL, modified_ns INTEGER NOT NULL, PRIMARY KEY (device, path))""")
    old.execute("""CREATE TABLE selected_matches (device TEXT NOT NULL, path TEXT NOT NULL, repository TEXT NOT NULL,
        remote_path TEXT NOT NULL, sha256 TEXT NOT NULL, local_size INTEGER NOT NULL,
        local_modified_ns INTEGER NOT NULL, selected_at INTEGER NOT NULL, PRIMARY KEY(device,path))""")
    old.commit(); old.close()
    monkeypatch.setattr(main, "DB", db_path)
    client, headers = TestClient(app), {"X-ModelHarbor-Token": "test-token"}
    model = {"device": "pc:comfyui", "path": "C:/m/a.safetensors", "name": "a.safetensors", "kind": "lora",
             "size_bytes": 5, "modified_ns": 1, "file_id": "1:2", "sha256": "a" * 64}
    assert client.post("/api/inventory", json={"device": "pc:comfyui", "models": [model]}, headers=headers).status_code == 200
    bad = {**model, "sha256": "not-a-hash"}
    assert client.post("/api/inventory", json={"device": "pc:comfyui", "models": [bad]}, headers=headers).status_code == 422
    [row] = client.get("/api/models", headers=headers).json()
    assert row["sha256"] == "a" * 64 and row["source"] is None and row["update"] is None

def test_dashboard_files_are_revalidated():
    client = TestClient(app)
    assert client.get("/").headers["cache-control"] == "no-cache"
    assert client.get("/static/app.js").headers["cache-control"] == "no-cache"

def test_dashboard_is_installable():
    client = TestClient(app)
    manifest = client.get("/manifest.webmanifest").json()
    assert {i["sizes"] for i in manifest["icons"]} >= {"192x192", "512x512"}
    for icon in manifest["icons"]:
        assert client.get(icon["src"]).content[1:4] == b"PNG"
    sw = client.get("/sw.js")
    assert sw.status_code == 200 and "javascript" in sw.headers["content-type"]

def test_agent_status_and_scan_request(tmp_path, monkeypatch):
    from backend.app import main
    monkeypatch.setattr(main, "DB", tmp_path / "status.sqlite3")
    client, headers = TestClient(app), {"X-ModelHarbor-Token": "test-token"}
    assert client.post("/api/agents/pc/scan", headers=headers).status_code == 404  # unknown agent
    client.post("/api/agents/heartbeat", headers=headers, json={"device": "pc", "comfyui_count": 1, "ollama_count": 0, "lemonade_count": 2,
                "lemonade": {"host": "192.168.8.143", "gpu": "RX 9070 XT", "vendor": "amd", "vram_bytes": 1, "free_bytes": 2}})
    progress = {"device": "pc", "phase": "hashing", "done": 3, "total": 10, "done_bytes": 30, "total_bytes": 100, "current": "C:/m/a.safetensors"}
    assert client.post("/api/agents/status", headers=headers, json=progress).status_code == 200
    assert client.post("/api/agents/status", headers=headers, json={**progress, "phase": "deleting"}).status_code == 422
    [agent] = client.get("/api/agents", headers=headers).json()
    assert agent["status"]["phase"] == "hashing" and agent["status"]["done"] == 3
    assert (agent["ollama_count"], agent["lemonade_count"]) == (0, 2)
    assert agent["lemonade"]["host"] == "192.168.8.143" and agent["lemonade"]["free_bytes"] == 2
    assert agent["worker_running"] is False and agent["scan_requested"] is False
    assert client.post("/api/agents/pc/scan", headers=headers).status_code == 202
    assert client.get("/api/agents", headers=headers).json()[0]["scan_requested"] is True
    assert client.get("/api/agents/pc/scan-request", headers=headers).json() == {"scan": True}
    assert client.get("/api/agents/pc/scan-request", headers=headers).json() == {"scan": False}  # taken once
    [agent] = client.get("/api/agents", headers=headers).json()
    assert agent["worker_running"] is True and agent["scan_requested"] is False

def test_models_of_unreachable_llm_servers_are_hidden_until_they_return(tmp_path, monkeypatch):
    from backend.app import main
    monkeypatch.setattr(main, "DB", tmp_path / "hidden.sqlite3")
    client, headers = TestClient(app), {"X-ModelHarbor-Token": "test-token"}
    for runtime in ("comfyui", "ollama", "lemonade", "lmstudio", "llamacpp"):
        model = {"device": "pc:" + runtime, "path": runtime + "://m", "name": "m", "kind": runtime + "/x", "size_bytes": 1, "modified_ns": 0}
        client.post("/api/inventory", headers=headers, json={"device": "pc:" + runtime, "models": [model]})
    beat = {"device": "pc", "comfyui_count": 1, "ollama_count": 1, "lemonade_count": None, "lmstudio_count": None,
            "lmstudio": {"status": "unavailable"}}
    client.post("/api/agents/heartbeat", headers=headers, json=beat)
    shown = lambda: sorted(m["device"] for m in client.get("/api/models", headers=headers).json())
    assert shown() == ["pc:comfyui", "pc:ollama"]
    client.post("/api/agents/heartbeat", headers=headers, json={**beat, "lemonade_count": 1, "lmstudio_count": 1,
                                                                "lmstudio": {"status": "connected"}})
    assert shown() == ["pc:comfyui", "pc:lemonade", "pc:lmstudio", "pc:ollama"]  # llama.cpp folder still missing
    client.post("/api/agents/heartbeat", headers=headers, json={**beat, "lemonade_count": 1, "lmstudio_count": 1,
                                                                "lmstudio": {"status": "connected"}, "llamacpp_count": 1})
    assert shown() == ["pc:comfyui", "pc:lemonade", "pc:llamacpp", "pc:lmstudio", "pc:ollama"]

def test_new_download_endpoint_builds_job_from_provider_data(tmp_path, monkeypatch):
    from backend.app import main
    monkeypatch.setattr(main, "DB", tmp_path / "new.sqlite3")
    model = {"type": "LORA", "modelVersions": [{"id": 12, "files": [
        {"id": 120, "type": "Model", "name": "cool.safetensors", "sizeKB": 2.0, "hashes": {"SHA256": "B" * 64}}]}]}
    monkeypatch.setattr(main, "_civitai_model", lambda model_id, get: model)
    client, headers = TestClient(app), {"X-ModelHarbor-Token": "test-token"}
    body = {"agent": "pc", "provider": "civitai", "model_id": 1, "version_id": 12, "file_id": 120}
    job = client.post("/api/downloads/new", headers=headers, json=body).json()
    assert (job["file_name"], job["target_folder"], job["source_ref"]) == ("cool.safetensors", "loras", "civitai:120")
    assert client.post("/api/downloads/new", headers=headers, json={**body, "file_id": 999}).status_code == 404

def test_mark_file_local_only(tmp_path, monkeypatch):
    from backend.app import main
    monkeypatch.setattr(main, "DB", tmp_path / "ignore.sqlite3")
    client, headers = TestClient(app), {"X-ModelHarbor-Token": "test-token"}
    model = {"device": "pc:comfyui", "path": "C:/m/mine.safetensors", "name": "mine.safetensors", "kind": "lora",
             "size_bytes": 5, "modified_ns": 1, "sha256": "c" * 64}
    client.post("/api/inventory", json={"device": "pc:comfyui", "models": [model]}, headers=headers)
    body = {"device": "pc:comfyui", "path": "C:/m/mine.safetensors", "ignored": True}
    assert client.post("/api/match-ignore", headers=headers, json=body).json() == {"ignored": True}
    assert client.get("/api/models", headers=headers).json()[0]["match_ignored"] is True
    # Keyed by hash, so the mark survives the file being moved or renamed.
    client.post("/api/inventory", json={"device": "pc:comfyui", "models": [{**model, "path": "C:/m/LoRA/renamed.safetensors"}]}, headers=headers)
    assert client.get("/api/models", headers=headers).json()[0]["match_ignored"] is True
    client.post("/api/match-ignore", headers=headers, json={**body, "path": "C:/m/LoRA/renamed.safetensors", "ignored": False})
    assert client.get("/api/models", headers=headers).json()[0]["match_ignored"] is False
    assert client.post("/api/match-ignore", headers=headers, json={**body, "path": "C:/nope"}).status_code == 404

def test_new_lemonade_download_uses_the_repository_listing(tmp_path, monkeypatch):
    from backend.app import main
    monkeypatch.setattr(main, "DB", tmp_path / "lemonade.sqlite3")
    monkeypatch.setattr(main, "list_model_files", lambda repo: {"files": [
        {"path": "Qwen3-8B-Q4_K_M.gguf", "size_bytes": 5_000_000_000},
        {"path": "a/dup.gguf", "size_bytes": 1}, {"path": "b/dup.gguf", "size_bytes": 1}]})
    client, headers = TestClient(app), {"X-ModelHarbor-Token": "test-token"}
    body = {"agent": "pc", "provider": "lemonade", "repository": "unsloth/Qwen3-8B-GGUF"}
    job = client.post("/api/downloads/new", headers=headers, json={**body, "remote_path": "Qwen3-8B-Q4_K_M.gguf"}).json()
    assert (job["provider"], job["file_name"], job["device"], job["size_bytes"]) == (
        "lemonade", "user.unsloth-Qwen3-8B-Q4_K_M", "pc:lemonade", 5_000_000_000)
    assert client.post("/api/downloads/new", headers=headers, json={**body, "remote_path": "a/dup.gguf"}).status_code == 422
    assert client.post("/api/downloads/new", headers=headers, json={**body, "remote_path": "missing.gguf"}).status_code == 404

def test_native_ollama_inspect_and_queue(tmp_path, monkeypatch):
    from backend.app import main
    monkeypatch.setattr(main, 'DB', tmp_path / 'ollama.sqlite3')
    # Native registry pulls must not be looked up on Hugging Face.
    def unexpected(*args, **kwargs):
        raise AssertionError('Unexpected Hugging Face lookup')
    monkeypatch.setattr(main, 'list_model_files', unexpected)
    client = TestClient(app)
    headers = {'X-ModelHarbor-Token': 'test-token'}
    url = 'https://ollama.com/huihui_ai/gemma-4-abliterated:12b'
    assert client.get('/api/ollama/inspect', params={'model': url}).status_code == 401
    inspected = client.get('/api/ollama/inspect', params={'model': url}, headers=headers)
    assert inspected.status_code == 200
    assert inspected.json() == {'name': 'huihui_ai/gemma-4-abliterated:12b', 'url': url}
    payload = {'agent': 'pc', 'provider': 'ollama', 'ollama_model': url}
    queued = client.post('/api/downloads/new', json=payload, headers=headers)
    assert queued.status_code == 202
    assert queued.json()['file_name'] == inspected.json()['name']
    assert client.post('/api/downloads/new', json=payload, headers=headers).json()['id'] == queued.json()['id']
    payload['ollama_model'] = 'https://evil.com/model'
    assert client.post('/api/downloads/new', json=payload, headers=headers).status_code == 422

def test_separate_dashboard_agent_and_viewer_tokens(tmp_path, monkeypatch):
    from backend.app import main
    monkeypatch.setattr(main, "DB", tmp_path / "roles.sqlite3")
    monkeypatch.setattr(main, "TOKEN", "agent")
    client = TestClient(app)
    h = lambda t: {"X-ModelHarbor-Token": t}
    inv = {"device": "pc:comfyui", "models": []}
    # Only the agent token: it does everything, as before.
    assert client.get("/api/models", headers=h("agent")).status_code == 200
    assert client.get("/api/session", headers=h("agent")).json() == {"role": "dashboard"}
    monkeypatch.setattr(main, "DASHBOARD_TOKEN", "dash")
    monkeypatch.setattr(main, "VIEWER_TOKEN", "view")
    # The agent token keeps its own routes but not the dashboard.
    assert client.post("/api/inventory", headers=h("agent"), json=inv).status_code == 200
    assert client.get("/api/downloads/next", headers=h("agent"), params={"agent": "pc"}).status_code == 200
    assert client.get("/api/models", headers=h("agent")).status_code == 403
    # The dashboard token can't pose as an agent (fake inventory, or claim jobs and the Civitai key).
    assert client.get("/api/models", headers=h("dash")).status_code == 200
    assert client.post("/api/inventory", headers=h("dash"), json=inv).status_code == 403
    assert client.get("/api/downloads/next", headers=h("dash"), params={"agent": "pc"}).status_code == 403
    assert client.get("/api/session", headers=h("dash")).json() == {"role": "dashboard"}
    # The viewer reads but changes nothing.
    assert client.get("/api/models", headers=h("view")).status_code == 200
    assert client.get("/api/session", headers=h("view")).json() == {"role": "viewer"}
    assert client.post("/api/workflows/audit", headers=h("view"), json={"workflow": {}}).status_code == 200
    res = client.post("/api/models/delete", headers=h("view"), json={"device": "pc:comfyui", "path": "x"})
    assert res.status_code == 403 and res.json()["detail"] == "This token is read-only"
    assert client.delete("/api/agents/pc", headers=h("view")).status_code == 403
    assert client.get("/api/hash-jobs/next", headers=h("view"), params={"device": "pc"}).status_code == 403
    assert client.get("/api/models", headers=h("wrong")).status_code == 401
    assert client.get("/api/health").status_code == 200


def test_database_uses_write_ahead_logging(tmp_path, monkeypatch):
    import sqlite3
    from backend.app import main
    monkeypatch.setattr(main, "DB", tmp_path / "wal.sqlite3")
    main.connect().close()
    with sqlite3.connect(tmp_path / "wal.sqlite3") as db:
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    monkeypatch.setenv("MODELHARBOR_SQLITE_WAL", "0")
    monkeypatch.setattr(main, "DB", tmp_path / "rollback.sqlite3")
    main.connect().close()
    with sqlite3.connect(tmp_path / "rollback.sqlite3") as db:
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == "delete"

def test_gated_huggingface_file_explains_the_missing_hash(tmp_path, monkeypatch):
    from backend.app import main
    monkeypatch.setattr(main, "DB", tmp_path / "gated.sqlite3")
    monkeypatch.setattr(main, "list_model_files", lambda repo: {"files": [
        {"path": "vae/flux2-vae.safetensors", "name": "flux2-vae.safetensors", "size_bytes": 1, "sha256": None, "sha256_hidden": True}]})
    client, headers = TestClient(app), {"X-ModelHarbor-Token": "test-token"}
    r = client.post("/api/downloads/new", headers=headers, json={"agent": "pc", "provider": "huggingface",
        "repository": "ideogram-ai/Gated-Comfy", "remote_path": "vae/flux2-vae.safetensors", "folder": "vae"})
    assert r.status_code == 422 and "Tokens" in r.json()["detail"]



def test_lmstudio_action_claimed_by_physical_agent(tmp_path, monkeypatch):
    from backend.app import main
    monkeypatch.setattr(main, "DB", tmp_path / "lmstudio.sqlite3")
    client, auth = TestClient(app), {"X-ModelHarbor-Token": "test-token"}
    r = client.post("/api/inventory", headers=auth, json={
        "device": "pc:lmstudio",
        "models": [{"device": "pc:lmstudio", "path": "lmstudio://org/m", "name": "m", "kind": "lmstudio/llm",
                    "size_bytes": 100, "modified_ns": 1,
                    "runtime_meta": {"model_key": "org/m", "max_context_length": 8192}}],
    })
    assert r.status_code == 200
    assert client.post("/api/agents/heartbeat", headers=auth, json={
        "device": "pc", "comfyui_count": 0, "lmstudio_count": 1, "lmstudio": {"status": "connected"},
    }).status_code == 200
    res = client.post("/api/lmstudio/actions", headers=auth, json={
        "device": "pc:lmstudio", "path": "lmstudio://org/m", "action": "load", "context_length": 4096,
    })
    assert res.status_code == 202
    claimed = client.get("/api/downloads/next", params={"agent": "pc"}, headers=auth).json()
    assert claimed["job"] is not None and claimed["job"]["id"] == res.json()["id"]


def test_match_ignore_works_for_llm_servers_without_sha(tmp_path, monkeypatch):
    from backend.app import main
    monkeypatch.setattr(main, "DB", tmp_path / "ignore.sqlite3")
    client, auth = TestClient(app), {"X-ModelHarbor-Token": "test-token"}
    for suffix in (":lmstudio", ":unsloth", ":llamaserver"):
        dev = "pc" + suffix
        assert client.post("/api/inventory", headers=auth, json={
            "device": dev,
            "models": [{"device": dev, "path": "llm://m", "name": "m", "kind": suffix[1:] + "/llm",
                        "size_bytes": 100, "modified_ns": 1}],
        }).status_code == 200
        res = client.post("/api/match-ignore", headers=auth, json={
            "device": dev, "path": "llm://m", "ignored": True,
        })
        assert res.status_code == 200 and res.json() == {"ignored": True}


def test_hf_by_sha_update_create_does_not_500(tmp_path, monkeypatch):
    from backend.app import main
    monkeypatch.setattr(main, "DB", tmp_path / "hfsha.sqlite3")
    client, auth = TestClient(app), {"X-ModelHarbor-Token": "test-token"}
    sha = "a" * 64
    assert client.post("/api/inventory", headers=auth, json={
        "device": "pc:comfyui",
        "models": [
            {"device": "pc:comfyui", "path": "C:/m/loras/one.safetensors", "name": "one.safetensors", "kind": "lora",
             "size_bytes": 10, "modified_ns": 1, "sha256": sha},
            {"device": "pc:comfyui", "path": "C:/m/loras/two.safetensors", "name": "two.safetensors", "kind": "lora",
             "size_bytes": 10, "modified_ns": 2, "sha256": sha},
        ],
    }).status_code == 200
    with main.connect() as db:
        db.execute("""INSERT INTO selected_matches (device,path,repository,remote_path,sha256,latest_sha,local_size,local_modified_ns,selected_at)
                      VALUES ('pc:comfyui','C:/m/loras/one.safetensors','o/r','f.safetensors',?,?,10,1,1)""",
                   (sha, "b" * 64))
    res = client.post("/api/downloads", headers=auth, json={"device": "pc:comfyui", "path": "C:/m/loras/two.safetensors"})
    assert res.status_code == 202
    assert res.json()["provider"] == "huggingface"


def test_hardware_guide_endpoint_and_custom_spec_rating(tmp_path, monkeypatch):
    from backend.app import main
    monkeypatch.setattr(main, "DB", tmp_path / "hw.sqlite3")
    client, auth = TestClient(app), {"X-ModelHarbor-Token": "test-token"}
    r = client.get("/api/hardware/guide", params={"vram_gb": 24, "ram_gb": 64, "vendor": "nvidia", "gpu": "RTX 4090"}, headers=auth)
    assert r.status_code == 200
    body = r.json()
    assert body["summary"]["max_llm_q4_vram_b"] >= 30
    assert any(t["level"] == "good" and "FLUX" in t["tier"] for t in body["comfyui"])
    assert any(t["level"] == "good" and "24B–32B" in t["tier"] for t in body["llm"])


def test_hugging_face_token_saved_in_dashboard_is_used_everywhere(tmp_path, monkeypatch):
    """One place: the token saved in Tokens reaches the NAS's own listings and the agent's download jobs."""
    from backend.app import main, downloads, hf_repository
    monkeypatch.setattr(main, "DB", tmp_path / "tokens.sqlite3")
    monkeypatch.delenv("MODELHARBOR_CREDENTIAL_KEY", raising=False)
    monkeypatch.delenv("MODELHARBOR_HF_TOKEN", raising=False)
    client, headers = TestClient(app), {"X-ModelHarbor-Token": "test-token"}
    assert client.get("/api/settings/huggingface", headers=headers).json()["configured"] is False
    hf_repository._cache["stale"] = (0, {})
    assert client.put("/api/settings/huggingface", headers=headers, json={"token": " hf_secret "}).json()["saved"]
    assert not hf_repository._cache  # a listing made without the token is dropped
    # No MODELHARBOR_CREDENTIAL_KEY: the NAS made its own key, next to the database, private to it.
    key = tmp_path / "credential.key"
    assert key.exists() and key.stat().st_mode & 0o077 == 0
    assert b"hf_secret" not in (tmp_path / "tokens.sqlite3").read_bytes()
    assert client.get("/api/settings/huggingface", headers=headers).json() == {
        "configured": True, "saved": True, "from_environment": False}
    assert hf_repository._headers()["Authorization"] == "Bearer hf_secret"
    with sqlite3.connect(main.DB) as db:
        db.execute("""INSERT INTO download_jobs (id,device,path,provider,url,file_name,expected_sha,size_bytes,state,
            agent,created_at,updated_at) VALUES ('j1','pc:comfyui','','huggingface','https://huggingface.co/o/r/resolve/main/f.safetensors',
            'f.safetensors','ab',1,'queued','pc',1,1)""")
    job = client.get("/api/downloads/next", params={"agent": "pc"}, headers=headers).json()["job"]
    assert job["hf_token"] == "hf_secret" and "civitai_token" not in job
    assert client.delete("/api/settings/huggingface", headers=headers).json()["configured"] is False
    assert "Authorization" not in hf_repository._headers()

def test_unknown_token_provider_is_refused(tmp_path, monkeypatch):
    from backend.app import main
    monkeypatch.setattr(main, "DB", tmp_path / "tokens.sqlite3")
    client, headers = TestClient(app), {"X-ModelHarbor-Token": "test-token"}
    assert client.put("/api/settings/github", headers=headers, json={"token": "x"}).status_code == 404

def test_environment_hugging_face_token_still_works_and_is_reported(tmp_path, monkeypatch):
    from backend.app import main, hf_repository
    monkeypatch.setattr(main, "DB", tmp_path / "tokens.sqlite3")
    monkeypatch.setenv("MODELHARBOR_HF_TOKEN", "hf_env")
    client, headers = TestClient(app), {"X-ModelHarbor-Token": "test-token"}
    assert client.get("/api/settings/huggingface", headers=headers).json() == {
        "configured": True, "saved": False, "from_environment": True}
    assert hf_repository._headers()["Authorization"] == "Bearer hf_env"
    client.put("/api/settings/huggingface", headers=headers, json={"token": "hf_saved"})
    assert hf_repository._headers()["Authorization"] == "Bearer hf_saved"  # the dashboard's token wins
