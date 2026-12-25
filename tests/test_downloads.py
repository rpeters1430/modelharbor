"""Approved update downloads: NAS job planning and the agent's safe download."""
import hashlib
import json
import sqlite3
import sys
from pathlib import Path
import pytest
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
from download_worker import download_file, pull_lemonade, pull_ollama
from backend.app import downloads
from backend.app.hash_matches import ensure_tables as ensure_hash_tables
from backend.app.sources import ensure_tables as ensure_source_tables

OLD_SHA, NEW_SHA = "a" * 64, "b" * 64

@pytest.fixture
def db():
    connection = sqlite3.connect(":memory:")
    connection.execute("""CREATE TABLE models (device TEXT, path TEXT, name TEXT, kind TEXT,
        size_bytes INTEGER, modified_ns INTEGER, file_id TEXT, sha256 TEXT, PRIMARY KEY(device,path))""")
    ensure_hash_tables(connection)
    ensure_source_tables(connection)
    downloads.ensure_tables(connection)
    connection.execute("""CREATE TABLE agent_status (device TEXT PRIMARY KEY, phase TEXT NOT NULL, done INTEGER, total INTEGER,
        done_bytes INTEGER, total_bytes INTEGER, current TEXT, message TEXT, started_at INTEGER, updated_at INTEGER,
        worker_seen INTEGER, scan_requested_at INTEGER)""")
    connection.execute("INSERT INTO models VALUES ('pc:comfyui','C:/m/cool.safetensors','cool.safetensors','lora',5,1,NULL,?)", (OLD_SHA,))
    yield connection
    connection.close()

def civitai_update(db, file_name="cool_v2.safetensors"):
    db.execute("""INSERT INTO civitai_files (sha256,found,checked_at,model_id,version_id,model_name,version_name,
        base_model,trained_words,published_at,nsfw,latest_version_id,latest_version_name,latest_file)
        VALUES (?,1,0,7,10,'Cool','v1.0','Pony','[]','2025',0,12,'v2.0',?)""",
        (OLD_SHA, json.dumps({"id": 120, "name": file_name, "sha256": NEW_SHA, "size_bytes": 5})))

def test_civitai_job_lifecycle(db):
    civitai_update(db)
    job = downloads.create(db, "pc:comfyui", "C:/m/cool.safetensors")
    assert downloads.create(db, "pc:comfyui", "C:/m/cool.safetensors")["id"] == job["id"]  # no duplicates
    claimed = downloads.claim(db, "pc")
    assert claimed["url"] == "https://civitai.com/api/download/models/12?fileId=120"
    assert (claimed["file_name"], claimed["expected_sha"]) == ("cool_v2.safetensors", NEW_SHA)
    assert downloads.claim(db, "pc") is None
    downloads.progress(db, job["id"], "pc", 3)
    assert downloads.finish(db, job["id"], "pc", NEW_SHA, None, "C:/m/cool_v2.safetensors")["state"] == "done"

def test_wrong_hash_report_fails_and_other_agents_cannot_report(db):
    civitai_update(db)
    job = downloads.create(db, "pc:comfyui", "C:/m/cool.safetensors")
    downloads.claim(db, "pc")
    with pytest.raises(HTTPException):
        downloads.finish(db, job["id"], "other-pc", NEW_SHA, None, "x")
    assert downloads.finish(db, job["id"], "pc", "c" * 64, None, "x")["state"] == "failed"

def test_no_update_or_unsafe_name_is_refused(db):
    with pytest.raises(HTTPException) as no_update:
        downloads.create(db, "pc:comfyui", "C:/m/cool.safetensors")
    assert no_update.value.status_code == 409
    civitai_update(db, "../../evil.safetensors")
    with pytest.raises(HTTPException) as unsafe:
        downloads.create(db, "pc:comfyui", "C:/m/cool.safetensors")
    assert unsafe.value.status_code == 422

def test_huggingface_copy_gets_hash_suffix(db):
    db.execute("""INSERT INTO selected_matches (device,path,repository,remote_path,sha256,local_size,
        local_modified_ns,selected_at,latest_sha) VALUES ('pc:comfyui','C:/m/cool.safetensors','o/r','sub/cool.safetensors',?,5,1,0,?)""",
        (OLD_SHA, NEW_SHA))
    downloads.create(db, "pc:comfyui", "C:/m/cool.safetensors")
    claimed = downloads.claim(db, "pc")
    assert claimed["url"] == "https://huggingface.co/o/r/resolve/main/sub/cool.safetensors"
    assert claimed["file_name"] == "cool.bbbbbbbb.safetensors"

class FakeResponse:
    def __init__(self, body, status=200, content_type="application/octet-stream"):
        self.body, self.status_code, self.headers = body, status, {"Content-Type": content_type}
    def __enter__(self):
        return self
    def __exit__(self, *exc):
        return False
    def iter_content(self, size):
        yield self.body

class FakeSession:
    def __init__(self, response):
        self.response, self.calls = response, []
    def get(self, url, **kwargs):
        self.calls.append((url, kwargs["headers"]))
        return self.response

def agent_job(tmp_path, body, url="https://civitai.com/api/download/models/12?fileId=120", name="cool_v2.safetensors"):
    old = tmp_path / "cool.safetensors"
    old.write_bytes(b"old")
    return {"path": str(old), "url": url, "file_name": name, "size_bytes": len(body),
            "expected_sha": hashlib.sha256(body).hexdigest()}

def test_agent_downloads_next_to_old_file(tmp_path, monkeypatch):
    monkeypatch.setenv("CIVITAI_API_TOKEN", "key")
    job = agent_job(tmp_path, b"new weights")
    session = FakeSession(FakeResponse(b"new weights"))
    sha, path = download_file(session, job, [str(tmp_path)], lambda done: None)
    assert Path(path) == tmp_path / "cool_v2.safetensors" and Path(path).read_bytes() == b"new weights"
    assert (tmp_path / "cool.safetensors").read_bytes() == b"old"  # old version kept
    assert session.calls[0][1] == {"Authorization": "Bearer key"}

def test_agent_uses_the_token_that_comes_with_the_job(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "from-pc")
    job = {**agent_job(tmp_path, b"w"), "url": "https://huggingface.co/o/r/resolve/main/cool_v2.safetensors",
           "hf_token": "from-nas"}
    session = FakeSession(FakeResponse(b"w"))
    download_file(session, job, [str(tmp_path)], lambda done: None)
    assert session.calls[0][1] == {"Authorization": "Bearer from-nas"}

def test_agent_falls_back_to_its_own_hf_token(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "from-pc")
    job = {**agent_job(tmp_path, b"w"), "url": "https://huggingface.co/o/r/resolve/main/cool_v2.safetensors"}
    session = FakeSession(FakeResponse(b"w"))
    download_file(session, job, [str(tmp_path)], lambda done: None)
    assert session.calls[0][1] == {"Authorization": "Bearer from-pc"}

def test_agent_rejects_bad_downloads_and_leaves_nothing(tmp_path):
    job = agent_job(tmp_path, b"expected")
    with pytest.raises(ValueError, match="hash did not match"):
        download_file(FakeSession(FakeResponse(b"tampered")), job, [str(tmp_path)], lambda d: None)
    with pytest.raises(ValueError, match="Civitai token in the dashboard's Tokens"):
        download_file(FakeSession(FakeResponse(b"<html>", content_type="text/html")), job, [str(tmp_path)], lambda d: None)
    with pytest.raises(ValueError, match="host is not allowed"):
        download_file(FakeSession(FakeResponse(b"x")), {**job, "url": "https://evil.example/x"}, [str(tmp_path)], lambda d: None)
    with pytest.raises(ValueError, match="Unsafe"):
        download_file(FakeSession(FakeResponse(b"x")), {**job, "file_name": "..\\x.safetensors"}, [str(tmp_path)], lambda d: None)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cool.safetensors"]
    (tmp_path / "cool_v2.safetensors").write_bytes(b"mine")
    with pytest.raises(ValueError, match="already exists"):
        download_file(FakeSession(FakeResponse(b"expected")), job, [str(tmp_path)], lambda d: None)
    assert (tmp_path / "cool_v2.safetensors").read_bytes() == b"mine"

def test_cleanup_only_after_verified_download_and_triggers_rescan(db):
    civitai_update(db)
    job = downloads.create(db, "pc:comfyui", "C:/m/cool.safetensors")
    with pytest.raises(HTTPException):
        downloads.request_cleanup(db, job["id"])  # not downloaded yet
    downloads.claim(db, "pc")
    downloads.finish(db, job["id"], "pc", NEW_SHA, None, "C:/m/cool_v2.safetensors")
    assert downloads.request_cleanup(db, job["id"])["cleanup"] == "queued"
    task = downloads.claim_cleanup(db, "pc")
    assert task == {"id": job["id"], "path": "C:/m/cool.safetensors", "new_path": "C:/m/cool_v2.safetensors",
                    "old_sha": OLD_SHA, "new_sha": NEW_SHA}
    assert downloads.claim_cleanup(db, "pc") is None
    assert downloads.finish_cleanup(db, job["id"], "pc", None)["cleanup"] == "done"
    assert db.execute("SELECT scan_requested_at FROM agent_status WHERE device='pc'").fetchone()[0]

def test_verified_civitai_update_replaces_the_old_version(db):
    civitai_update(db)
    job = downloads.create(db, "pc:comfyui", "C:/m/cool.safetensors")
    downloads.claim(db, "pc")
    downloads.finish(db, job["id"], "pc", NEW_SHA, None, "C:/m/cool_v2.safetensors")
    assert downloads.claim_cleanup(db, "pc")["old_sha"] == OLD_SHA  # old version queued for deletion at once
    new = db.execute("SELECT found,version_id,version_name,verified,latest_version_id FROM civitai_files WHERE sha256=?",
                     (NEW_SHA,)).fetchone()
    assert new == (1, 12, "v2.0", None, None)  # identified as the new version, with no update left

def test_hand_linked_file_is_not_deleted_automatically(db):
    civitai_update(db)
    db.execute("UPDATE civitai_files SET verified=0 WHERE sha256=?", (OLD_SHA,))  # e.g. the user's own conversion
    job = downloads.create(db, "pc:comfyui", "C:/m/cool.safetensors")
    downloads.claim(db, "pc")
    downloads.finish(db, job["id"], "pc", NEW_SHA, None, "C:/m/cool_v2.safetensors")
    assert downloads.claim_cleanup(db, "pc") is None

def test_verified_huggingface_update_moves_the_link_and_replaces_the_old_file(db):
    db.execute("""INSERT INTO selected_matches (device,path,repository,remote_path,sha256,local_size,
        local_modified_ns,selected_at,latest_sha) VALUES ('pc:comfyui','C:/m/cool.safetensors','o/r','cool.safetensors',?,5,1,0,?)""",
        (OLD_SHA, NEW_SHA))
    job = downloads.create(db, "pc:comfyui", "C:/m/cool.safetensors")
    downloads.claim(db, "pc")
    downloads.finish(db, job["id"], "pc", NEW_SHA, None, "C:/m/cool.bbbbbbbb.safetensors")
    link = db.execute("SELECT repository,sha256,latest_sha FROM selected_matches WHERE path='C:/m/cool.bbbbbbbb.safetensors'").fetchone()
    assert link == ("o/r", NEW_SHA, NEW_SHA)
    assert downloads.claim_cleanup(db, "pc")["new_path"] == "C:/m/cool.bbbbbbbb.safetensors"

def test_agent_deletes_old_only_when_both_hashes_still_match(tmp_path):
    from download_worker import delete_old
    old, new = tmp_path / "cool.safetensors", tmp_path / "cool_v2.safetensors"
    old.write_bytes(b"old"); new.write_bytes(b"new")
    sha = lambda b: hashlib.sha256(b).hexdigest()
    job = {"path": str(old), "new_path": str(new), "old_sha": sha(b"old"), "new_sha": sha(b"new")}
    with pytest.raises(ValueError, match="new file no longer matches"):
        delete_old({**job, "new_sha": sha(b"other")}, [str(tmp_path)])
    with pytest.raises(ValueError, match="old file changed"):
        delete_old({**job, "old_sha": sha(b"other")}, [str(tmp_path)])
    with pytest.raises(ValueError, match="same file"):
        delete_old({**job, "new_path": str(old)}, [str(tmp_path)])
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    with pytest.raises(ValueError, match="outside approved"):
        delete_old(job, [str(elsewhere)])
    assert old.exists()
    delete_old(job, [str(tmp_path)])
    assert not old.exists() and new.read_bytes() == b"new"

def test_ollama_name_from_gguf_file():
    assert downloads.ollama_name("bartowski/Llama-3.2-1B-Instruct-GGUF", "Llama-3.2-1B-Instruct-Q4_K_M.gguf") == "hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF:Llama-3.2-1B-Instruct-Q4_K_M.gguf"
    assert downloads.ollama_name("o/r", "sub/model.iq3_xs.gguf") == "hf.co/o/r:model.iq3_xs.gguf"
    assert downloads.ollama_name("o/r", "model-bf16.gguf") == "hf.co/o/r:model-bf16.gguf"
    assert downloads.ollama_name("org/model", "dir/model-Q4_K_M.gguf") != downloads.ollama_name("org/model", "other/model-alt-Q4_K_M.gguf")
    for bad in ("model.safetensors", "mmproj-model-f16.gguf", "model-00001-of-00002.gguf"):
        with pytest.raises(HTTPException):
            downloads.ollama_name("o/r", bad)

def test_ollama_import_job_is_claimed_and_deduplicated(db):
    job = downloads.create_ollama(db, "pc", "o/r", "model-Q8_0.gguf")
    assert downloads.create_ollama(db, "pc", "o/r", "model-Q8_0.gguf")["id"] == job["id"]
    claimed = downloads.claim(db, "pc")
    assert (claimed["provider"], claimed["file_name"], claimed["url"]) == ("ollama", "hf.co/o/r:model-Q8_0.gguf", None)
    assert downloads.finish(db, job["id"], "pc", None, None, "ollama://hf.co/o/r:model-Q8_0.gguf")["state"] == "done"

def test_partial_left_by_a_crash_does_not_block_the_retry(tmp_path):
    job = agent_job(tmp_path, b"new weights")
    (tmp_path / "cool_v2.safetensors.partial").write_bytes(b"half")  # the agent stopped mid-download
    sha, path = download_file(FakeSession(FakeResponse(b"new weights")), job, [str(tmp_path)], lambda d: None)
    assert Path(path).read_bytes() == b"new weights" and not (tmp_path / "cool_v2.safetensors.partial").exists()

def test_cleanup_cut_off_by_a_restart_can_be_retried(db):
    now = 1
    db.execute("""INSERT INTO download_jobs (id,agent,device,path,provider,file_name,state,created_at,updated_at,
        result_path,expected_sha,cleanup) VALUES ('j','pc','pc:comfyui','C:/m/cool.safetensors','civitai','n','done',?,?,
        'C:/m/new.safetensors',?,'running')""", (now, now, NEW_SHA))
    assert downloads.claim_cleanup(db, "pc") is None  # running since 1970: cut off
    row = db.execute("SELECT cleanup,cleanup_error FROM download_jobs WHERE id='j'").fetchone()
    assert row[0] == "failed" and "Interrupted" in row[1]
    assert downloads.request_cleanup(db, "j")["cleanup"] == "queued"

def test_lemonade_model_names_the_exact_gguf_file():
    assert downloads.lemonade_model("unsloth/Qwen3-8B-GGUF", "Qwen3-8B-Q4_K_M.gguf") == (
        "user.unsloth-Qwen3-8B-Q4_K_M", "unsloth/Qwen3-8B-GGUF:Qwen3-8B-Q4_K_M.gguf")
    assert downloads.lemonade_model("o/r", "model.iq3_xs.gguf") == ("user.o-r-model.iq3_xs", "o/r:model.iq3_xs.gguf")
    with pytest.raises(HTTPException, match="subfolder"):  # Lemonade can't find it there
        downloads.lemonade_model("o/r", "sub/model.gguf")
    # Two uploaders' identically named files stay distinct models.
    assert downloads.lemonade_model("a/Qwen3-8B-GGUF", "Qwen3-8B-Q4_K_M.gguf")[0] != downloads.lemonade_model("b/Qwen3-8B-GGUF", "Qwen3-8B-Q4_K_M.gguf")[0]
    for bad in ("model.safetensors", "mmproj-model-f16.gguf", "model-00001-of-00002.gguf"):
        with pytest.raises(HTTPException, match="Lemonade"):
            downloads.lemonade_model("o/r", bad)

def test_lemonade_job_is_claimed_and_deduplicated(db):
    job = downloads.create_lemonade(db, "pc", "o/r", "model-Q8_0.gguf", 1234)
    assert downloads.create_lemonade(db, "pc", "o/r", "model-Q8_0.gguf", 1234)["id"] == job["id"]
    assert job["device"] == "pc:lemonade" and job["size_bytes"] == 1234
    claimed = downloads.claim(db, "pc")
    assert (claimed["provider"], claimed["file_name"], claimed["url"]) == ("lemonade", "user.o-r-model-Q8_0", "o/r:model-Q8_0.gguf")
    assert downloads.finish(db, job["id"], "pc", None, None, "lemonade://user.o-r-model-Q8_0")["state"] == "done"
    with pytest.raises(HTTPException):
        downloads.request_cleanup(db, job["id"])

class LemonadeResponse:
    def __init__(self, status=200, lines=(), body=None, content_type="text/event-stream"):
        self.status_code, self.lines, self.body = status, lines, body
        self.headers = {"Content-Type": content_type}
    def __enter__(self):
        return self
    def __exit__(self, *exc):
        return False
    def iter_lines(self, decode_unicode=False):
        return iter(self.lines)
    def json(self):
        if self.body is None:
            raise ValueError("no json")
        return self.body

class LemonadeSession:
    def __init__(self, *responses, free=None):
        self.responses, self.calls, self.free = list(responses), [], free
    def get(self, url, **kwargs):  # /api/v1/system-info
        return LemonadeResponse(body={"model_storage": {"free_bytes": self.free}} if self.free is not None else {})
    def post(self, url, json=None, headers=None, **kwargs):
        self.headers = headers
        self.calls.append((url, json))
        return self.responses.pop(0)

LEMONADE_JOB = {"file_name": "user.o-r-model-Q8_0", "url": "o/r:model-Q8_0.gguf"}

def test_pull_lemonade_streams_progress_then_loads(monkeypatch):
    monkeypatch.setenv("LEMONADE_API_KEY", "secret")
    monkeypatch.setattr("download_worker.PROGRESS_SECONDS", -1)  # report every event in this test
    events = ["event: progress", 'data: {"file_index":1,"total_files":2,"bytes_downloaded":10,"bytes_total":100}', "",
              "event: progress", 'data: {"file_index":2,"total_files":2,"bytes_downloaded":5,"bytes_total":50}', "",
              "event: complete", 'data: {"file_index":2,"total_files":2,"percent":100}']
    session, seen = LemonadeSession(LemonadeResponse(lines=events), LemonadeResponse(body={"status": "success"})), []
    assert pull_lemonade(session, "http://127.0.0.1:13305/", LEMONADE_JOB, seen.append) == (None, "lemonade://user.o-r-model-Q8_0")
    assert seen == [10, 105] and session.headers == {"Authorization": "Bearer secret"}
    assert session.calls == [
        ("http://127.0.0.1:13305/api/v1/pull", {"model_name": "user.o-r-model-Q8_0", "checkpoint": "o/r:model-Q8_0.gguf",
                                                "recipe": "llamacpp", "stream": True}),
        ("http://127.0.0.1:13305/api/v1/load", {"model_name": "user.o-r-model-Q8_0"})]

def test_pull_lemonade_reports_errors_and_skips_load_when_disabled():
    failing = LemonadeSession(LemonadeResponse(lines=["event: error", 'data: {"error":"repo not found"}']))
    with pytest.raises(ValueError, match="repo not found"):
        pull_lemonade(failing, "http://x", LEMONADE_JOB, lambda d: None)
    plain = LemonadeSession(LemonadeResponse(body={"status": "success"}, content_type="application/json"))
    assert pull_lemonade(plain, "http://x", LEMONADE_JOB, lambda d: None, load=False)[1] == "lemonade://user.o-r-model-Q8_0"
    assert len(plain.calls) == 1
    load_fails = LemonadeSession(LemonadeResponse(body={"status": "success"}, content_type="application/json"),
                                 LemonadeResponse(status=500, body={"status": "error", "message": "out of memory"}))
    with pytest.raises(ValueError, match="loading failed: out of memory"):
        pull_lemonade(load_fails, "http://x", LEMONADE_JOB, lambda d: None)
    with pytest.raises(ValueError, match="Unsafe"):
        pull_lemonade(LemonadeSession(), "http://x", {"file_name": "user.x", "url": "o/r:x.safetensors"}, lambda d: None)


class LemonadeRepo(LemonadeSession):
    """A Lemonade that knows the repository's files and which models are loaded."""
    def __init__(self, *responses, projectors=(), variants=200, loaded=()):
        super().__init__(*responses)
        self.projectors, self.variants, self.loaded = list(projectors), variants, loaded
    def get(self, url, **kwargs):
        if url.endswith("/pull/variants"):
            assert kwargs["params"] == {"checkpoint": "o/r"}
            return LemonadeResponse(status=self.variants, body={"mmproj_files": self.projectors})
        if url.endswith("/health"):
            return LemonadeResponse(body={"all_models_loaded": [{"model_name": n} for n in self.loaded]})
        return LemonadeResponse(body={})

def test_pull_lemonade_brings_the_vision_projector_and_repairs_an_old_registration():
    ok = lambda: LemonadeResponse(body={"status": "success"}, content_type="application/json")
    session = LemonadeRepo(ok(), ok(), ok(), ok(), loaded=["o-r-model-Q8_0"],  # listed without "user."
                           projectors=["m.mmproj-Q8_0.gguf", "m.mmproj-bf16.gguf", "m.mmproj-f16.gguf"])
    pull_lemonade(session, "http://x", LEMONADE_JOB, lambda d: None)
    model = {"model_name": "user.o-r-model-Q8_0", "checkpoint": "o/r:model-Q8_0.gguf", "recipe": "llamacpp",
             "mmproj": "m.mmproj-f16.gguf", "vision": True}
    assert session.calls == [("http://x/api/v1/models/register", model), ("http://x/api/v1/pull", {**model, "stream": True}),
                             ("http://x/api/v1/unload", {"model_name": "user.o-r-model-Q8_0"}),
                             ("http://x/api/v1/load", {"model_name": "user.o-r-model-Q8_0"})]

def test_pull_lemonade_needs_the_file_list_except_on_an_older_lemonade():
    failing = LemonadeRepo(variants=502)
    with pytest.raises(ValueError, match="could not list the repository's files"):
        pull_lemonade(failing, "http://x", LEMONADE_JOB, lambda d: None)
    assert failing.calls == []  # not silently downloaded as a text-only model
    older = LemonadeRepo(LemonadeResponse(body={"status": "success"}, content_type="application/json"), variants=404)
    pull_lemonade(older, "http://x", LEMONADE_JOB, lambda d: None, load=False)
    assert "mmproj" not in older.calls[0][1]

def test_lemonade_job_size_counts_the_projector(db):
    files = [{"path": "model-Q8_0.gguf", "size_bytes": 1000, "sha256": "a" * 64},
             {"path": "mmproj-f16.gguf", "size_bytes": 200, "sha256": "b" * 64}]
    assert downloads.create_lemonade(db, "pc", "o/r", "model-Q8_0.gguf", 1000, files)["size_bytes"] == 1200


def test_pull_lemonade_refuses_when_the_lemonade_disk_is_full():
    session = LemonadeSession(free=3 * 2**30)
    with pytest.raises(ValueError, match="Not enough free space on the Lemonade PC"):
        pull_lemonade(session, "http://x", {**LEMONADE_JOB, "size_bytes": 2 * 2**30}, lambda d: None)
    assert session.calls == []  # nothing was pulled

def test_pull_ollama_streams_progress_and_needs_success(monkeypatch):
    monkeypatch.setattr("download_worker.PROGRESS_SECONDS", -1)
    ok = LemonadeSession(LemonadeResponse(lines=['{"status":"pulling manifest"}',
        '{"status":"pulling abc","total":100,"completed":40}', '{"status":"success"}']))
    seen = []
    assert pull_ollama(ok, "http://o", "hf.co/o/r:m.gguf", seen.append) == (None, "ollama://hf.co/o/r:m.gguf")
    assert seen == [40] and ok.calls[0][1] == {"model": "hf.co/o/r:m.gguf", "stream": True}
    for lines, reason in ((['{"error":"pull model manifest: file does not exist"}'], "does not exist"),
                          (['{"status":"pulling abc","completed":5}'], "before the pull finished")):
        with pytest.raises(ValueError, match=reason):
            pull_ollama(LemonadeSession(LemonadeResponse(lines=lines)), "http://o", "x:y")

@pytest.mark.parametrize('value,expected', [
    ('https://ollama.com/huihui_ai/gemma-4-abliterated:12b', 'huihui_ai/gemma-4-abliterated:12b'),
    ('https://ollama.com/library/llama3.2', 'llama3.2:latest'),
    ('ollama.com/library/llama3.2%3A3b', 'llama3.2:3b'),
    (' huihui_ai/gemma-4-abliterated:12b ', 'huihui_ai/gemma-4-abliterated:12b'),
    ('qwen3', 'qwen3:latest'),
])
def test_ollama_website_names(value, expected):
    assert downloads.parse_ollama_model(value) == expected

@pytest.mark.parametrize('value', [
    '', 'https://evil.com/library/model', 'http://ollama.com/library/model',
    'https://ollama.com@evil.com/library/model', 'https://ollama.com:443/library/model',
    'https://ollama.com/library/model?tag=other', 'https://ollama.com/library/model#other',
    'https://ollama.com/library/model/tags', '../model', 'owner/../model',
    'model:tag/other', 'hf.co/owner/model:tag', 'https://ollama.com/library/model%2F..',
])
def test_ollama_website_rejects_non_model_links(value):
    with pytest.raises(HTTPException) as error:
        downloads.parse_ollama_model(value)
    assert error.value.status_code == 422

def test_native_ollama_job_lifecycle_and_agent_isolation(db):
    name = downloads.parse_ollama_model('https://ollama.com/huihui_ai/gemma-4-abliterated:12b')
    job = downloads.create_ollama_pull(db, 'pc', name)
    assert job['provider'] == 'ollama'
    assert job['source_ref'] == 'ollama:' + name
    assert downloads.create_ollama_pull(db, 'pc', name)['id'] == job['id']
    assert downloads.create_ollama_pull(db, 'other', name)['id'] != job['id']
    claim = downloads.claim(db, 'pc')
    assert claim['file_name'] == name and claim['url'] is None
    assert claim['device'] == 'pc:ollama'
    downloads.progress(db, job['id'], 'pc', 123)
    assert downloads.finish(db, job['id'], 'pc', None, None, 'ollama://' + name)['state'] == 'done'
    assert db.execute("SELECT scan_requested_at FROM agent_status WHERE device='pc'").fetchone()[0]


def test_download_finish_case_insensitive_expected_sha(db):
    job = downloads.create_new(db, "pc", "https://huggingface.co/o/r/resolve/main/f.safetensors",
                               "f.safetensors", "A" * 64, 10, "loras", "huggingface:o/r/f.safetensors", "huggingface")
    assert downloads.claim(db, "pc")["id"] == job["id"]
    finished = downloads.finish(db, job["id"], "pc", "a" * 64, None, "C:/m/loras/f.safetensors")
    assert finished["state"] == "done"
    assert db.execute("SELECT error FROM download_jobs WHERE id=?", (job["id"],)).fetchone()[0] is None


def test_download_worker_reports_error_on_malformed_job():
    import download_worker
    posted = []

    class Resp(LemonadeResponse):
        def raise_for_status(self):
            pass

    class Session:
        def get(self, *a, **kw):
            return Resp(body={"job": {"id": "j1", "provider": "huggingface", "path": None, "target_folder": ""}})
        def post(self, url, json=None, **kw):
            posted.append((url, json))
            return Resp(body={"ok": True})

    assert download_worker.process_one(Session(), "http://s", "tok", "pc", [], "http://o") is True
    assert posted and posted[0][1]["error"]

def test_update_all_queues_each_file_once_and_reports_what_it_skipped(tmp_path, monkeypatch):
    import os
    os.environ.setdefault("MODELHARBOR_AGENT_TOKEN", "test-token")
    from contextlib import closing
    from fastapi.testclient import TestClient
    from backend.app import main
    monkeypatch.setattr(main, "DB", tmp_path / "updates.sqlite3")
    monkeypatch.setattr(main, "TOKEN", "test-token")
    client, auth = TestClient(main.app), {"X-ModelHarbor-Token": "test-token"}
    with closing(main.connect()) as db, db:
        rows = [("pc:comfyui", "C:/m/cool.safetensors", "1:5", OLD_SHA),            # has an update
                ("pc:comfyui", "C:/m/Pony/cool.safetensors", "1:5", OLD_SHA),       # a hard link of it
                ("pc:comfyui", "C:/m/up_to_date.safetensors", "1:6", "c" * 64)]
        for device, path, file_id, sha in rows:
            db.execute("""INSERT INTO models (device,path,name,kind,size_bytes,modified_ns,file_id,sha256)
                VALUES (?,?,?,'lora',5,1,?,?)""", (device, path, path.rsplit("/", 1)[1], file_id, sha))
        civitai_update(db)
        # A hand-linked file whose update Civitai published without a hash can't be fetched safely.
        db.execute("""INSERT INTO models (device,path,name,kind,size_bytes,modified_ns,sha256)
            VALUES ('pc:comfyui','C:/m/nohash.safetensors','nohash.safetensors','lora',5,1,?)""", ("d" * 64,))
        db.execute("""INSERT INTO civitai_files (sha256,found,checked_at,model_id,version_id,model_name,version_name,
            latest_version_id,latest_version_name,latest_file) VALUES (?,1,0,8,20,'X','v1','21','v2',NULL)""", ("d" * 64,))
    result = client.post("/api/downloads/update-all", headers=auth)
    assert result.status_code == 202
    body = result.json()
    # One job for the file, through either of its names.
    assert len(body["queued"]) == 1 and body["queued"][0]["path"] in ("C:/m/cool.safetensors", "C:/m/Pony/cool.safetensors")
    assert [(s["name"], "hash" in s["reason"]) for s in body["skipped"]] == [("nohash.safetensors", True)]
    # Pressing it again queues nothing new: the active job is returned.
    again = client.post("/api/downloads/update-all", headers=auth).json()
    assert [j["id"] for j in again["queued"]] == [body["queued"][0]["id"]]
