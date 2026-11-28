"""llama-server in router mode: inventory, downloads and deletes through its API, and model picks."""
import sqlite3
import sys
from pathlib import Path
import pytest
import requests
from fastapi import HTTPException
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
import download_worker
import llamaserver_scan
import modelharbor_agent
from backend.app import browse, fit, gguf_select, llamaserver
from tests.test_api import app  # sets the test token before main is imported

URL = "http://gpu-box:8080"
MODEL = "ggml-org/gemma-3-4b-it-GGUF:Q4_K_M"
HEADERS = {"X-ModelHarbor-Token": "test-token"}
GB = fit.GB


class Response:
    def __init__(self, body=None, status=200):
        self.body, self.status_code = body, status

    def json(self):
        if self.body is None:
            raise ValueError("not JSON")
        return self.body


def entry(mid=MODEL, value="unloaded", source="cache", **extra):
    return {"id": mid, "status": {"value": value}, "source": source, "can_remove": source == "cache", **extra}


class Router:
    """GET /models answers from a script of lists (the last one repeats); an exception in it is raised."""
    def __init__(self, *lists, post=None, delete=None):
        self.lists, self.calls = list(lists), []
        self.post_response, self.delete_response = post or Response({"success": True}), delete or Response({"success": True})

    def get(self, url, **kwargs):
        assert url == URL + "/models"
        current = self.lists.pop(0) if len(self.lists) > 1 else self.lists[0]
        if isinstance(current, Exception):
            raise current
        return current if isinstance(current, Response) else Response({"data": current})

    def post(self, url, json=None, **kwargs):
        self.calls.append(("POST", url, json))
        return self.post_response

    def delete(self, url, params=None, **kwargs):
        self.calls.append(("DELETE", url, params))
        return self.delete_response


def test_collect_lists_the_routers_models():
    router = Router([entry(value="loaded", meta={"size": 2_500_000_000, "n_ctx_train": 131072}),
                     entry("local", source="models_dir"),
                     {**entry("mine", source="preset"), "status": {"value": "unloaded", "failed": True}}])
    (loaded, local, preset), vram = llamaserver_scan.collect(router, URL + "/v1/", "pc:llamaserver")
    assert vram is None
    assert (loaded["path"], loaded["kind"], loaded["size_bytes"], loaded["checkpoint"]) == (
        "llamaserver://" + MODEL, "llamaserver/gguf", 2_500_000_000, MODEL)
    assert loaded["runtime_meta"] == {"runtime": "llamaserver", "model_id": MODEL, "status": "loaded", "source": "cache",
                                      "can_remove": True, "estimated_size": None, "context_length": 131072}
    assert local["runtime_meta"]["can_remove"] is False and preset["runtime_meta"]["status"] == "failed"
    # A file already listed from the same server's models folder is not listed twice.
    assert llamaserver_scan.collect(Router([entry("LOCAL", source="models_dir")]), URL, "d", ["local"]) == ([], None)


def memory(*gpus, host=250_000_000):
    """A model's memory report, as llama.cpp b12823 writes it."""
    devices = [{"kind": "device", "name": name, "model": model, "context": 9, "compute": 9, "total": total, "free": 1}
               for name, model, total in gpus]
    report = {"n_ctx": 4096, "devices": devices + [{"kind": "host", "name": "Host", "model": host, "context": 0, "compute": 9}]}
    return {"status": "measured", "min": report, "max": report, "effective": None}


def test_collect_reads_the_memory_report():
    router = Router([entry(memory=memory(("CUDA0", 4_000_000_000, 24 * GB), ("CUDA1", 2_000_000_000, 12 * GB))),
                     entry("b", memory=memory(("CUDA0", 1_000_000_000, 24 * GB))),
                     entry("c", memory={"status": "unmeasured", "min": None, "max": None, "effective": None}),
                     entry("d", memory={"min": {"devices": [7, {"kind": "device", "name": "CUDA0", "total": "x", "model": True}]}})])
    records, vram = llamaserver_scan.collect(router, URL, "d")
    assert vram == 36 * GB  # each GPU once
    assert [r["runtime_meta"]["estimated_size"] for r in records] == [6_250_000_000, 1_250_000_000, None, None]
    assert all(r["size_bytes"] == 0 for r in records)


def test_unknown_ram_is_not_called_too_big():
    note = fit.rate_llm("m.gguf", 30 * GB, {"vram_bytes": 16 * GB}, "llama-server")["note"]
    assert "system RAM is unknown" in note
    assert "Too big" in fit.rate_llm("m.gguf", 90 * GB, {"vram_bytes": 16 * GB, "ram_bytes": 16 * GB})["note"]


@pytest.mark.parametrize("answer, reason", [
    (Response({"error": {"message": "Invalid API Key"}}, 401), "LLAMASERVER_API_KEY"),
    (Response({"data": [{"id": "only-model"}]}), "router mode"),
    (Response({"hello": 1}), "llamaserver_url"), (Response(None), "llamaserver_url"),
    (Response({"error": {"message": "Loading model"}}, 503), "Loading model")])
def test_collect_explains_why_it_could_not_list(answer, reason):
    with pytest.raises(ValueError, match=reason):
        llamaserver_scan.collect(Router(answer), URL, "d")


def test_url_and_key(monkeypatch):
    for bad in ("http://user:pw@host", "file:///x", "http://host/?a=b", ""):
        with pytest.raises(ValueError):
            llamaserver_scan.api_root(bad)
    monkeypatch.delenv("LLAMASERVER_API_KEY", raising=False)
    monkeypatch.setenv("LLAMACPP_API_KEY", "folder")
    assert llamaserver_scan.auth_headers() == {"Authorization": "Bearer folder"}
    monkeypatch.setenv("LLAMASERVER_API_KEY", "router")
    assert llamaserver_scan.auth_headers() == {"Authorization": "Bearer router"}


def run_download(router, events=(), **kwargs):
    """Drive a download with scripted events, two seconds apart."""
    time, reports = [0.0], []

    def stream(session, base):
        yield from events
        while True:
            yield None

    def clock():
        time[0] += 2
        return time[0]
    result = llamaserver_scan.download(router, URL, MODEL, lambda done, ref=None: reports.append((done, ref)),
                                       events=stream, clock=clock, **kwargs)
    return result, reports


def progress(**files):
    return {"model": MODEL, "event": "download_progress",
            "data": {"progress": {name: {"done": done, "total": 100} for name, done in files.items()}}}


def test_download_reports_progress_until_the_model_is_listed():
    router = Router([], *[[entry(value="downloading")]] * 4, [entry()])
    result, reports = run_download(router, [progress(model=10), progress(model=40, mmproj=5),
                                            {"model": "other", "data": {"progress": {"x": {"done": 999}}}}] * 4,
                                   expected_bytes=100)
    assert result == MODEL and router.calls == [("POST", URL + "/models", {"model": MODEL})]
    assert reports[0] == (0, "started") and reports[-1] == (100, "started")
    assert (45, "started") in reports and max(done for done, _ in reports) == 100


def test_download_joins_one_already_running_and_finds_the_listed_name():
    router = Router([entry(value="downloading")], [entry(MODEL.replace("Q4_K_M", "q4_k_m"))])
    assert run_download(router, resuming=True)[0].endswith("q4_k_m") and router.calls == []
    # It finished while the agent was restarting.
    assert run_download(Router([entry()]), resuming=True)[0] == MODEL
    with pytest.raises(ValueError, match="already has"):
        run_download(Router([entry()]))


def test_incomplete_download_is_resumed_and_failures_are_explained():
    router = Router([entry(value="incomplete")], [entry()])
    run_download(router)
    assert router.calls  # asked the server to resume it
    with pytest.raises(ValueError, match="before it finished"):
        run_download(Router([], [entry(value="incomplete")]))
    with pytest.raises(ValueError, match="HF_TOKEN"):
        run_download(Router([], []))
    with pytest.raises(ValueError, match="stopped responding"):
        run_download(Router([], requests.ConnectionError("down")))
    with pytest.raises(ValueError, match="resolves no file"):
        run_download(Router([], post=Response({"error": {"message": "model 'x' resolves no file to download"}}, 400)))
    # A server that restarts for a moment does not fail the download.
    assert run_download(Router([], requests.ConnectionError("restart"), [entry()]))[0] == MODEL
    with pytest.raises(ValueError, match="repository and quant"):
        llamaserver_scan.download(Router([]), URL, "../x:y&z", lambda *a: None)


def test_delete_only_removes_cached_models():
    router = Router([entry()])
    llamaserver_scan.delete(router, URL, {"model_id": MODEL})
    assert router.calls == [("DELETE", URL + "/models", {"model": MODEL})]
    for router, reason in ((Router([entry(source="models_dir")]), "download cache"), (Router([]), "no longer lists"),
                           (Router([entry()], delete=Response({"success": False})), "did not confirm")):
        with pytest.raises(ValueError, match=reason):
            llamaserver_scan.delete(router, URL, {"model_id": MODEL})
    with pytest.raises(ValueError):
        llamaserver_scan.delete(Router([entry()]), URL, {})


def files(*specs):
    return [{"path": p, "name": p.rsplit("/", 1)[-1], "size_bytes": int(s * GB), "sha256": "a" * 64} for p, s in specs]


def test_only_files_whose_quant_names_them_are_offered():
    listing = gguf_select.annotate(files(
        ("M-Q4_K_M.gguf", 4), ("M-UD-Q4_K_XL.gguf", 5), ("M-IQ4_XS.gguf", 3), ("mmproj-F16.gguf", 1), ("M-F16.gguf", 16),
        ("M.imatrix.gguf", 1), ("a/M-Q8_0.gguf", 8), ("b/M-Q8_0.gguf", 8), ("M-UD-Q2_K.gguf", 2), ("M-Q2_K.gguf", 2),
        ("M-balanced.gguf", 4), ("M-1.75bpw.gguf", 2)))
    tags = {f["path"]: f["llamaserver"]["tag"] for f in listing if f.get("llamaserver")}
    # Two Q8_0 and two Q2_K files: the server would take the first, whichever was clicked.
    assert tags == {"M-Q4_K_M.gguf": "Q4_K_M", "M-UD-Q4_K_XL.gguf": "Q4_K_XL", "M-IQ4_XS.gguf": "IQ4_XS", "M-F16.gguf": "F16"}
    for path in ("a/M-Q8_0.gguf", "mmproj-F16.gguf"):
        with pytest.raises(HTTPException):
            llamaserver.model_name("o/r", listing, path)


def test_split_models_count_as_one_download():
    split = files(*[(f"Q4_K_M/Big-Q4_K_M-0000{i}-of-00003.gguf", 10) for i in (1, 2, 3)], ("Big-Q2_K.gguf", 12))
    assert llamaserver.model_name("o/r", split, split[0]["path"]) == ("o/r:Q4_K_M", 30 * GB)
    with pytest.raises(HTTPException):
        llamaserver.model_name("o/r", split, split[1]["path"])
    with pytest.raises(HTTPException):  # a part is missing upstream
        llamaserver.model_name("o/r", split[:2], split[0]["path"])
    whole = split + files(("Q4_K_M/Big-Q4_K_M.gguf", 30))  # the same quant, also as one file
    assert llamaserver.model_name("o/r", whole, whole[-1]["path"]) == ("o/r:Q4_K_M", 30 * GB)
    with pytest.raises(HTTPException):
        llamaserver.model_name("o/r", whole, split[0]["path"])
    big, small = {"vram_bytes": 48 * GB, "ram_bytes": 64 * GB}, {"vram_bytes": 24 * GB, "ram_bytes": 32 * GB}
    for hw, expected in ((big, split[0]["path"]), (small, "Big-Q2_K.gguf")):  # rated as 30 GB, not 10
        fit.annotate_listing({"files": split}, None, runtime_hw={"llamaserver": hw})
        assert fit.recommended_gguf(split, "llamaserver")["path"] == expected


def test_picks_rank_what_fits_first_and_skip_repeats():
    def item(repo, **extra):
        return {"id": repo, "url": "u", "downloads": 1, "likes": 1, "pipeline_tag": "text-generation", "gated": False,
                "tags": [], **extra}
    repos = {"a/Huge-GGUF": files(("Huge-Q4_K_M.gguf", 40)), "b/Small-GGUF": files(("Small-Q4_K_M.gguf", 4), ("Small-Q8_0.gguf", 8)),
             "c/Small-GGUF": files(("Small-Q4_K_M.gguf", 4)), "z/Small-GGUF": files(("Small-Q4_K_M.gguf", 4)), "d/Gone-GGUF": None}

    def list_files(repo):
        if repos[repo] is None:
            raise HTTPException(404, "gone")
        return {"files": repos[repo]}

    def search(query, kind, sort, author):
        if author == "bartowski":  # its upload of the same model ranks lower, so it is left out
            return {"items": [item("d/Gone-GGUF"), item("d/Gone-GGUF"), item("z/Small-GGUF", tags=["base_model:quantized:x/Small"])]}
        if author != "unsloth":
            return {"items": []}
        return {"items": [item("a/Huge-GGUF"), item("b/Small-GGUF", tags=["base_model:quantized:x/Small"]),
                          item("d/Gone-GGUF"), item("c/Small-GGUF", tags=["base_model:quantized:x/Small"]),
                          item("e/Gated", gated=True)]}
    hw = {"gpu": "RTX", "vram_bytes": 16 * GB, "ram_bytes": 64 * GB}
    result = llamaserver.picks("chat", "llamaserver", hw, 8192, list_files, search=search)
    assert [(i["id"], i["file"]["name"]) for i in result["items"]] == [
        ("b/Small-GGUF", "Small-Q8_0.gguf"), ("a/Huge-GGUF", "Huge-Q4_K_M.gguf")]
    assert result["rated"] and "llamaserver" not in repos["b/Small-GGUF"][0]  # the cached listing is left alone
    unknown = llamaserver.picks("chat", "llamaserver", None, 8192, list_files, search=search)
    assert unknown["items"][1]["file"]["name"] == "Small-Q4_K_M.gguf" and not unknown["rated"]
    with pytest.raises(HTTPException):
        llamaserver.picks("nope", "llamaserver", hw, 8192, list_files, search=search)
    urls = []
    browse.search_huggingface("", "llm", "Trending", get=lambda url: urls.append(url))
    assert "pipeline_tag=text-generation" in urls[0] and "filter=gguf" in urls[0]
    browse.search_huggingface("", "llm", "Trending", get=lambda url: urls.append(url), author="unsloth")
    assert "author=unsloth" in urls[1]


@pytest.fixture
def client(tmp_path, monkeypatch):
    from backend.app import main
    monkeypatch.setattr(main, "DB", tmp_path / "router.sqlite3")
    monkeypatch.setattr(main, "list_model_files", lambda repo: {"files": files(("gemma-3-4b-it-Q4_K_M.gguf", 2.5))})
    return TestClient(app)


def record(status="unloaded", can_remove=True, size=0):
    return {"device": "pc:llamaserver", "path": "llamaserver://" + MODEL, "name": MODEL, "kind": "llamaserver/gguf",
            "size_bytes": size, "modified_ns": 0,
            "runtime_meta": {"model_id": MODEL, "status": status, "can_remove": can_remove}}


def post(client, path, body):
    return client.post(path, headers=HEADERS, json=body)


def beat(client, **info):
    body = {"device": "pc", "comfyui_count": 0, "llamacpp_count": 0, "llamaserver_count": 1,
            "llamaserver": {"status": "connected", "host": "gpu-box", **info}}
    assert post(client, "/api/agents/heartbeat", body).status_code == 200


def test_download_view_load_and_delete_through_the_api(client):
    beat(client, vram_bytes=24 * GB)
    body = {"agent": "pc", "provider": "llamaserver", "repository": "ggml-org/gemma-3-4b-it-GGUF",
            "remote_path": "gemma-3-4b-it-Q4_K_M.gguf"}
    job = post(client, "/api/downloads/new", body).json()
    assert (job["provider"], job["device"], job["file_name"], job["source_ref"]) == (
        "llamaserver", "pc:llamaserver", MODEL, "llamaserver:" + MODEL)
    assert post(client, "/api/downloads/new", body).json()["id"] == job["id"]
    assert post(client, "/api/downloads/new", {**body, "remote_path": "x.gguf"}).status_code == 404
    claimed = client.get("/api/downloads/next", headers=HEADERS, params={"agent": "pc"}).json()["job"]
    assert (claimed["file_name"], claimed["expected_sha"]) == (MODEL, None)
    done = post(client, f"/api/downloads/{job['id']}/result",
                {"agent": "pc", "sha256": None, "error": None, "result_path": "llamaserver://" + MODEL})
    assert done.json()["state"] == "done"
    from backend.app import downloads, main
    with sqlite3.connect(main.DB) as db, pytest.raises(HTTPException):  # the server owns its files
        downloads.request_cleanup(db, job["id"])

    # The server reports no size for a model that isn't loaded, so the download's size is used.
    post(client, "/api/inventory", {"device": "pc:llamaserver", "models": [record()]})
    [model] = client.get("/api/models", headers=HEADERS).json()
    assert model["size_bytes"] == int(2.5 * GB) and model["physical_device"] == "pc"
    post(client, "/api/inventory", {"device": "pc:llamaserver", "models": [record("loaded", size=777)]})
    post(client, "/api/inventory", {"device": "pc:llamaserver", "models": [record()]})
    assert client.get("/api/models", headers=HEADERS).json()[0]["size_bytes"] == 777

    target = {"device": "pc:llamaserver", "path": "llamaserver://" + MODEL}
    assert post(client, "/api/llamaserver/actions", {**target, "action": "unload"}).status_code == 409
    action = post(client, "/api/llamaserver/actions", {**target, "action": "load"}).json()
    assert (action["provider"], action["file_name"]) == ("llamaserver-load", MODEL)
    assert client.get("/api/downloads/next", headers=HEADERS, params={"agent": "pc"}).json()["job"]["id"] == action["id"]

    delete = post(client, "/api/models/delete", target).json()
    assert post(client, "/api/models/delete", target).json()["id"] == delete["id"]
    job = client.get("/api/deletes/next", headers=HEADERS, params={"agent": "pc"}).json()["job"]
    assert (job["device"], job["runtime_meta"]) == ("pc:llamaserver", {"model_id": MODEL})
    post(client, f"/api/deletes/{job['id']}/result", {"agent": "pc", "error": None})
    assert client.get("/api/models", headers=HEADERS).json() == []


def test_an_estimated_size_never_replaces_an_exact_one(client):
    def shown(size=0, estimate=500):
        model = record(size=size)
        model["runtime_meta"]["estimated_size"] = estimate
        post(client, "/api/inventory", {"device": "pc:llamaserver", "models": [model]})
        [model] = client.get("/api/models", headers=HEADERS).json()
        return model["size_bytes"], bool(model["runtime_meta"].get("size_estimated"))

    beat(client)
    assert shown() == (500, True)
    assert shown(estimate=510) == (510, True)  # an earlier estimate is not kept as if it were exact
    assert shown(size=777) == (777, False)
    assert shown() == (777, False)
    assert shown(estimate="x") == (777, False)


def test_a_model_outside_the_cache_cannot_be_deleted(client):
    beat(client)
    post(client, "/api/inventory", {"device": "pc:llamaserver", "models": [record(can_remove=False)]})
    res = post(client, "/api/models/delete", {"device": "pc:llamaserver", "path": "llamaserver://" + MODEL})
    assert res.status_code == 409 and "cache" in res.json()["detail"]


def test_an_unreachable_server_hides_its_models(client):
    beat(client)
    post(client, "/api/inventory", {"device": "pc:llamaserver", "models": [record()]})
    post(client, "/api/agents/heartbeat", {"device": "pc", "comfyui_count": 0,
                                           "llamaserver": {"status": "unavailable", "error": "refused"}})
    assert client.get("/api/models", headers=HEADERS).json() == []
    [agent] = client.get("/api/agents", headers=HEADERS).json()
    assert agent["llamaserver"]["error"] == "refused"
    res = post(client, "/api/llamaserver/actions",
               {"device": "pc:llamaserver", "path": "llamaserver://" + MODEL, "action": "load"})
    assert res.status_code == 409
    beat(client)
    assert len(client.get("/api/models", headers=HEADERS).json()) == 1


def test_old_database_gains_the_heartbeat_columns(tmp_path, monkeypatch):
    from backend.app import main
    path = tmp_path / "old.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE agent_heartbeats (device TEXT PRIMARY KEY, last_seen INTEGER NOT NULL, "
                   "comfyui_count INTEGER NOT NULL, ollama_count INTEGER)")
        db.execute("INSERT INTO agent_heartbeats VALUES ('pc',1,0,NULL)")
    monkeypatch.setattr(main, "DB", path)
    [agent] = TestClient(app).get("/api/agents", headers=HEADERS).json()
    assert agent["llamaserver"] is None and agent["llamaserver_count"] is None


class Nas:
    """Hands out one job and records the result; everything else goes to the router."""
    def __init__(self, job, router):
        self.job, self.router, self.results = job, router, []

    def get(self, url, **kwargs):
        if not url.startswith("http://nas"):
            return self.router.get(url, **kwargs)
        job = self.job
        return type("R", (), {"raise_for_status": lambda self: None, "json": lambda self: {"job": job}})()

    def post(self, url, json=None, **kwargs):
        if not url.startswith("http://nas"):
            return self.router.post(url, json=json, **kwargs)
        self.results.append(json)
        return type("R", (), {"raise_for_status": lambda self: None})()

    def delete(self, url, **kwargs):
        return self.router.delete(url, **kwargs)


def test_agent_runs_jobs_only_when_enabled():
    job = {"id": "1", "provider": "llamaserver-load", "file_name": MODEL, "runtime_job_id": None}
    nas = Nas(job, Router([entry()]))
    download_worker.process_one(nas, "http://nas", "t", "pc", [], "", llamaserver_url=URL, llamaserver_enabled=True)
    assert nas.results[-1]["error"] is None and nas.results[-1]["result_path"] == "llamaserver://" + MODEL
    assert nas.router.calls == [("POST", URL + "/models/load", {"model": MODEL})]
    off = Nas(job, Router([entry()]))
    download_worker.process_one(off, "http://nas", "t", "pc", [], "", llamaserver_url=URL)
    assert "disabled" in off.results[-1]["error"] and off.router.calls == []
    job = {"id": "2", "device": "pc:llamaserver", "paths": ["llamaserver://" + MODEL], "sha256": "",
           "runtime_meta": {"model_id": MODEL}}
    for enabled in (True, False):
        nas = Nas(job, Router([entry()]))
        download_worker.process_delete(nas, "http://nas", "t", "pc", [], llamaserver_url=URL, llamaserver_enabled=enabled)
        assert bool(nas.router.calls) is enabled and (nas.results[-1]["error"] is None) is enabled


def test_remote_hardware_comes_from_the_config():
    hardware = modelharbor_agent.llamaserver_hardware
    assert hardware({"llamaserver_vram_gb": 24, "llamaserver_ram_gb": 64, "llamaserver_gpu": " RTX 4090 "}) == {
        "vram_bytes": 24 * GB, "ram_bytes": 64 * GB, "gpu": "RTX 4090"}
    assert hardware({"llamaserver_vram_gb": 0, "llamaserver_ram_gb": "lots"}) == {}
