import json
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
import extension_scan
import extension_worker
import workflow_scan

from backend.app import extensions, main
from backend.app.main import app


def test_extension_scan_reads_git_origin_and_skips_disabled(tmp_path):
    cn = tmp_path / "ComfyUI" / "custom_nodes"
    vhs = cn / "ComfyUI-VideoHelperSuite"
    (vhs / ".git").mkdir(parents=True)
    (vhs / ".git" / "config").write_text(
        '[remote "origin"]\n\turl = https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git\n',
        encoding="utf-8",
    )
    (cn / "old.disabled").mkdir()
    (cn / "__pycache__").mkdir()

    packs = extension_scan.scan_packs(cn)
    assert len(packs) == 1
    assert packs[0]["name"] == "ComfyUI-VideoHelperSuite"
    assert packs[0]["repo_url"] == "https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite"


def test_extension_worker_installs_and_runs_pip(tmp_path, monkeypatch):
    models_dir = tmp_path / "ComfyUI" / "models"
    models_dir.mkdir(parents=True)
    cn = tmp_path / "ComfyUI" / "custom_nodes"
    cn.mkdir()
    py = tmp_path / "ComfyUI" / ".venv" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text("", encoding="utf-8")

    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        if cmd[0] == "git":
            dest = Path(cmd[-1])
            dest.mkdir(parents=True)
            (dest / "requirements.txt").write_text("einops\n", encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    res = extension_worker.install_extension(
        {"pack_name": "ComfyUI-VideoHelperSuite", "repo_url": "https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite"},
        [str(models_dir)],
        {},
        run=fake_run,
        which=lambda name: "/usr/bin/git",
    )
    assert "Restart ComfyUI" in res["note"]
    assert calls[0][:3] == ["git", "clone", "--depth"]
    assert calls[1][1:4] == ["-m", "pip", "install"]


def test_extension_worker_preserves_rocm_torch_wheels(tmp_path):
    models_dir = tmp_path / "ComfyUI" / "models"
    models_dir.mkdir(parents=True)
    (tmp_path / "ComfyUI" / "custom_nodes").mkdir()
    py = tmp_path / ".venv" / "Scripts" / "python.exe"
    py.parent.mkdir(parents=True)
    py.write_text("", encoding="utf-8")

    pip_reqs = []

    def fake_run(cmd, **kwargs):
        if cmd[0] == "git":
            dest = Path(cmd[-1])
            dest.mkdir(parents=True)
            (dest / "requirements.txt").write_text("torch>=2.5.0\ntorchvision\neinops\n", encoding="utf-8")
        elif "pip" in cmd:
            pip_reqs.append(Path(cmd[-1]).read_text(encoding="utf-8"))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    extension_worker.install_extension(
        {"pack_name": "ComfyUI-Test", "repo_url": "https://github.com/owner/ComfyUI-Test"},
        [str(models_dir)], {}, run=fake_run, which=lambda _: "git",
    )
    assert len(pip_reqs) == 1
    assert "einops" in pip_reqs[0]
    assert "torch" not in pip_reqs[0]


def test_extension_worker_rejects_unsafe_url_and_existing_dir(tmp_path):
    cn = tmp_path / "ComfyUI" / "custom_nodes"
    (cn / "existing").mkdir(parents=True)
    models = tmp_path / "ComfyUI" / "models"
    models.mkdir()

    with pytest.raises(ValueError, match="valid https://github.com"):
        extension_worker.install_extension(
            {"pack_name": "bad", "repo_url": "https://evil.example.com/foo/bar"},
            [str(models)], {}, which=lambda _: "/usr/bin/git",
        )
    with pytest.raises(ValueError, match="already exists"):
        extension_worker.install_extension(
            {"pack_name": "existing", "repo_url": "https://github.com/owner/existing"},
            [str(models)], {}, which=lambda _: "/usr/bin/git",
        )


def test_backend_extension_audit_and_job_lifecycle(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DB", tmp_path / "ext.sqlite3")
    monkeypatch.setattr(main, "TOKEN", "agent-secret")
    monkeypatch.setattr(main, "DASHBOARD_TOKEN", "dash-secret")
    monkeypatch.setattr(extensions, "_NODE_MAP_CACHE", {"ts": 0.0, "map": {}})

    fake_map = json.dumps({
        "https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite": [
            ["VHS_VideoCombine", "VHS_LoadVideo"],
            {"title_aux": "Video Helper Suite"},
        ],
    })
    monkeypatch.setattr(extensions, "fetch", lambda url: fake_map)
    # Also ensure workflow_audit calls extensions.audit_nodes with our cached/stubbed map
    extensions.load_node_map(get=lambda url: fake_map)

    client = TestClient(app)
    agent_h = {"X-ModelHarbor-Token": "agent-secret"}
    dash_h = {"X-ModelHarbor-Token": "dash-secret"}

    # Agent reports installed packs (empty) and core node types from /object_info
    r = client.post("/api/extensions/inventory", headers=agent_h, json={
        "device": "pc:comfyui",
        "packs": [],
        "node_types": ["KSampler", "CheckpointLoaderSimple"],
    })
    assert r.status_code == 200

    # Agent reports a workflow that uses VHS_VideoCombine
    wf_nodes = workflow_scan.extract_node_types({
        "nodes": [
            {"type": "KSampler"},
            {"type": "VHS_VideoCombine"},
        ]
    })
    client.post("/api/workflows/inventory", headers=agent_h, json={
        "device": "pc:comfyui",
        "workflows": [{
            "device": "pc:comfyui",
            "path": "C:/ComfyUI/user/default/workflows/video.json",
            "name": "video.json",
            "relative_path": "video.json",
            "size_bytes": 100,
            "modified_ns": 100,
            "dependencies": [],
            "node_types": wf_nodes,
        }],
    })

    listed = client.get("/api/workflows", headers=dash_h).json()["workflows"]
    assert len(listed) == 1
    assert listed[0]["missing_extension_count"] == 1
    ext = listed[0]["missing_extensions"][0]
    assert ext["pack_name"] == "ComfyUI-VideoHelperSuite"
    assert ext["nodes"] == ["VHS_VideoCombine"]

    # Dashboard queues install; agent claims and finishes it
    assert client.post("/api/extensions/install", headers=agent_h, json={
        "agent": "pc", "repo_url": ext["repo_url"], "pack_name": ext["pack_name"],
    }).status_code == 403
    job = client.post("/api/extensions/install", headers=dash_h, json={
        "agent": "pc", "repo_url": ext["repo_url"], "pack_name": ext["pack_name"],
    }).json()
    assert job["state"] == "queued"

    claimed = client.get("/api/extensions/next", params={"agent": "pc"}, headers=agent_h).json()
    assert claimed["id"] == job["id"]
    assert claimed["state"] == "running"

    done = client.post(f"/api/extensions/{job['id']}/result", headers=agent_h, json={
        "agent": "pc", "state": "done", "installed_path": "C:/ComfyUI/custom_nodes/ComfyUI-VideoHelperSuite",
        "note": "Installed. Restart ComfyUI to load the new nodes.",
    }).json()
    assert done["state"] == "done"


def test_notes_and_subgraphs_are_not_missing_extensions_or_models():
    from backend.app import workflow_audit
    note = "## Models\n- some_model.safetensors"
    data = {"nodes": [{"type": "MarkdownNote", "widgets_values": [note]}, {"type": "Reroute"},
                      {"type": "c291ceec-b98f-4751-9d0b-7bc288f27b30"}],
            "definitions": {"subgraphs": [{"id": "c291ceec-b98f-4751-9d0b-7bc288f27b30",
                                           "nodes": [{"type": "MissingNode"}]}]}}
    assert workflow_scan.extract_node_types(data) == [{"type": "MissingNode"}]
    assert workflow_scan.extract_dependencies(data) == []
    assert workflow_audit.extract_dependencies(data) == []

    db = sqlite3.connect(":memory:")
    extensions.ensure_tables(db)
    extensions.save_inventory(db, "pc:comfyui", [], ["KSampler"])
    catalogue = json.dumps({"https://github.com/someone/unrelated-pack": [["MarkdownNote"], {}]})
    extensions._NODE_MAP_CACHE.update(ts=0.0, map={})
    try:
        found = extensions.audit_nodes(db, "pc", workflow_audit.extract_node_types(data), get=lambda url: catalogue)
    finally:
        extensions._NODE_MAP_CACHE.update(ts=0.0, map={})
    assert found["missing_extensions"] == []
    assert found["unrecognized_nodes"] == ["MissingNode"]
