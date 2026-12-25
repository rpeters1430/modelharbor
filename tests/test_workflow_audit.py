import json
import sys
from pathlib import Path
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
import workflow_scan

from backend.app import main, workflow_audit
from backend.app.main import app


def test_api_workflow_reports_missing_and_installed():
    workflow = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "models\\\\base.safetensors"}},
        "2": {"class_type": "LoraLoader", "inputs": {"lora_name": "style.safetensors"}},
    }
    inventory = [{"device": "PC:comfyui", "path": "checkpoints/base.safetensors", "name": "base.safetensors"}]
    result = audit(workflow, inventory)
    assert result["total"] == 2
    assert result["missing"] == 1
    assert result["dependencies"][0]["status"] == "possible_match"
    assert result["dependencies"][1]["status"] == "missing"


def test_ui_workflow_and_deduplication():
    workflow = {
        "nodes": [
            {"type": "CheckpointLoaderSimple", "widgets_values": ["base.safetensors"]},
            {"type": "CheckpointLoaderSimple", "widgets_values": ["base.safetensors"]},
        ]
    }
    result = audit(workflow, [{"device": "PC:comfyui", "path": "models/checkpoints/base.safetensors", "name": "base.safetensors"}])
    assert result["total"] == 1
    assert result["missing"] == 0


def test_reject_path_traversal():
    result = audit({"1": {"inputs": {"ckpt_name": "../../secret.safetensors"}}}, [])
    assert result["total"] == 0


def audit(workflow, inventory, device=""):
    return workflow_audit.audit(workflow, inventory, device)


def test_agent_workflow_scan_discovers_and_extracts(tmp_path):
    models_dir = tmp_path / "ComfyUI" / "models"
    models_dir.mkdir(parents=True)
    wf_dir = tmp_path / "ComfyUI" / "user" / "default" / "workflows"
    sub_dir = wf_dir / "flux"
    sub_dir.mkdir(parents=True)

    (wf_dir / "bad.json").write_text("{not valid json", encoding="utf-8")
    (wf_dir / ".hidden.json").write_text('{"nodes": []}', encoding="utf-8")
    (sub_dir / "flux_dev.json").write_text(
        json.dumps({
            "nodes": [
                {
                    "type": "UNETLoader",
                    "widgets_values": ["flux1-dev.safetensors"],
                    "properties": {
                        "models": [{
                            "name": "flux1-dev.safetensors",
                            "url": "https://huggingface.co/black-forest-labs/FLUX.1-dev/resolve/main/flux1-dev.safetensors",
                            "directory": "diffusion_models",
                        }]
                    },
                }
            ],
            "definitions": {
                "subgraphs": [{
                    "nodes": [{"type": "VAELoader", "widgets_values": ["ae.safetensors"]}]
                }]
            },
        }),
        encoding="utf-8",
    )

    dirs = workflow_scan.discover_workflow_dirs([str(models_dir)])
    assert len(dirs) == 1
    assert Path(dirs[0]) == wf_dir

    found = workflow_scan.scan(wf_dir, "pc:comfyui")
    assert len(found) == 1
    wf = found[0]
    assert wf["relative_path"] == "flux/flux_dev.json"
    assert [d["name"] for d in wf["dependencies"]] == ["flux1-dev.safetensors", "ae.safetensors"]
    assert wf["dependencies"][0]["url"].startswith("https://huggingface.co/black-forest-labs/FLUX.1-dev")
    assert wf["dependencies"][0]["directory"] == "diffusion_models"


def test_workflow_inventory_live_audit_and_role_check(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DB", tmp_path / "workflows.sqlite3")
    monkeypatch.setattr(main, "TOKEN", "agent-secret")
    monkeypatch.setattr(main, "DASHBOARD_TOKEN", "dash-secret")
    client = TestClient(app)

    agent_headers = {"X-ModelHarbor-Token": "agent-secret"}
    dash_headers = {"X-ModelHarbor-Token": "dash-secret"}

    wf_payload = {
        "device": "pc:comfyui",
        "workflows": [{
            "device": "pc:comfyui",
            "path": "C:/ComfyUI/user/default/workflows/portrait.json",
            "name": "portrait.json",
            "relative_path": "portrait.json",
            "size_bytes": 512,
            "modified_ns": 1000,
            "dependencies": [
                {"name": "base.safetensors", "kind": "checkpoint", "nodes": ["CheckpointLoaderSimple"]},
                {"name": "detail_lora.safetensors", "kind": "lora", "nodes": ["LoraLoader"]},
            ],
        }],
    }
    # Dashboard token cannot post to agent workflow inventory route
    assert client.post("/api/workflows/inventory", headers=dash_headers, json=wf_payload).status_code == 403
    res = client.post("/api/workflows/inventory", headers=agent_headers, json=wf_payload)
    assert res.status_code == 200
    assert res.json()["count"] == 1

    # Initially both models are missing
    listed = client.get("/api/workflows", headers=dash_headers)
    assert listed.status_code == 200
    workflows = listed.json()["workflows"]
    assert len(workflows) == 1
    assert workflows[0]["total"] == 2
    assert workflows[0]["missing"] == 2

    # Install one model on pc:comfyui and re-check live audit
    inv = client.post("/api/inventory", headers=agent_headers, json={
        "device": "pc:comfyui",
        "models": [{
            "device": "pc:comfyui",
            "path": "checkpoints/base.safetensors",
            "name": "base.safetensors",
            "kind": "checkpoint",
            "size_bytes": 1000,
            "modified_ns": 1000,
        }],
    })
    assert inv.status_code == 200

    listed2 = client.get("/api/workflows", headers=dash_headers)
    wf2 = listed2.json()["workflows"][0]
    assert wf2["missing"] == 1
    assert wf2["dependencies"][0]["status"] == "installed"
    assert wf2["dependencies"][1]["status"] == "missing"


def test_workflow_candidates_resolves_hf_and_civitai(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DB", tmp_path / "candidates.sqlite3")
    monkeypatch.setattr(main, "TOKEN", "test-token")
    monkeypatch.setattr(main, "DASHBOARD_TOKEN", "")
    client = TestClient(app)
    headers = {"X-ModelHarbor-Token": "test-token"}

    def fake_list_hf(repo):
        if repo == "black-forest-labs/FLUX.1-dev":
            return {
                "repository": repo,
                "files": [{"path": "flux1-dev.safetensors", "name": "flux1-dev.safetensors", "size_bytes": 23_000_000_000, "sha256": "a" * 64}],
            }
        return {"repository": repo, "files": []}

    def fake_civitai(query, model_type, base_model, sort, cursor, shas, get=None, hw=None, host=None):
        return {
            "items": [{
                "id": 42,
                "name": "Flux Dev Mirror",
                "url": "https://civitai.com/models/42",
                "versions": [{
                    "id": 99,
                    "name": "v1.0",
                    "base_model": "Flux.1 D",
                    "files": [{
                        "id": 777,
                        "name": "flux1-dev.safetensors",
                        "size_bytes": 23_000_000_000,
                        "folder": "diffusion_models/Flux",
                        "primary": True,
                        "on_pc": False,
                        "fit": None,
                    }],
                }],
            }]
        }

    def fake_hf_search(query, kind, sort, get=None, base="", author=""):
        return {"items": []}

    monkeypatch.setattr(workflow_audit, "list_model_files", fake_list_hf)
    monkeypatch.setattr(workflow_audit.browse, "search_civitai", fake_civitai)
    monkeypatch.setattr(workflow_audit.browse, "search_huggingface", fake_hf_search)

    res = client.get(
        "/api/workflows/candidates",
        params={
            "name": "flux1-dev.safetensors",
            "kind": "diffusion",
            "url": "https://huggingface.co/black-forest-labs/FLUX.1-dev/resolve/main/flux1-dev.safetensors",
        },
        headers=headers,
    )
    assert res.status_code == 200
    data = res.json()
    assert data["default_folder"] == "diffusion_models"
    assert len(data["candidates"]) == 2
    assert all(c["exact_name_match"] for c in data["candidates"])
    providers = {c["provider"] for c in data["candidates"]}
    assert providers == {"huggingface", "civitai"}
