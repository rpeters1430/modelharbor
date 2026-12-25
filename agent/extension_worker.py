"""Install dashboard-approved ComfyUI custom node extensions via git clone and ComfyUI's Python."""
import logging
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
import convert_worker
import extension_scan

LOG = logging.getLogger("modelharbor")
SAFE_PACK = re.compile(r"^[A-Za-z0-9._-]{1,120}$")
GITHUB_REPO = re.compile(r"^https://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?/?$")
TORCH_REQ = re.compile(r"^(?:torch|torchvision|torchaudio)(?:\s*[=<>!~;\[]|$)", re.I)
CLONE_TIMEOUT = 600
PIP_TIMEOUT = 1800


def _valid_repo_url(url):
    match = GITHUB_REPO.fullmatch((url or "").strip())
    if not match:
        return None
    return "https://github.com/" + match.group(1)


def _target_root(roots, cfg):
    dirs = cfg.get("comfyui_custom_nodes_dirs") or extension_scan.discover_custom_nodes_dirs(roots)
    for d in dirs:
        p = Path(d)
        if p.is_dir():
            return p
    for root in roots or []:
        parent = Path(root).parent
        if parent.is_dir():
            cn = parent / "custom_nodes"
            cn.mkdir(exist_ok=True)
            return cn
    return None


def _install_requirements(py, req, run):
    """Install requirements.txt into ComfyUI's .venv without replacing existing torch/ROCm wheels."""
    lines = req.read_text(encoding="utf-8", errors="replace").splitlines()
    filtered = [ln for ln in lines if not TORCH_REQ.match(ln.strip())]
    if len(filtered) == len(lines):
        return run([str(py), "-m", "pip", "install", "-r", str(req)],
                   capture_output=True, text=True, timeout=PIP_TIMEOUT)
    if not any(ln.strip() and not ln.strip().startswith("#") for ln in filtered):
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")
    with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8", delete=False) as tmp:
        tmp.write("\n".join(filtered) + "\n")
        tmp_path = Path(tmp.name)
    try:
        return run([str(py), "-m", "pip", "install", "-r", str(tmp_path)],
                   capture_output=True, text=True, timeout=PIP_TIMEOUT)
    finally:
        tmp_path.unlink(missing_ok=True)


def install_extension(job, roots, cfg, run=subprocess.run, which=shutil.which):
    pack_name = (job.get("pack_name") or "").strip()
    if not SAFE_PACK.fullmatch(pack_name) or pack_name in (".", ".."):
        raise ValueError(f"Invalid extension folder name: {pack_name!r}")
    repo_url = _valid_repo_url(job.get("repo_url"))
    if not repo_url:
        raise ValueError("Extension URL must be a valid https://github.com/<owner>/<repo> URL")
    if not which("git"):
        raise ValueError("git is not installed or not on PATH on this PC")
    custom_nodes = _target_root(roots, cfg)
    if custom_nodes is None:
        raise ValueError("No ComfyUI custom_nodes folder found on this PC")
    dest = custom_nodes / pack_name
    if dest.exists():
        raise ValueError(f"Extension folder already exists: {dest}")

    clone = run(["git", "clone", "--depth", "1", repo_url, str(dest)],
                capture_output=True, text=True, timeout=CLONE_TIMEOUT)
    if clone.returncode != 0:
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        raise RuntimeError((clone.stderr or clone.stdout or "git clone failed")[:300])

    note = "Installed. Restart ComfyUI to load the new nodes."
    req = dest / "requirements.txt"
    if req.is_file():
        py = convert_worker.find_python(cfg, roots)
        if py:
            pip = _install_requirements(py, req, run)
            if pip.returncode != 0:
                raise RuntimeError("Cloned, but pip install failed: " + (pip.stderr or pip.stdout or "")[:250])
            note = "Installed with Python requirements. Restart ComfyUI to load the new nodes."
        else:
            note = "Cloned, but ComfyUI Python was not found to install requirements.txt. Restart ComfyUI or install requirements manually."
    return {"installed_path": str(dest), "note": note}


def process_one(session, server, token, agent, roots, cfg):
    base = server.rstrip("/")
    headers = {"X-ModelHarbor-Token": token}
    res = session.get(base + "/api/extensions/next", params={"agent": agent}, headers=headers, timeout=20)
    if res.status_code == 204:
        return False
    res.raise_for_status()
    job = res.json()
    job_id = job["id"]
    try:
        out = install_extension(job, roots, cfg)
        payload = {"agent": agent, "state": "done", **out}
    except Exception as exc:  # noqa: BLE001
        LOG.warning("Extension install failed (%s): %s", job.get("pack_name"), exc)
        payload = {"agent": agent, "state": "failed", "error": str(exc)[:300]}
    session.post(f"{base}/api/extensions/{job_id}/result", headers=headers, json=payload, timeout=30).raise_for_status()
    return True
