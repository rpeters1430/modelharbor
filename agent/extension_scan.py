"""Read-only ComfyUI custom_nodes folder and /object_info scanner (Windows and Linux)."""
import configparser
import os
from pathlib import Path
import requests

DEFAULT_COMFYUI_URL = "http://127.0.0.1:8188"


def discover_custom_nodes_dirs(models_dirs=None):
    """Infer ComfyUI custom_nodes directories from configured or discovered models dirs."""
    dirs = []
    seen = set()
    for m_dir in models_dirs or []:
        candidate = Path(m_dir).parent / "custom_nodes"
        if candidate.is_dir() and not candidate.is_symlink():
            resolved = str(candidate.resolve())
            if resolved not in seen:
                seen.add(resolved)
                dirs.append(str(candidate))
    return dirs


def _git_remote_url(pack_dir: Path):
    cfg_path = pack_dir / ".git" / "config"
    if not cfg_path.is_file():
        return None
    parser = configparser.ConfigParser()
    try:
        parser.read(cfg_path, encoding="utf-8")
    except (OSError, configparser.Error, UnicodeDecodeError):
        return None
    for section in ('remote "origin"',):
        if parser.has_option(section, "url"):
            url = parser.get(section, "url").strip()
            if url.startswith("git@github.com:"):
                url = "https://github.com/" + url[len("git@github.com:"):]
            if url.endswith(".git"):
                url = url[:-4]
            if url.startswith("https://github.com/"):
                return url
    return None


def scan_packs(custom_nodes_dir: Path):
    """List installed custom node pack folders in ComfyUI/custom_nodes."""
    packs = []
    if not custom_nodes_dir.is_dir():
        return packs
    for entry in sorted(custom_nodes_dir.iterdir(), key=lambda p: p.name.casefold()):
        if entry.name.startswith(".") or entry.name == "__pycache__" or entry.name.endswith(".disabled"):
            continue
        if not entry.is_dir() or entry.is_symlink():
            continue
        packs.append({
            "name": entry.name,
            "path": str(entry),
            "repo_url": _git_remote_url(entry),
        })
    return packs


def fetch_object_info(session, comfyui_url=DEFAULT_COMFYUI_URL):
    """Fetch registered ComfyUI node class names from /object_info when ComfyUI is running."""
    url = comfyui_url.rstrip("/") + "/object_info"
    try:
        res = session.get(url, timeout=5)
        res.raise_for_status()
        data = res.json()
    except (requests.RequestException, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    return sorted(str(k) for k in data.keys() if isinstance(k, str) and k)
