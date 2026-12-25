"""Background inventory sync and dashboard job worker for Windows and Linux PCs. Standard library + requests."""
import argparse
import json
import logging
import os
import socket
import threading
import time
from pathlib import Path
import requests
from scan import scan
import workflow_scan
import extension_scan
import extension_worker
from ollama_scan import collect
import lemonade_scan
import lmstudio_scan
import unsloth_scan
import llamacpp_scan
import llamaswap
import llamaserver_scan
from hash_worker import process_one
from hash_cache import fill_hashes
from hardware import detect as detect_hardware
import download_worker
import convert_worker
import benchmark_worker
import config_worker
from status import NullReporter, Reporter, acquire_lock, release_lock

LOG = logging.getLogger("modelharbor")


def config_dir():
    """%APPDATA%\\ModelHarbor on Windows, $XDG_CONFIG_HOME/ModelHarbor (~/.config/ModelHarbor) elsewhere."""
    if os.name == "nt":
        return Path(os.environ.get("APPDATA", str(Path.home()))) / "ModelHarbor"
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "ModelHarbor"

DEFAULT_CONFIG = config_dir() / "agent.json"

def discover_roots(home=None):
    """Find common model roots; custom installs should be set in config."""
    home = home or Path.home()
    candidates = [home / "ComfyUI" / "models",
                  home / "Documents" / "ComfyUI" / "models",
                  home / "AppData" / "Roaming" / "ComfyUI" / "models"]
    # Linux installs are usually a git clone one folder down, such as ~/AI/ComfyUI or ~/src/ComfyUI.
    candidates += sorted(home.glob("*/ComfyUI/models"))
    roots = []
    for root in candidates:
        if root.is_dir() and str(root) not in roots:
            roots.append(str(root))
    return roots

def load_config(path):
    if not path.exists():
        raise SystemExit(f"Missing config: {path}. Copy agent/config.example.json and edit paths.")
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if not cfg.get("server", "").startswith(("http://", "https://")):
        raise SystemExit("Config server must be an http(s) URL")
    return cfg

def post_inventory(session, server, token, device, models):
    response = session.post(server.rstrip("/") + "/api/inventory",
        headers={"X-ModelHarbor-Token": token},
        json={"device": device, "models": models}, timeout=120)
    response.raise_for_status()

def post_workflows(session, server, token, device, workflows):
    response = session.post(server.rstrip("/") + "/api/workflows/inventory",
        headers={"X-ModelHarbor-Token": token},
        json={"device": device, "workflows": workflows}, timeout=60)
    response.raise_for_status()

def post_extensions(session, server, token, device, packs, node_types):
    response = session.post(server.rstrip("/") + "/api/extensions/inventory",
        headers={"X-ModelHarbor-Token": token},
        json={"device": device, "packs": packs, "node_types": node_types}, timeout=60)
    response.raise_for_status()

def sync(cfg, token, dry_run=False, config_path=DEFAULT_CONFIG):
    """One inventory sync with dashboard progress; skipped if another sync holds the lock."""
    device = cfg.get("device") or socket.gethostname()
    lock = Path(config_path).with_name("sync.lock")
    if not dry_run and not acquire_lock(lock):
        LOG.info("Another sync is already running; skipping")
        return
    with requests.Session() as session:
        reporter = NullReporter() if dry_run else Reporter(session, cfg["server"], token, device)
        try:
            run_once(cfg, token, dry_run, reporter, None if dry_run else lock, config_path=config_path)
        except Exception as exc:
            reporter.update("error", message=str(exc)[:300])
            raise
        finally:
            if not dry_run:
                release_lock(lock)

def run_once(cfg, token, dry_run=False, reporter=None, lock=None, config_path=DEFAULT_CONFIG):
    reporter = reporter or NullReporter()
    device = cfg.get("device") or socket.gethostname()
    server = cfg["server"]
    with requests.Session() as session:
        roots = cfg.get("comfyui_models_dirs", [])
        # Empty list means auto-detect; explicit paths override detection.
        if not roots:
            roots = discover_roots()
        comfy = []
        for root in roots:
            if not Path(root).is_dir():
                LOG.warning("ComfyUI models directory missing: %s", root)
                continue
            reporter.update("scanning", current=str(root), done=len(comfy))
            comfy.extend(scan(Path(root), device + ":comfyui"))
        workflow_dirs = cfg.get("comfyui_workflows_dirs", [])
        if not workflow_dirs:
            workflow_dirs = workflow_scan.discover_workflow_dirs(roots)
        workflows = []
        seen_wf_paths = set()
        for w_dir in workflow_dirs:
            if not Path(w_dir).is_dir():
                LOG.warning("ComfyUI workflows directory missing: %s", w_dir)
                continue
            for wf in workflow_scan.scan(Path(w_dir), device + ":comfyui"):
                if wf["path"] not in seen_wf_paths:
                    seen_wf_paths.add(wf["path"])
                    workflows.append(wf)
        custom_nodes_dirs = cfg.get("comfyui_custom_nodes_dirs", [])
        if not custom_nodes_dirs:
            custom_nodes_dirs = extension_scan.discover_custom_nodes_dirs(roots)
        ext_packs = []
        seen_pack_paths = set()
        for cn_dir in custom_nodes_dirs:
            for pack in extension_scan.scan_packs(Path(cn_dir)):
                if pack["path"] not in seen_pack_paths:
                    seen_pack_paths.add(pack["path"])
                    ext_packs.append(pack)
        comfy_node_types = extension_scan.fetch_object_info(
            session, cfg.get("comfyui_url", extension_scan.DEFAULT_COMFYUI_URL)
        )
        # llama.cpp: the GGUF files in llama-server's --models-dir. None = configured but unreadable.
        llama_dir = cfg.get("llamacpp_models_dir")
        llamacpp = [] if not llama_dir else None
        if llama_dir:
            if Path(llama_dir).is_dir():
                if cfg.get("llamaswap_config_dir") and not dry_run:
                    try:  # a GGUF copied in by hand gets its llama-swap model file too
                        llamaswap.sync_config(cfg)
                    except (OSError, ValueError) as exc:
                        LOG.warning("Could not update llama-swap model files: %s", exc)
                llamacpp = llamacpp_scan.add_statuses(
                    llamacpp_scan.scan(Path(llama_dir), device + ":llamacpp",
                                       config_dir=cfg.get("llamaswap_config_dir"),
                                       default_args=cfg.get("llamaswap_args")),
                    session, cfg.get("llamacpp_url", llamacpp_scan.DEFAULT_URL))
            else:
                LOG.warning("llama.cpp models folder missing; preserving previous inventory: %s", llama_dir)
        if cfg.get("hash_models", True) and not dry_run:
            def hashing(done, total, done_bytes, total_bytes, path):
                reporter.update("hashing", done=done, total=total, done_bytes=done_bytes,
                                total_bytes=total_bytes, current=path)
                if lock:  # a first hash of a big library outlasts the stale-lock limit; show it is still alive
                    try:
                        os.utime(lock)
                    except OSError:
                        pass
            # Forget the hashes of deleted files only when every folder was read; an unreachable one keeps its own.
            complete = all(Path(root).is_dir() for root in roots) and (not llama_dir or llamacpp is not None)
            fill_hashes(comfy + (llamacpp or []), cfg.get("hash_cache") or Path(config_path).with_name("hashes.json"),
                        progress=hashing, prune=complete)
        ollama = None
        if cfg.get("ollama_enabled", True):
            try:
                ollama = collect(session, cfg.get("ollama_url", "http://127.0.0.1:11434"), device + ":ollama", include_meta=True)
            except (requests.RequestException, ValueError) as exc:
                LOG.warning("Ollama unavailable; preserving previous inventory: %s", exc)
        lemonade = lemonade_info = None
        if cfg.get("lemonade_enabled", True):
            lemonade_url = cfg.get("lemonade_url", lemonade_scan.DEFAULT_URL)
            try:
                lemonade = lemonade_scan.collect(session, lemonade_url, device + ":lemonade", include_meta=True)
            except (requests.RequestException, ValueError) as exc:
                LOG.warning("Lemonade unavailable; preserving previous inventory: %s", exc)
            if lemonade is not None:
                try:
                    lemonade_info = lemonade_scan.system_info(session, lemonade_url)
                except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
                    LOG.warning("Lemonade system info unavailable: %s", exc)
        lmstudio = None
        lmstudio_info = {"status": "disabled"}
        if cfg.get("lmstudio_enabled", False):
            lmstudio_url = cfg.get("lmstudio_url", "http://127.0.0.1:1234")
            try:
                lmstudio = lmstudio_scan.collect(session, lmstudio_url, device + ":lmstudio")
                lmstudio_info = lmstudio_scan.endpoint_info(lmstudio_url)
                lmstudio_info["status"] = "connected"
                if lmstudio_info["local"]:
                    lmstudio_info.update(detect_hardware() or {})
                lmstudio_info.pop("local", None)
            except (requests.RequestException, ValueError) as exc:
                lmstudio_info = {"status": "unavailable", "error": str(exc)[:250]}
                LOG.warning("LM Studio unavailable; preserving previous inventory: %s", exc)
        unsloth = None
        unsloth_info = {"status": "disabled"}
        if cfg.get("unsloth_enabled", False):
            unsloth_url = cfg.get("unsloth_url", "http://127.0.0.1:8888")
            try:
                unsloth = unsloth_scan.collect(session, unsloth_url, device + ":unsloth")
                unsloth_info = lmstudio_scan.endpoint_info(unsloth_url)
                unsloth_info["status"] = "connected"
                if unsloth_info.pop("local", False):
                    unsloth_info.update(detect_hardware() or {})
            except (requests.RequestException, ValueError) as exc:
                unsloth_info = {"status": "unavailable", "error": "Could not connect to Unsloth; check URL and API key"}
                LOG.warning("Unsloth unavailable; preserving previous inventory: %s", type(exc).__name__)
        # A llama-server in router mode, on this PC or another, reached only through its API.
        llamaserver = None
        llamaserver_info = {"status": "disabled"}
        if cfg.get("llamaserver_enabled", False):
            llamaserver_url = cfg.get("llamaserver_url", llamaserver_scan.DEFAULT_URL)
            folder_url = cfg.get("llamacpp_url", llamacpp_scan.DEFAULT_URL) if llama_dir else ""
            try:
                # Files already listed from this server's own models folder are not listed twice.
                skip = [llamacpp_scan.model_id(m["path"]) for m in llamacpp or []
                        ] if folder_url.rstrip("/") == llamaserver_url.rstrip("/") else []
                llamaserver, vram = llamaserver_scan.collect(session, llamaserver_url, device + ":llamaserver", skip)
                llamaserver_info = {**lmstudio_scan.endpoint_info(llamaserver_url), "status": "connected"}
                if vram:
                    llamaserver_info["vram_bytes"] = vram
                if llamaserver_info.pop("local", False):
                    llamaserver_info.update(detect_hardware() or {})
                llamaserver_info.update(llamaserver_hardware(cfg))
            except (requests.RequestException, ValueError) as exc:
                # A plain ValueError carries a readable reason; requests' errors are socket details.
                reason = str(exc) if type(exc) is ValueError else "Could not connect; check llamaserver_url"
                llamaserver_info = {"status": "unavailable", "error": reason[:250]}
                LOG.warning("llama-server unavailable; preserving previous inventory: %s", reason)
        LOG.info("Found %d ComfyUI models, %s Ollama models, %s Lemonade models and %s LM Studio models", len(comfy),
                 len(ollama) if ollama is not None else "unavailable", len(lemonade) if lemonade is not None else "unavailable",
                 len(lmstudio) if lmstudio is not None else "disabled or unavailable")
        if llama_dir:
            LOG.info("Found %s llama.cpp models", len(llamacpp) if llamacpp is not None else "unavailable")
        llms = (ollama or []) + (lemonade or []) + (lmstudio or []) + (unsloth or []) + (llamacpp or []) + (llamaserver or [])
        if dry_run:
            for m in (comfy + llms)[:25]:
                print(m["kind"], m["name"])
            if workflows:
                print(f"Found {len(workflows)} ComfyUI workflows")
            return
        reporter.update("uploading", total=len(comfy) + len(llms))
        if roots and any(Path(root).is_dir() for root in roots):
            post_inventory(session, server, token, device + ":comfyui", comfy)
        elif roots:
            LOG.warning("No configured ComfyUI roots accessible; preserving prior inventory")
        else:
            LOG.warning("No ComfyUI roots discovered; set comfyui_models_dirs in config")
        if workflow_dirs and any(Path(d).is_dir() for d in workflow_dirs):
            try:
                post_workflows(session, server, token, device + ":comfyui", workflows)
            except requests.HTTPError as exc:
                if exc.response is not None and exc.response.status_code == 404:
                    LOG.warning("Server does not support /api/workflows/inventory yet; skipping workflow sync")
                else:
                    raise
        if (custom_nodes_dirs and any(Path(d).is_dir() for d in custom_nodes_dirs)) or comfy_node_types is not None:
            try:
                post_extensions(session, server, token, device + ":comfyui", ext_packs, comfy_node_types)
            except requests.HTTPError as exc:
                if exc.response is not None and exc.response.status_code == 404:
                    LOG.warning("Server does not support /api/extensions/inventory yet; skipping extension sync")
                else:
                    raise
        # A runtime switched off in config is gone from this PC: clear its old inventory.
        for runtime, found in (("ollama", ollama), ("lemonade", lemonade), ("lmstudio", lmstudio), ("unsloth", unsloth),
                               ("llamaserver", llamaserver)):
            if found is not None or not cfg.get(runtime + "_enabled", runtime not in ("lmstudio", "unsloth", "llamaserver")):
                post_inventory(session, server, token, device + ":" + runtime, found or [])
        if llamacpp is not None:  # an empty list also clears it when llama.cpp is not configured
            post_inventory(session, server, token, device + ":llamacpp", llamacpp)
        # Heartbeat is independent of inventory; never modifies model files.
        response = session.post(server.rstrip("/") + "/api/agents/heartbeat",
            headers={"X-ModelHarbor-Token": token},
            json={"device": device, "comfyui_count": len(comfy),
                  "ollama_count": len(ollama) if ollama is not None else None,
                  "lemonade_count": len(lemonade) if lemonade is not None else None,
                  "lmstudio_count": len(lmstudio) if lmstudio is not None else 0 if not cfg.get("lmstudio_enabled", False) else None,
                  "lemonade": lemonade_info,
                  "lmstudio": lmstudio_info,
                  "unsloth_count": len(unsloth) if unsloth is not None else None,
                  "unsloth": unsloth_info,
                  "llamaserver_count": len(llamaserver) if llamaserver is not None else None,
                  "llamaserver": llamaserver_info,
                  "llamacpp_count": len(llamacpp) if llama_dir and llamacpp is not None else None,
                  "ollama": lmstudio_scan.endpoint_info(cfg.get("ollama_url", "http://127.0.0.1:11434")),
                  "hardware": detect_hardware()}, timeout=20)
        response.raise_for_status()
        reporter.update("idle", done=len(comfy), total=len(comfy), message=f"Synced {len(comfy)} ComfyUI files"
                        + "".join(f", {len(found)} {label} models" for label, found in
                                  (("Ollama", ollama), ("Lemonade", lemonade), ("LM Studio", lmstudio),
                                   ("Unsloth", unsloth), ("llama-server", llamaserver),
                                   ("llama.cpp", llamacpp if llama_dir else None)) if found is not None))


def llamaserver_hardware(cfg):
    """The llama-server PC's hardware from the config: its API never reports RAM, and GPU memory only with
    --models-memory-margin. Overrides detected values."""
    found = {}
    for key, field in (("llamaserver_vram_gb", "vram_bytes"), ("llamaserver_ram_gb", "ram_bytes")):
        value = cfg.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
            found[field] = int(value * 1024**3)
    if isinstance(cfg.get("llamaserver_gpu"), str) and cfg["llamaserver_gpu"].strip():
        found["gpu"] = cfg["llamaserver_gpu"].strip()[:120]
    return found


def _lane(name, interval, steps, stop):
    """Poll one kind of dashboard job until stopped, on its own thread and requests session.

    Each step returns True when it handled a job; the lane then polls again at once to drain its queue."""
    with requests.Session() as session:
        while not stop.is_set():
            busy = False
            for label, step in steps:
                try:
                    busy = bool(step(session)) or busy
                except Exception as exc:  # noqa: BLE001 - keep the lane alive; retried next poll
                    LOG.warning("%s poll failed; retrying: %s", label, exc)
            if not busy:
                stop.wait(interval)


def worker_lanes(cfg, token, config_path=DEFAULT_CONFIG):
    """{lane name: [(label, step)]}. Long jobs get their own lane, so a multi-hour download or conversion
    never holds up a hash check, a delete or a scan requested from the dashboard."""
    device = (cfg.get("device") or socket.gethostname()) + ":comfyui"
    roots = cfg.get("comfyui_models_dirs", []) or discover_roots()
    server, agent = cfg["server"], device.rsplit(":", 1)[0]

    def scan_request(session):
        res = session.get(server.rstrip("/") + "/api/agents/" + requests.utils.quote(agent, safe="") + "/scan-request",
                          headers={"X-ModelHarbor-Token": token}, timeout=20)
        if res.ok and res.json().get("scan"):
            LOG.info("Scan requested from the dashboard")
            sync(cfg, token, config_path=config_path)
        return False  # not a queue to drain

    # A scan can hash new files for many minutes, so it never shares a lane with deletes and cleanups.
    control = []
    if cfg.get("deletes_enabled", True):
        control.append(("Delete", lambda s: download_worker.process_delete(
            s, server, token, agent, roots, cfg.get("llamacpp_models_dir"),
            cfg.get("llamacpp_restart_command", llamacpp_scan.DEFAULT_RESTART),
            cfg.get("unsloth_url", "http://127.0.0.1:8888"), cfg.get("unsloth_enabled", False),
            cfg.get("llamaserver_url", llamaserver_scan.DEFAULT_URL), cfg.get("llamaserver_enabled", False),
            cfg.get("lemonade_url", lemonade_scan.DEFAULT_URL), cfg.get("lemonade_enabled", True))))
    if cfg.get("downloads_enabled", True):
        control.append(("Cleanup", lambda s: download_worker.process_cleanup(s, server, token, agent, roots)))
    if cfg.get("config_edits_enabled", True):
        control.append(("Model config", lambda s: config_worker.process_one(s, server, token, agent, cfg)))
    lanes = {"scan": [("Scan request", scan_request)],
             "hashes": [("Hash job", lambda s: process_one(s, server, token, device, roots))]}
    if control:
        lanes["control"] = control
    if cfg.get("downloads_enabled", True):
        lanes["downloads"] = [("Download", lambda s: download_worker.process_one(
            s, server, token, agent, roots, cfg.get("ollama_url", "http://127.0.0.1:11434"),
            cfg.get("lemonade_url", lemonade_scan.DEFAULT_URL), cfg.get("lemonade_load_after_pull", True),
            cfg.get("lmstudio_url", "http://127.0.0.1:1234"), cfg.get("llamacpp_models_dir"),
            cfg.get("llamacpp_restart_command", llamacpp_scan.DEFAULT_RESTART),
            cfg.get("llamacpp_url", llamacpp_scan.DEFAULT_URL), cfg.get("unsloth_url", "http://127.0.0.1:8888"),
            cfg.get("unsloth_enabled", False), cfg.get("llamaserver_url", llamaserver_scan.DEFAULT_URL),
            cfg.get("llamaserver_enabled", False)))]
    if cfg.get("converts_enabled", True):
        lanes["converts"] = [("Conversion", lambda s: convert_worker.process_convert(s, server, token, agent, roots, cfg))]
    if cfg.get("extensions_enabled", True):
        lanes["extensions"] = [("Extension", lambda s: extension_worker.process_one(s, server, token, agent, roots, cfg))]
    if cfg.get("benchmarks_enabled", True):
        bench_urls = {
            "ollama": cfg.get("ollama_url", "http://127.0.0.1:11434"),
            "llamacpp": cfg.get("llamacpp_url", llamacpp_scan.DEFAULT_URL),
            "llamaserver": cfg.get("llamaserver_url", llamaserver_scan.DEFAULT_URL),
            "lmstudio": cfg.get("lmstudio_url", "http://127.0.0.1:1234"),
            "lemonade": cfg.get("lemonade_url", lemonade_scan.DEFAULT_URL),
            "unsloth": cfg.get("unsloth_url", "http://127.0.0.1:8888"),
            "llamacpp_key": os.environ.get("LLAMACPP_API_KEY"),
            "llamaserver_key": os.environ.get("LLAMASERVER_API_KEY") or os.environ.get("LLAMACPP_API_KEY"),
            "unsloth_key": os.environ.get("UNSLOTH_API_KEY"),
            "lemonade_key": os.environ.get("LEMONADE_API_KEY"),
            "lmstudio_key": os.environ.get("LMSTUDIO_API_KEY"),
        }
        lanes["benchmarks"] = [("Benchmark", lambda s: benchmark_worker.process_one(s, server, token, agent, bench_urls))]
    return lanes


def run_hash_worker(cfg, token, stop=None, config_path=DEFAULT_CONFIG):
    """Continuous worker for dashboard requests: scans, hash checks, deletes, downloads and conversions,
    each kind on its own thread."""
    if not cfg.get("hash_verification_enabled", True):
        LOG.info("Hash verification worker disabled in config")
        return
    interval = max(10, int(cfg.get("hash_poll_seconds", 20)))
    stop = stop or threading.Event()
    lanes = worker_lanes(cfg, token) if config_path == DEFAULT_CONFIG else worker_lanes(cfg, token, config_path=config_path)
    threads = [threading.Thread(target=_lane, args=(name, interval, steps, stop), name="lane-" + name, daemon=True)
               for name, steps in lanes.items()]
    for thread in threads:
        thread.start()
    try:
        while any(t.is_alive() for t in threads):
            for thread in threads:
                thread.join(1)
    except KeyboardInterrupt:
        stop.set()

def main():
    p = argparse.ArgumentParser(description="ModelHarbor background inventory sync")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--once", action="store_true")
    p.add_argument("--hash-worker", action="store_true", help="Poll for approved SHA-256 verification jobs; runs continuously")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    token = os.environ.get("MODELHARBOR_AGENT_TOKEN", "")
    if not args.dry_run and not token:
        p.error("MODELHARBOR_AGENT_TOKEN must be set in the agent's environment")
    if args.hash_worker:
        if args.dry_run or args.once:
            p.error("--hash-worker runs continuously and cannot use --once or --dry-run")
        run_hash_worker(cfg, token, config_path=args.config)
        return
    interval = max(300, int(cfg.get("sync_interval_seconds", 1800)))
    while True:
        try:
            sync(cfg, token, args.dry_run, config_path=args.config)
        except (requests.RequestException, OSError, ValueError) as exc:
            LOG.error("Sync failed (will retry): %s", exc)
        except Exception:  # noqa: BLE001 - a bug in one scanner must not stop the scheduled syncs for good
            if args.once or args.dry_run:
                raise
            LOG.exception("Sync failed unexpectedly (will retry)")
        if args.once or args.dry_run:
            break
        time.sleep(interval)

if __name__ == "__main__":
    main()
