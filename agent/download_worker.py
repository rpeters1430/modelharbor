"""Download user-approved model updates next to the old file, and delete the old file only when asked."""
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path
from urllib.parse import urlsplit
import requests
import llamacpp_scan
import llamaserver_scan
import lemonade_scan
import unsloth_scan
from hash_worker import allowed_file
from hash_cache import sha256_file
from status import post_result
from lemonade_scan import DEFAULT_URL as LEMONADE_URL, auth_headers as lemonade_headers
from lmstudio_scan import auth_headers as lmstudio_headers

ALLOWED_HOSTS = {"civitai.com", "civitai.red", "huggingface.co", "modelscope.cn", "www.modelscope.cn"}
SAFE_NAME = re.compile(r"^[\w .()+,-]{1,200}\.(?:safetensors|ckpt|pt|pth|bin|gguf|onnx)$")
FAMILY = re.compile(r"^[A-Za-z0-9]{1,20}$")
CHUNK = 8 * 1024 * 1024
HEADROOM = 2 * 1024**3
PROGRESS_SECONDS = 15
# Subfolders of the models root that a new download (one with no old file) may go into.
NEW_FOLDERS = {"checkpoints", "loras", "embeddings", "vae", "controlnet", "upscale_models",
               "text_encoders", "diffusion_models"}

def auth_headers(host, job=None):
    """The token for this site. It comes with the job, from the dashboard's Tokens dialog; the agent's own
    CIVITAI_API_TOKEN and HF_TOKEN are the older way to set it and are used only when the job has none."""
    job = job or {}
    if host.startswith("civitai."):
        token = job.get("civitai_token") or os.environ.get("CIVITAI_API_TOKEN")
    elif host == "huggingface.co":
        token = job.get("hf_token") or os.environ.get("HF_TOKEN")
    else:
        token = None
    return {"Authorization": "Bearer " + token} if token else {}

def explain(status, host):
    if status in (401, 403):
        if "modelscope" in host:
            return f"{host} refused the download (HTTP {status}); the model may need you to accept its license on the site"
        if host.startswith("civitai."):
            return (f"{host} refused the download (HTTP {status}); add your Civitai token in the dashboard's Tokens "
                    "(top right)")
        return (f"{host} refused the download (HTTP {status}); add your Hugging Face token in the dashboard's Tokens "
                "(top right), and accept the model's licence on huggingface.co")
    return f"{host} returned HTTP {status}"

def existing_folder(root, parent, family):
    """root/parent/family, reusing a folder already there under another case ("loras/sdxl" for "loras/SDXL").
    Linux file names are case-sensitive, so without this a second, empty-looking folder would appear in ComfyUI."""
    directory = root
    for part in (parent, family):
        if not part:
            continue
        match = directory / part
        if not match.is_dir() and directory.is_dir():
            match = next((d for d in sorted(directory.iterdir()) if d.name.casefold() == part.casefold()
                          and d.is_dir() and not d.is_symlink()), match)
        directory = match
    return directory

def download_file(session, job, roots, report_progress, directory=None):
    """Return (sha256, final_path). Raises ValueError with a readable reason.
    directory: a fixed folder chosen by the agent's config (the llama.cpp models folder)."""
    if directory is not None:
        directory = Path(directory)
    elif job.get("target_folder"):
        # A fixed ComfyUI folder, optionally with one family subfolder ("loras/SDXL").
        parent, _, family = job["target_folder"].partition("/")
        if parent not in NEW_FOLDERS or family and not FAMILY.fullmatch(family) or not roots:
            raise ValueError("Download folder is not allowed")
        directory = existing_folder(Path(roots[0]).resolve(strict=True), parent, family)
        directory.mkdir(parents=True, exist_ok=True)
    else:
        if not job.get("path"):
            raise ValueError("Missing target path")
        directory = allowed_file(job["path"], roots).parent
    name = job["file_name"]
    if not SAFE_NAME.fullmatch(name or "") or Path(name).name != name:
        raise ValueError("Unsafe file name")
    url = urlsplit(job["url"] or "")
    if url.scheme != "https" or url.hostname not in ALLOWED_HOSTS or url.port:
        raise ValueError("Download host is not allowed")
    target = directory / name
    partial = target.with_name(name + ".partial")
    if target.exists():
        raise ValueError(f"{name} already exists in {directory.name}")
    needed = (job.get("size_bytes") or 0) + HEADROOM
    if shutil.disk_usage(directory).free < needed:
        raise ValueError("Not enough free disk space")
    digest, done, last = hashlib.sha256(), 0, time.monotonic()
    # requests drops the Authorization header when a redirect leaves the original host (CDN links).
    with session.get(job["url"], headers=auth_headers(url.hostname, job), stream=True, timeout=(30, 300)) as response:
        if response.status_code != 200:
            raise ValueError(explain(response.status_code, url.hostname))
        if "text/html" in response.headers.get("Content-Type", ""):
            raise ValueError(explain(401, url.hostname))  # a login page instead of the file
        # Ours by name: left behind by a crash or restart mid-download, so start it over.
        partial.unlink(missing_ok=True)
        try:
            with open(partial, "xb") as out:
                for chunk in response.iter_content(CHUNK):
                    out.write(chunk)
                    digest.update(chunk)
                    done += len(chunk)
                    if time.monotonic() - last > PROGRESS_SECONDS:
                        report_progress(done)
                        last = time.monotonic()
            sha = digest.hexdigest()
            if job.get("expected_sha") and sha != job["expected_sha"].lower():
                raise ValueError("Downloaded file hash did not match the provider")
            if target.exists():
                raise ValueError(f"{name} appeared while downloading")
            os.replace(partial, target)
        finally:
            if partial.exists():
                partial.unlink()
    return sha, str(target)

def pull_ollama(session, ollama_url, name, report_progress=lambda done: None):
    """Stream Ollama's pull so progress reaches the NAS. Without it, a pull over 30 minutes looked
    stalled, was handed out again and ran twice."""
    with session.post(ollama_url.rstrip("/") + "/api/pull", json={"model": name, "stream": True},
                      stream=True, timeout=(30, 3600)) as response:
        if response.status_code != 200:
            raise ValueError(f"Ollama pull failed (HTTP {response.status_code})")
        last, status = 0.0, None
        for line in response.iter_lines(decode_unicode=True):
            if not line:
                continue
            try:
                event = json.loads(line)
            except ValueError as exc:
                raise ValueError("Ollama returned an invalid pull response") from exc
            if not isinstance(event, dict):
                raise ValueError("Ollama returned an invalid pull response")
            if event.get("error"):
                raise ValueError("Ollama pull failed: " + str(event["error"])[:250])
            status = event.get("status")
            if event.get("completed") and time.monotonic() - last > PROGRESS_SECONDS:
                report_progress(int(event["completed"]))
                last = time.monotonic()
        if status != "success":
            raise ValueError("Ollama closed the connection before the pull finished")
    return None, "ollama://" + name

LEMONADE_NAME = re.compile(r"^user\.[A-Za-z0-9][A-Za-z0-9._-]{0,159}$")
LEMONADE_CHECKPOINT = re.compile(r"^[\w.-]{1,96}/[\w.-]{1,96}:[\w .()+,-]{1,200}\.gguf$")

def _lemonade_error(response):
    if response.status_code in (401, 403):
        return f"HTTP {response.status_code}; set LEMONADE_API_KEY in the agent's environment to the server's API key"
    try:
        body = response.json()
    except ValueError:
        return f"HTTP {response.status_code}"
    if not isinstance(body, dict):
        return f"HTTP {response.status_code}"
    error = body.get("error")
    if isinstance(error, dict):
        error = error.get("message")
    return str(error or body.get("message") or f"HTTP {response.status_code}")[:250]

def _lemonade_stream(response, report_progress):
    """Follow /api/v1/pull's Server-Sent Events, reporting bytes so the NAS knows the pull is alive."""
    event, finished, current, total, last = None, 0, None, 0, 0.0
    for line in response.iter_lines(decode_unicode=True):
        if not line:
            continue
        if line.startswith("event:"):
            event = line[6:].strip()
            continue
        if not line.startswith("data:"):
            continue
        try:
            data = json.loads(line[5:].strip())
        except ValueError:
            continue
        if not isinstance(data, dict):
            continue
        if event == "error":
            raise ValueError("Lemonade pull failed: " + str(data.get("error") or data.get("message") or "unknown error")[:250])
        if event == "complete":
            return
        if event == "progress":
            if data.get("file_index") != current:  # moved on to the next file of a multi-file pull
                finished += total
                current = data.get("file_index")
            total = int(data.get("bytes_total") or 0)
            if time.monotonic() - last > PROGRESS_SECONDS:  # Lemonade sends many events a second
                report_progress(finished + int(data.get("bytes_downloaded") or 0))
                last = time.monotonic()
    raise ValueError("Lemonade closed the connection before the pull finished")

# Projector precision to use when a repository offers several (as downloads.PROJECTOR_ORDER on the NAS).
PROJECTOR_ORDER = ("f16", "bf16", "q8_0", "f32")

def lemonade_projector(session, base, repo):
    """The repository's vision projector (mmproj) file name, or None for a text-only model.

    Lemonade downloads only the files it is told about, and a vision model without its projector loads fine
    but cannot read images. So a failed lookup is an error, not a text-only model."""
    response = session.get(base + "pull/variants", params={"checkpoint": repo}, headers=lemonade_headers(), timeout=60)
    if response.status_code in (404, 405):
        return None  # an older Lemonade without this lookup
    if response.status_code >= 400:
        raise ValueError("Lemonade could not list the repository's files: " + _lemonade_error(response))
    body = response.json()
    found = [f for f in (body.get("mmproj_files") if isinstance(body, dict) else None) or []
             if isinstance(f, str) and SAFE_NAME.fullmatch(f)]
    def rank(name):
        order = next((i for i, tag in enumerate(PROJECTOR_ORDER)
                      if re.search(rf"(?<![a-z0-9]){tag}(?![a-z0-9])", name.lower())), len(PROJECTOR_ORDER))
        return order, name
    return min(found, key=rank) if found else None

def pull_lemonade(session, lemonade_url, job, report_progress, load=True):
    """Ask the PC's Lemonade Server to download a Hugging Face GGUF (and its vision projector), then load it."""
    name, checkpoint = job["file_name"], job.get("url") or ""
    if not LEMONADE_NAME.fullmatch(name or "") or not LEMONADE_CHECKPOINT.fullmatch(checkpoint):
        raise ValueError("Unsafe Lemonade model name or checkpoint")
    base = lemonade_url.rstrip("/") + "/api/v1/"
    try:
        free = (session.get(base + "system-info", headers=lemonade_headers(), timeout=20).json()
                .get("model_storage") or {}).get("free_bytes")
    except (requests.RequestException, ValueError, AttributeError):
        free = None  # older Lemonade: let the pull itself fail if the disk is full
    if isinstance(free, (int, float)) and job.get("size_bytes") and free < job["size_bytes"] + HEADROOM:
        raise ValueError(f"Not enough free space on the Lemonade PC ({free / 2**30:.0f} GB free)")
    model = {"model_name": name, "checkpoint": checkpoint, "recipe": "llamacpp"}
    headers = lemonade_headers()
    projector = lemonade_projector(session, base, checkpoint.split(":", 1)[0])
    if projector:
        model.update(mmproj=projector, vision=True)
        # /pull refuses to add a projector to a model registered without one; /models/register updates it.
        registered = session.post(base + "models/register", json=model, headers=headers, timeout=(30, 60))
        if registered.status_code >= 400 and registered.status_code not in (404, 405):
            raise ValueError("Lemonade could not register the model: " + _lemonade_error(registered))
    with session.post(base + "pull", json={**model, "stream": True}, headers=headers, stream=True, timeout=(30, 3600)) as response:
        if response.status_code != 200:
            raise ValueError("Lemonade pull failed: " + _lemonade_error(response))
        if "text/event-stream" in response.headers.get("Content-Type", ""):
            _lemonade_stream(response, report_progress)
        else:  # a server that ignores "stream" answers once with {"status": ...}
            try:
                payload = response.json()
            except ValueError as exc:
                raise ValueError("Lemonade returned an invalid pull response") from exc
            if not isinstance(payload, dict) or payload.get("status") == "error" or payload.get("error"):
                raise ValueError("Lemonade pull failed: " + _lemonade_error(response))
    if load:
        try:
            lemonade_scan.unload_if_loaded(session, lemonade_url, name)  # it may run without its new files
            lemonade_scan.load(session, lemonade_url, name)
        except ValueError as exc:
            raise ValueError(f"Downloaded into Lemonade, but loading failed: {exc}") from exc
    return None, "lemonade://" + name

def _lmstudio_error(response):
    if response.status_code in (401, 403):
        return "LM Studio refused the request; set LMSTUDIO_API_KEY in the agent's environment"
    try:
        body = response.json()
    except ValueError:
        return f"LM Studio returned HTTP {response.status_code}"
    message = body.get("error") or body.get("message") if isinstance(body, dict) else None
    if isinstance(message, dict):
        message = message.get("message")
    return str(message or f"LM Studio returned HTTP {response.status_code}")[:250]

def _lmstudio_json(session, method, url, **kwargs):
    response = getattr(session, method)(url, headers=lmstudio_headers(), timeout=(20, 120), **kwargs)
    if response.status_code < 200 or response.status_code >= 300:
        raise ValueError(_lmstudio_error(response))
    try:
        payload = response.json()
    except ValueError as exc:
        raise ValueError("LM Studio returned an invalid response") from exc
    if not isinstance(payload, dict):
        raise ValueError("LM Studio returned an invalid response")
    return payload

def pull_lmstudio(session, lmstudio_url, job, report_progress):
    """Download a selected Hugging Face quantization through LM Studio and persist its runtime job ID."""
    source = urlsplit(job.get("url") or "")
    if (source.scheme != "https" or source.hostname != "huggingface.co" or source.port
            or not re.fullmatch(r"/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/?", source.path)):
        raise ValueError("LM Studio download must name a Hugging Face model repository")
    quantization = job.get("file_name") or ""
    if not re.fullmatch(r"(?:Q[2-8]_[A-Z0-9]+|IQ[1-4]_(?:XXS|XS|S|M|NL)|BF16|F16|F32)", quantization):
        raise ValueError("Unsupported LM Studio quantization")
    base = lmstudio_url.rstrip("/") + "/api/v1/models/"
    runtime_job_id = job.get("runtime_job_id")
    if runtime_job_id:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,200}", runtime_job_id):
            raise ValueError("LM Studio returned an invalid download job ID")
        status = _lmstudio_json(session, "get", base + "download/status/" + runtime_job_id)
    else:
        status = _lmstudio_json(session, "post", base + "download",
                                json={"model": job["url"], "quantization": quantization})
        runtime_job_id = status.get("job_id")
    state = status.get("status")
    if state == "already_downloaded":
        return None, "lmstudio://" + source.path.strip("/") + "/" + quantization
    if state == "failed":
        raise ValueError(str(status.get("error") or "LM Studio download failed")[:250])
    if state == "completed":
        return None, "lmstudio://" + source.path.strip("/") + "/" + quantization
    if not runtime_job_id:
        raise ValueError("LM Studio started a download without returning a job ID")
    if state not in ("downloading", "paused"):
        raise ValueError("LM Studio returned an unsupported download status")
    last_done = 0
    while state in ("downloading", "paused"):
        done = max(0, int(status.get("downloaded_bytes") or 0))
        last_done = max(last_done, done)
        report_progress(last_done, runtime_job_id)
        time.sleep(5)
        status = _lmstudio_json(session, "get", base + "download/status/" + runtime_job_id)
        state = status.get("status")
        if state == "failed":
            raise ValueError(str(status.get("error") or "LM Studio download failed")[:250])
        if state not in ("downloading", "paused", "completed"):
            raise ValueError("LM Studio returned an unsupported download status")
    report_progress(max(last_done, int(status.get("downloaded_bytes") or 0)), runtime_job_id)
    return None, "lmstudio://" + source.path.strip("/") + "/" + quantization

def run_lmstudio_action(session, lmstudio_url, job):
    try:
        action = json.loads(job.get("url") or "{}")
    except ValueError as exc:
        raise ValueError("Invalid LM Studio action payload") from exc
    if not isinstance(action, dict) or not isinstance(job.get("file_name"), str) or not job["file_name"]:
        raise ValueError("Invalid LM Studio action")
    base = lmstudio_url.rstrip("/") + "/api/v1/models/"
    if job["provider"] == "lmstudio-load":
        context_length = action.get("context_length")
        if not isinstance(context_length, int) or context_length < 1:
            raise ValueError("LM Studio load requires a valid context length")
        _lmstudio_json(session, "post", base + "load", json={"model": job["file_name"], "context_length": context_length})
    elif job["provider"] == "lmstudio-unload":
        instance_id = action.get("instance_id")
        if not isinstance(instance_id, str) or not instance_id:
            raise ValueError("LM Studio unload requires a loaded model instance")
        _lmstudio_json(session, "post", base + "unload", json={"instance_id": instance_id})
    else:
        raise ValueError("Unsupported LM Studio action")
    return None, "lmstudio://" + job["file_name"]

def download_llamacpp(session, job, models_dir, restart_command, report_progress):
    """Save a hash-checked GGUF into the llama.cpp models folder, then restart llama-server so it lists it."""
    if not models_dir:
        raise ValueError("llama.cpp is not set up on this PC: set llamacpp_models_dir in the agent's config")
    directory = Path(models_dir).resolve(strict=True)
    existing = directory / (job.get("file_name") or "")
    if ((job.get("file_name") or "").startswith("mmproj-") and job.get("expected_sha") and existing.is_file()
            and not existing.is_symlink() and existing.parent == directory
            and sha256_file(existing) == job["expected_sha"].lower()):
        return job["expected_sha"].lower(), str(existing)  # this model's projector is already here (a re-download)
    sha, path = download_file(session, job, [], report_progress, directory=directory)
    error = llamacpp_scan.restart(restart_command)
    if error:  # the file is saved and verified; a manual restart makes it appear
        llamacpp_scan.LOG.warning("%s; restart llama.cpp yourself to see %s", error, job["file_name"])
    return sha, path

def process_one(session, server, token, agent, roots, ollama_url, lemonade_url=LEMONADE_URL, lemonade_load=True,
                lmstudio_url="http://127.0.0.1:1234", llamacpp_dir=None, llamacpp_restart=None,
                llamacpp_url=llamacpp_scan.DEFAULT_URL, unsloth_url="http://127.0.0.1:8888",
                unsloth_enabled=False, llamaserver_url=llamaserver_scan.DEFAULT_URL, llamaserver_enabled=False):
    headers = {"X-ModelHarbor-Token": token}
    base = server.rstrip("/") + "/api/downloads/"
    res = session.get(base + "next", params={"agent": agent}, headers=headers, timeout=20)
    res.raise_for_status()
    job = res.json().get("job")
    if not job:
        return False
    def report_progress(done, runtime_job_id=None):
        # Best effort: a NAS hiccup must not abort a download that is going fine.
        try:
            session.post(base + job["id"] + "/progress", headers=headers,
                         json={"agent": agent, "bytes_done": done, "runtime_job_id": runtime_job_id}, timeout=20)
        except requests.RequestException:
            pass
    result = {"agent": agent, "sha256": None, "error": None, "result_path": None}
    try:
        if job["provider"] == "ollama":
            result["sha256"], result["result_path"] = pull_ollama(session, ollama_url, job["file_name"], report_progress)
        elif job["provider"] == "lemonade":
            result["sha256"], result["result_path"] = pull_lemonade(
                session, lemonade_url, job, report_progress, lemonade_load)
        elif job["provider"] == "lmstudio":
            result["sha256"], result["result_path"] = pull_lmstudio(session, lmstudio_url, job, report_progress)
        elif job["provider"] == "unsloth":
            if not unsloth_enabled:
                raise ValueError("Unsloth is disabled in the agent configuration")
            unsloth_scan.download(session, unsloth_url, job["url"], job["file_name"], report_progress,
                                  job.get("runtime_job_id"), expected_bytes=job.get("size_bytes"),
                                  hf_token=job.get("hf_token"))
            result["result_path"] = "unsloth://" + job["url"]
        elif job["provider"] in ("lmstudio-load", "lmstudio-unload"):
            result["sha256"], result["result_path"] = run_lmstudio_action(session, lmstudio_url, job)
        elif job["provider"] in ("llamacpp-load", "llamacpp-unload"):
            llamacpp_scan.action(session, llamacpp_url, job["provider"].split("-", 1)[1], job["file_name"])
            result["result_path"] = "llamacpp://" + job["file_name"]
        elif job["provider"] in ("llamaserver", "llamaserver-load", "llamaserver-unload"):
            if not llamaserver_enabled:
                raise ValueError("llama-server is disabled in the agent configuration")
            name = job["file_name"]
            if job["provider"] == "llamaserver":
                name = llamaserver_scan.download(session, llamaserver_url, name, report_progress,
                                                 bool(job.get("runtime_job_id")), job.get("size_bytes"))
            else:
                llamaserver_scan.action(session, llamaserver_url, job["provider"].split("-", 1)[1], name)
            result["result_path"] = "llamaserver://" + name
        elif job["provider"] == "llamacpp":
            result["sha256"], result["result_path"] = download_llamacpp(
                session, job, llamacpp_dir, llamacpp_restart, report_progress)
        else:
            result["sha256"], result["result_path"] = download_file(session, job, roots, report_progress)
    except (OSError, ValueError, TypeError, AttributeError, KeyError, requests.RequestException) as exc:
        result["error"] = str(exc)[:300]
    post_result(session, base + job["id"] + "/result", headers, result)
    return True

def delete_old(job, roots, hasher=sha256_file):
    """Permanently delete the old version, but only if the verified new file is still intact
    and the old file is exactly the one that was inventoried."""
    old, new = allowed_file(job["path"], roots), allowed_file(job["new_path"], roots)
    if old.resolve() == new.resolve():
        raise ValueError("Old and new paths are the same file")
    if hasher(new) != (job["new_sha"] or "").lower():
        raise ValueError("The new file no longer matches its verified hash; nothing was deleted")
    if hasher(old) != (job["old_sha"] or "").lower():
        raise ValueError("The old file changed since it was inventoried; nothing was deleted")
    os.remove(old)

# Files ComfyUI managers keep next to a model (previews, Civitai info); removed with it.
SIDECARS = (".metadata.json", ".civitai.info", ".preview.png", ".preview.jpg", ".preview.jpeg", ".preview.webp",
            ".png", ".jpg", ".jpeg", ".webp")

MODEL_SUFFIXES = {".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf", ".onnx", ".sft"}

def _shares_sidecars(model):
    """Another model file with the same name stem in the folder ("a.ckpt" next to "a.safetensors") uses the same
    preview and info files, so they stay."""
    try:
        return any(other.stem == model.stem and other.suffix.lower() in MODEL_SUFFIXES and other != model
                   for other in model.parent.iterdir() if other.is_file())
    except OSError:
        return True  # can't tell: keep them

def delete_files(job, roots, hasher=sha256_file):
    """Permanently delete a model file and its hard links, only if it is exactly the inventoried file."""
    files = [allowed_file(p, roots) for p in job["paths"]]
    if not files:
        raise ValueError("Nothing to delete")
    ids = {(s.st_dev, s.st_ino) for s in (f.stat() for f in files)}
    if len(ids) != 1:
        raise ValueError("These paths are no longer the same file; nothing was deleted")
    if hasher(files[0]) != job["sha256"]:
        raise ValueError("The file changed since it was inventoried; nothing was deleted")
    for f in files:
        os.remove(f)
        if _shares_sidecars(f):
            continue
        for suffix in SIDECARS:
            side = f.with_name(f.stem + suffix)
            if side.is_file() and not side.is_symlink():
                side.unlink()

def delete_projectors(paths, llama_root):
    """Delete mmproj-<model file> next to a deleted llama.cpp model: it was downloaded for that model only."""
    for p in paths:
        model = Path(p).resolve()
        if model.parent != llama_root or model.name.lower().startswith("mmproj"):
            continue
        projector = llama_root / ("mmproj-" + model.name)
        if projector.is_file() and not projector.is_symlink():
            projector.unlink()

def process_delete(session, server, token, agent, roots, llamacpp_dir=None, llamacpp_restart=None, unsloth_url="http://127.0.0.1:8888", unsloth_enabled=False,
                   llamaserver_url=llamaserver_scan.DEFAULT_URL, llamaserver_enabled=False,
                   lemonade_url=LEMONADE_URL, lemonade_enabled=True):
    headers = {"X-ModelHarbor-Token": token}
    base = server.rstrip("/") + "/api/deletes/"
    res = session.get(base + "next", params={"agent": agent}, headers=headers, timeout=20)
    res.raise_for_status()
    job = res.json().get("job")
    if not job:
        return False
    error = None
    llama_root = Path(llamacpp_dir).resolve() if llamacpp_dir else None
    try:
        if job.get("device", "").endswith(":unsloth"):
            if not unsloth_enabled:
                raise ValueError("Unsloth is disabled in the agent configuration")
            unsloth_scan.delete_cached(session, unsloth_url, job.get("runtime_meta") or {})
        elif job.get("device", "").endswith(":llamaserver"):
            if not llamaserver_enabled:
                raise ValueError("llama-server is disabled in the agent configuration")
            llamaserver_scan.delete(session, llamaserver_url, job.get("runtime_meta") or {})
        elif job.get("device", "").endswith(":lemonade"):
            if not lemonade_enabled:
                raise ValueError("Lemonade is disabled in the agent configuration")
            lemonade_scan.delete(session, lemonade_url, job.get("runtime_meta") or {})
        else:
            delete_files(job, list(roots) + ([str(llama_root)] if llama_root else []))
            if llama_root:
                delete_projectors(job["paths"], llama_root)
    except (OSError, ValueError, requests.RequestException) as exc:
        error = str(exc)[:300]
    # llama-server only reads its folder at start, so it would keep offering the deleted model.
    if not error and llama_root and any(Path(p).resolve().parent == llama_root for p in job["paths"]):
        restart_error = llamacpp_scan.restart(llamacpp_restart)
        if restart_error:
            llamacpp_scan.LOG.warning(restart_error)
    post_result(session, base + job["id"] + "/result", headers, {"agent": agent, "error": error})
    return True

def process_cleanup(session, server, token, agent, roots):
    headers = {"X-ModelHarbor-Token": token}
    base = server.rstrip("/") + "/api/downloads/"
    res = session.get(base + "cleanup-next", params={"agent": agent}, headers=headers, timeout=20)
    res.raise_for_status()
    job = res.json().get("job")
    if not job:
        return False
    error = None
    try:
        delete_old(job, roots)
    except (OSError, ValueError) as exc:
        error = str(exc)[:300]
    post_result(session, base + job["id"] + "/cleanup-result", headers, {"agent": agent, "error": error})
    return True
