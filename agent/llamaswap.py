"""Keep one llama-swap model file per GGUF in the llama.cpp models folder.

llama-swap (https://github.com/mostlygeek/llama-swap) starts llama-server on demand for whichever model a request
names. Started with `-config-dir <llamaswap_config_dir> -watch-config`, it merges every *.yaml file in that folder
and reloads when one changes, so a model the agent downloads is offered a few seconds later, without a restart.

Each model gets `<model id>.yaml`, where the id is the file name without .gguf (the same id llama-server's router
uses, so dashboard statuses line up). Once you edit a file (context size, sampling, anything), the agent never
touches it again. A file still exactly as the agent wrote it is refreshed when it falls out of date, such as when
the model's mmproj-<id>.gguf projector arrives after the model, or the default flags change. When a model's GGUF is deleted, its file is
removed too, but only if it is still exactly as the agent wrote it; an edited file is left for you to remove.

Run by hand: python llamaswap.py [--config ~/.config/ModelHarbor/agent.json]
"""
import argparse
import hashlib
import json
import logging
import os
import re
import tempfile
from pathlib import Path

LOG = logging.getLogger("modelharbor.llamaswap")
# Sensible for one GPU: llama-server's --fit (on by default) sets GPU layers to what fits next to this context.
DEFAULT_ARGS = ["-c", "32768", "-fa", "on", "--jinja"]
DEFAULT_TTL = 900
SPLIT = re.compile(r"-0*1-of-\d+$", re.IGNORECASE)
LATER_SPLIT = re.compile(r"-\d+-of-\d+$", re.IGNORECASE)
MARK = "# modelharbor-generated sha256="
# llama-swap macros and YAML-sensitive characters are kept out of ids; anything else gets a file of its own.
SAFE_ID = re.compile(r"^[\w.+-]{1,200}$")


def is_projector(path):
    return path.name.lower().startswith("mmproj")


def model_id(path):
    """File name without .gguf, and without -00001-of-0000N for the first part of a split model."""
    stem = path.name[:-5] if path.name.lower().endswith(".gguf") else path.name
    return SPLIT.sub("", stem)


def models(models_dir):
    """{id: (model path, projector path or None)} for the GGUFs directly in the folder.
    A projector belongs to a model when it is named mmproj-<id>.gguf (or <id>.mmproj.gguf)."""
    files = [p for p in sorted(Path(models_dir).iterdir())
             if p.suffix.lower() == ".gguf" and p.is_file() and not p.name.endswith(".partial")]
    names = {p.name.lower(): p for p in files}
    found = {}
    for path in files:
        stem = path.name[:-5]
        if is_projector(path) or stem.lower().endswith(".mmproj") or (LATER_SPLIT.search(stem) and not SPLIT.search(stem)):
            continue
        mid = model_id(path)
        if not SAFE_ID.fullmatch(mid):
            LOG.warning("Skipping %s: llama-swap needs a simpler file name", path.name)
            continue
        projector = names.get(f"mmproj-{mid}.gguf".lower()) or names.get(f"{mid}.mmproj.gguf".lower())
        found[mid] = (path, projector)
    return found


def quote(value):
    """A YAML double-quoted scalar (JSON strings are valid YAML)."""
    return json.dumps(str(value))


def render(mid, path, projector=None, args=None, ttl=DEFAULT_TTL, server="llama-server"):
    """The body of one model's file. ${PORT} is filled in by llama-swap."""
    cmd = [server, "--port", "${PORT}", "-m", str(path)]
    if projector:
        cmd += ["--mmproj", str(projector)]
    cmd += list(DEFAULT_ARGS if args is None else args)
    body = ["models:", f"  {quote(mid)}:",
            "    cmd: " + quote(" ".join(_shell(a) for a in cmd)),
            f"    ttl: {int(ttl)}"]
    return "\n".join(body) + "\n"


def _shell(arg):
    """llama-swap splits cmd like a shell; quote paths with spaces."""
    return arg if re.fullmatch(r"[\w@%+=:,./${}-]+", arg) else "'" + arg.replace("'", "'\\''") + "'"


def _with_mark(body):
    return f"{MARK}{hashlib.sha256(body.encode()).hexdigest()}\n# Written by ModelHarbor. Edit freely: once you change it, ModelHarbor leaves it alone.\n{body}"


def _untouched(text):
    """True when a file is still exactly what the agent wrote."""
    first, _, rest = text.partition("\n")
    if not first.startswith(MARK):
        return False
    _, _, body = rest.partition("\n")
    return hashlib.sha256(body.encode()).hexdigest() == first[len(MARK):].strip()


def _write_new(target, text):
    """Create target atomically; never replace an existing file (os.link fails if it exists)."""
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", suffix=".part", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            out.write(text)
        os.link(tmp, target)
    finally:
        os.unlink(tmp)


def _replace(target, text):
    """Swap in new contents atomically, so llama-swap never reads half a file."""
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", suffix=".part", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            out.write(text)
        os.replace(tmp, target)
    except BaseException:
        os.unlink(tmp)
        raise


def sync(models_dir, config_dir, args=None, ttl=DEFAULT_TTL, server="llama-server"):
    """Add a file for each new model and remove untouched files of models that are gone.
    Returns (added ids, removed ids)."""
    if not models_dir or not config_dir:
        return [], []
    models_dir, config_dir = Path(models_dir), Path(config_dir)
    if not models_dir.is_dir():
        raise ValueError(f"llama.cpp models folder does not exist: {models_dir}")
    config_dir.mkdir(parents=True, exist_ok=True)
    found = models(models_dir)
    added, removed, updated = [], [], []
    for mid, (path, projector) in found.items():
        target = config_dir / f"{mid}.yaml"
        text = _with_mark(render(mid, path, projector, args, ttl, server))
        if target.exists() or target.is_symlink():
            # Still exactly as written, but out of date (its projector arrived, or the default flags changed).
            try:
                current = target.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            if not target.is_symlink() and _untouched(current) and current != text:
                _replace(target, text)
                updated.append(mid)
            continue
        try:
            _write_new(target, text)
            added.append(mid)
        except FileExistsError:
            pass
    for existing in sorted(config_dir.glob("*.yaml")):
        if existing.stem in found or existing.is_symlink():
            continue
        try:
            text = existing.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if not _untouched(text):
            continue  # yours, or edited: not ours to delete
        # Only remove a file that points into this models folder at a GGUF that is gone.
        if str(models_dir) in text or json.dumps(str(models_dir))[1:-1] in text:
            existing.unlink()
            removed.append(existing.stem)
    if added or removed or updated:
        LOG.info("llama-swap: added %s, updated %s, removed %s", added or "none", updated or "none", removed or "none")
    return added, removed


def sync_config(cfg):
    """sync() with the agent's settings. Safe to call when llama-swap is not set up."""
    return sync(cfg.get("llamacpp_models_dir"), cfg.get("llamaswap_config_dir"), cfg.get("llamaswap_args"),
                cfg.get("llamaswap_ttl", DEFAULT_TTL), cfg.get("llamaswap_server", "llama-server"))


def default_config_path():
    base = os.environ.get("APPDATA") if os.name == "nt" else os.environ.get("XDG_CONFIG_HOME")
    return Path(base or Path.home() / ".config") / "ModelHarbor" / "agent.json"


def main():
    parser = argparse.ArgumentParser(description="Write llama-swap model files for the llama.cpp models folder")
    parser.add_argument("--config", type=Path, default=default_config_path())
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = json.loads(parser.parse_args().config.read_text(encoding="utf-8"))
    if not cfg.get("llamaswap_config_dir"):
        parser.error("set llamaswap_config_dir in the agent's config")
    added, removed = sync_config(cfg)
    print(f"added {len(added)}, removed {len(removed)}")


if __name__ == "__main__":
    main()
