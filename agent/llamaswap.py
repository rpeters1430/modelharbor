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
import shlex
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


def parse_llama_args(args):
    """Extract {"context_length": int | None, "thinking": "on" | "off" | "auto" | None} from llama-server args."""
    if isinstance(args, str):
        try:
            tokens = shlex.split(args)
        except ValueError:
            tokens = args.split()
    else:
        tokens = [str(a) for a in (args or [])]
    context_length = None
    thinking = None
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        nxt = tokens[i + 1] if i + 1 < len(tokens) else None
        if tok in ("-c", "--ctx-size") and nxt is not None:
            try:
                val = int(nxt)
                if val > 0:
                    context_length = val
            except ValueError:
                pass
            i += 2
            continue
        if tok.startswith(("-c=", "--ctx-size=")):
            try:
                val = int(tok.split("=", 1)[1])
                if val > 0:
                    context_length = val
            except ValueError:
                pass
            i += 1
            continue
        if tok in ("--reasoning", "-rea") and nxt is not None:
            val = nxt.strip().lower()
            if val in ("on", "off", "auto"):
                thinking = val
            i += 2
            continue
        if tok.startswith(("--reasoning=", "-rea=")):
            val = tok.split("=", 1)[1].strip().lower()
            if val in ("on", "off", "auto"):
                thinking = val
            i += 1
            continue
        if tok == "--reasoning-budget" and nxt is not None:
            try:
                val = int(nxt)
                thinking = "off" if val == 0 else "on"
            except ValueError:
                pass
            i += 2
            continue
        if tok.startswith("--reasoning-budget="):
            try:
                val = int(tok.split("=", 1)[1])
                thinking = "off" if val == 0 else "on"
            except ValueError:
                pass
            i += 1
            continue
        if tok == "--chat-template-kwargs" and nxt is not None:
            try:
                kw = json.loads(nxt)
                if isinstance(kw, dict) and isinstance(kw.get("enable_thinking"), bool):
                    thinking = "on" if kw["enable_thinking"] else "off"
            except ValueError:
                pass
            i += 2
            continue
        if tok.startswith("--chat-template-kwargs="):
            try:
                kw = json.loads(tok.split("=", 1)[1])
                if isinstance(kw, dict) and isinstance(kw.get("enable_thinking"), bool):
                    thinking = "on" if kw["enable_thinking"] else "off"
            except ValueError:
                pass
            i += 1
            continue
        i += 1
    return {"context_length": context_length, "thinking": thinking}


def apply_llama_args(args, context_length=None, thinking=None):
    """Return a new list of llama-server tokens with context_length and/or thinking updated,
    preserving all other user flags."""
    if isinstance(args, str):
        tokens = shlex.split(args)
    else:
        tokens = [str(a) for a in (args or [])]

    out = []
    ctx_written = False
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        nxt = tokens[i + 1] if i + 1 < len(tokens) else None
        if context_length is not None:
            if tok in ("-c", "--ctx-size") and nxt is not None:
                if not ctx_written:
                    out.extend(["-c", str(int(context_length))])
                    ctx_written = True
                i += 2
                continue
            if tok.startswith(("-c=", "--ctx-size=")):
                if not ctx_written:
                    out.extend(["-c", str(int(context_length))])
                    ctx_written = True
                i += 1
                continue
        if thinking is not None:
            if tok in ("--reasoning", "-rea", "--reasoning-budget") and nxt is not None:
                i += 2
                continue
            if tok.startswith(("--reasoning=", "-rea=", "--reasoning-budget=")):
                i += 1
                continue
            if tok == "--chat-template-kwargs" and nxt is not None:
                try:
                    kw = json.loads(nxt)
                    if isinstance(kw, dict) and "enable_thinking" in kw:
                        kw.pop("enable_thinking", None)
                        if kw:
                            out.extend(["--chat-template-kwargs", json.dumps(kw, separators=(",", ":"))])
                        i += 2
                        continue
                except ValueError:
                    pass
            elif tok.startswith("--chat-template-kwargs="):
                try:
                    kw = json.loads(tok.split("=", 1)[1])
                    if isinstance(kw, dict) and "enable_thinking" in kw:
                        kw.pop("enable_thinking", None)
                        if kw:
                            out.extend(["--chat-template-kwargs", json.dumps(kw, separators=(",", ":"))])
                        i += 1
                        continue
                except ValueError:
                    pass
        out.append(tok)
        i += 1

    if context_length is not None and not ctx_written:
        out.extend(["-c", str(int(context_length))])
    if thinking in ("on", "off"):
        out.extend(["--reasoning", thinking])
    return out


_CMD_LINE = re.compile(r"^([ \t]*)cmd[ \t]*:[ \t]*(.*)$")
_BLOCK_SCALAR = re.compile(r"^[|>][+-]?(?:\s+#.*)?$")


def _find_cmd_span(lines):
    """Return (start_idx, end_idx_exclusive, indent, cmd_string) for the first cmd: entry, or None."""
    for idx, line in enumerate(lines):
        m = _CMD_LINE.match(line)
        if not m:
            continue
        indent, rest = m.group(1), m.group(2).strip()
        if not rest or _BLOCK_SCALAR.match(rest):
            end = idx + 1
            parts = []
            while end < len(lines):
                sub = lines[end]
                if not sub.strip():
                    end += 1
                    continue
                sub_indent = len(sub) - len(sub.lstrip(" \t"))
                if sub_indent <= len(indent):
                    break
                parts.append(sub.strip())
                end += 1
            return idx, end, indent, " ".join(parts)
        if rest.startswith('"'):
            try:
                cmd = json.loads(rest)
            except ValueError:
                cmd = rest.strip('"')
        elif rest.startswith("'"):
            inner = rest[1:-1] if rest.endswith("'") and len(rest) >= 2 else rest[1:]
            cmd = inner.replace("''", "'")
        else:
            cmd = re.sub(r"\s+#.*$", "", rest).strip()
        return idx, idx + 1, indent, str(cmd)
    return None


def extract_cmd(yaml_text):
    """Extract the llama-server cmd string from a llama-swap model YAML file, or None."""
    span = _find_cmd_span((yaml_text or "").splitlines())
    return span[3] if span else None


def replace_cmd(yaml_text, new_cmd):
    """Replace cmd: in a llama-swap YAML file and mark it as user/dashboard-edited so sync() preserves it."""
    lines = (yaml_text or "").splitlines()
    span = _find_cmd_span(lines)
    if not span:
        raise ValueError("Could not find a cmd entry in the llama-swap YAML file")
    start, end, indent, _ = span
    lines[start:end] = [f"{indent}cmd: {quote(new_cmd)}"]
    # Remove the auto-generated marker so llamaswap.sync() won't overwrite dashboard edits.
    if lines and lines[0].startswith(MARK):
        if len(lines) > 1 and lines[1].startswith("# Written by ModelHarbor"):
            lines[:2] = ["# Edited via ModelHarbor."]
        else:
            lines[:1] = ["# Edited via ModelHarbor."]
    return "\n".join(lines) + "\n"


def read_model_config(config_dir, mid, default_args=None):
    """Read current context_length and thinking mode for a model from its llama-swap YAML (or defaults)."""
    if config_dir and SAFE_ID.fullmatch(mid or ""):
        target = Path(config_dir) / f"{mid}.yaml"
        if target.is_file():
            try:
                cmd = extract_cmd(target.read_text(encoding="utf-8"))
                if cmd:
                    parsed = parse_llama_args(cmd)
                    return {"context_length": parsed["context_length"],
                            "thinking": parsed["thinking"] or "auto", "has_file": True}
            except (OSError, UnicodeDecodeError):
                pass
    parsed = parse_llama_args(DEFAULT_ARGS if default_args is None else default_args)
    return {"context_length": parsed["context_length"],
            "thinking": parsed["thinking"] or "auto", "has_file": False}


def update_model_config(models_dir, config_dir, mid, context_length=None, thinking=None,
                        args=None, ttl=DEFAULT_TTL, server="llama-server"):
    """Update a model's llama-swap YAML with new context_length and/or thinking flag, preserving other flags."""
    if not config_dir:
        raise ValueError("llama-swap is not configured: set llamaswap_config_dir in agent.json")
    if not SAFE_ID.fullmatch(mid or ""):
        raise ValueError("Unsupported llama-swap model id")
    if thinking is not None and thinking not in ("on", "off", "auto"):
        raise ValueError("Unsupported thinking mode")
    config_dir = Path(config_dir)
    config_dir.mkdir(parents=True, exist_ok=True)
    target = config_dir / f"{mid}.yaml"
    if target.is_symlink():
        raise ValueError("Refusing to edit a symlinked llama-swap config file")
    if target.exists():
        current = target.read_text(encoding="utf-8")
    else:
        if not models_dir or not Path(models_dir).is_dir():
            raise ValueError("llama.cpp models folder is not configured or missing")
        found = models(models_dir)
        if mid not in found:
            raise ValueError(f"Model {mid} was not found in {models_dir}")
        path, projector = found[mid]
        current = _with_mark(render(mid, path, projector, args, ttl, server))
    cmd = extract_cmd(current)
    if not cmd:
        raise ValueError(f"No cmd entry found in {target.name}")
    new_tokens = apply_llama_args(cmd, context_length=context_length, thinking=thinking)
    new_cmd = " ".join(_shell(t) for t in new_tokens)
    updated = replace_cmd(current, new_cmd)
    _replace(target, updated)
    parsed = parse_llama_args(new_tokens)
    return {"context_length": parsed["context_length"], "thinking": parsed["thinking"] or "auto"}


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
