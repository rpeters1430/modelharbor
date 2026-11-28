"""Which GGUF files of a Hugging Face repository llama-server's router can be asked to download.

The router downloads "owner/repo:QUANT" and takes the first file whose path contains the quant (llama.cpp
common/download.cpp, find_best_model). So a file is offered only when its quant names that one file, or that one
set of split files; otherwise the server could fetch a different file than the one the user clicked."""
import re
from pathlib import PurePosixPath

SPLIT = re.compile(r"-(\d{5})-of-(\d{5})$")
TAG = re.compile(r"[-.]([A-Z0-9_]+)$", re.I)
# A quant, not any last word of a file name ("balanced", "1.75bpw"), which llama.cpp would also take for one.
QUANT = re.compile(r"[A-Z]{0,3}Q\d\w*|B?F16|F32|MXFP\d\w*")
# Not models: vision projectors, importance matrices and speculative-decoding drafts.
# Case-sensitive and matched anywhere in the name, as llama.cpp does.
SIDECAR = re.compile(r"mmproj|imatrix|mtp-|dflash-|eagle3-|dspark-")


def _parts(path):
    """(stem without the split suffix, split index or None, split count or None) of a model GGUF, else None."""
    name = PurePosixPath(path or "").name
    if not name.endswith(".gguf") or SIDECAR.search(name):
        return None
    stem = name[:-5]
    split = SPLIT.search(stem)
    if not split:
        return stem, None, None
    return stem[:split.start()], int(split.group(1)), int(split.group(2))


def annotate(files):
    """Set "llamaserver" = {"tag", "size_bytes", "parts"} on every file the router would pick for its quant."""
    models = []
    for f in files:
        f.pop("llamaserver", None)
        parts = _parts(f.get("path"))
        if parts:
            models.append((f, *parts))
    for f, stem, index, count in models:
        match = TAG.search(stem)
        if not match or index not in (None, 1):
            continue  # a split model is downloaded through its first file
        if SIDECAR.search(f["path"]):
            continue  # the server would not list it: it applies the sidecar rule to the folder too
        tag = match.group(1).upper()
        if not QUANT.fullmatch(tag):
            continue
        wanted = re.compile(r"(^|[-./])" + re.escape(tag) + r"[.-]", re.I)
        rivals = [(g, s, i) for g, s, i, _ in models if g is not f and i in (None, 1) and wanted.search(g["path"])]
        # Some repositories publish one quant both whole and split: the same model, so the whole file stands for it.
        twins = [i for g, s, i in rivals if s == stem and PurePosixPath(g["path"]).parent == PurePosixPath(f["path"]).parent]
        if len(twins) < len(rivals) or (count and twins):
            continue  # the quant is ambiguous, or this is the split copy
        shards = [f]
        if count:
            folder = PurePosixPath(f["path"]).parent
            shards = [g for g, s, _, n in models
                      if s == stem and n == count and PurePosixPath(g["path"]).parent == folder]
            if len(shards) != count:
                continue
        sizes = [g.get("size_bytes") for g in shards]
        f["llamaserver"] = {"tag": tag, "size_bytes": sum(sizes) if all(sizes) else None, "parts": len(shards)}
    return files
