"""Browse Civitai, Hugging Face and ModelScope models and mark files already on a PC by exact SHA-256."""
import json
import re
from urllib.parse import quote, urlencode
from fastapi import HTTPException
from .fit import mark_recommended, rate, recommend_file
from .sources import CIVITAI_HOSTS, MAIN_FILE_TYPES, _file_sha, civitai_url, fetch
from .hf_repository import _EXTENSIONS, validate_repo

TYPES = ("Checkpoint", "LORA", "LoCon", "DoRA", "TextualInversion", "VAE", "Controlnet", "Upscaler")
SORTS = ("Most Downloaded", "Highest Rated", "Newest")
# ComfyUI model folder for a downloaded file: the file's own type first, then the model's type.
FILE_FOLDERS = {"VAE": "vae", "Text Encoder": "text_encoders", "UNet": "diffusion_models",
                "Diffusion Model": "diffusion_models", "Upscaler": "upscale_models"}
TYPE_FOLDERS = {"Checkpoint": "checkpoints", "LORA": "loras", "LoCon": "loras", "DoRA": "loras",
                "TextualInversion": "embeddings", "VAE": "vae", "Controlnet": "controlnet", "Upscaler": "upscale_models"}
FOLDERS = sorted(set(FILE_FOLDERS.values()) | set(TYPE_FOLDERS.values()))
# Family subfolders, named like the library's own (comfy-mobile reads a model's family from its folder).
# Matched against the start of Civitai's base model name, so "Flux.1 Krea" is Flux, not Krea 2.
FAMILY_FOLDERS = (("PonyV7", r"pony v7"), ("Pony", r"pony"), ("SD15", r"sd 1"), ("SD2", r"sd 2"),
                  ("SDXL", r"sdxl|illustrious|noobai"), ("SD3", r"sd ?3"), ("Krea2", r"krea 2"), ("Flux", r"flux"), ("Qwen", r"qwen"),
                  ("Wan", r"wan"), ("LTX", r"ltx"), ("Hunyuan", r"hunyuan"), ("MOSS", r"moss"), ("ZImage", r"z ?image"))
FAMILY_PARENTS = {"checkpoints", "loras", "diffusion_models", "controlnet"}
# Families whose Civitai "Checkpoint" files hold only the diffusion model (no VAE or text encoder),
# whatever file type Civitai gives them. ComfyUI loads those from diffusion_models, not checkpoints.
DIFFUSION_ONLY_FAMILIES = {"MOSS"}
CURSOR = re.compile(r"^[A-Za-z0-9|:._-]{1,200}$")
MAX_VERSIONS = 8
# Hugging Face listing filters. "lora" alone is mostly LLM adapters, so LoRAs are paired with a pipeline tag.
HF_KINDS = {"": {"pipeline_tag": "text-to-image"}, "lora": {"pipeline_tag": "text-to-image", "filter": "lora"},
            "image-to-image": {"pipeline_tag": "image-to-image"},
            "i2i-lora": {"pipeline_tag": "image-to-image", "filter": "lora"},
            "image-to-text": {"pipeline_tag": "image-to-text"},
            "text-to-video": {"pipeline_tag": "text-to-video"},
            "image-to-video": {"pipeline_tag": "image-to-video"},
            # Language models llama.cpp can run: the language-model pipelines, GGUF repositories only.
            "llm": {"pipeline_tag": "text-generation", "filter": "gguf"},
            "llm-vision": {"pipeline_tag": "image-text-to-text", "filter": "gguf"},
            "text2text": {"pipeline_tag": "text2text-generation"},
            "video-lora": {"pipeline_tag": "image-to-video", "filter": "lora"}}
# Hugging Face does not provide a universal Civitai-style baseModel field.
# Prefer explicit tags/model-card metadata and mark ambiguous repositories unknown.
HF_BASE_FAMILIES = {
    "sdxl": ("sdxl", "stable-diffusion-xl", "stable diffusion xl", "sdxl 1.0"),
    "sd15": ("sd15", "sd-1.5", "sd1.5", "stable-diffusion-v1-5", "stable diffusion 1.5"),
    "sd3": ("sd3", "sd-3", "sd3.5", "sd-3.5", "stable-diffusion-3", "stable diffusion 3"),
    "flux": ("flux", "flux.1", "flux1", "flux.2", "flux2", "flux-dev", "flux-schnell", "flux-kontext", "kontext"),
    "pony": ("pony", "pony-diffusion"),
    "illustrious": ("illustrious",),
    "qwen-image": ("qwen-image", "qwen image", "qwen-image-edit"),
    "z-image": ("z-image", "zimage", "z_image"),
    "wan": ("wan", "wan2.1", "wan2.2", "wan-video"),
    "ltx": ("ltx", "ltx-video", "ltx2"),
    "hunyuan": ("hunyuan", "hunyuanvideo", "hunyuan-image"),
}
HF_BASE_LABELS = {"sdxl": "SDXL", "sd15": "SD 1.5", "sd3": "SD 3 / 3.5", "flux": "FLUX",
                  "pony": "Pony", "illustrious": "Illustrious",
                  "qwen-image": "Qwen Image", "z-image": "Z-Image",
                  "wan": "Wan Video", "ltx": "LTX Video", "hunyuan": "Hunyuan"}

def huggingface_base_family(model):
    """Best-effort family classification. Unknown is intentionally not a match."""
    tags = [str(t).casefold() for t in (model.get("tags") or []) if isinstance(t, str)]
    # Explicit model-card tags are more reliable than repository names.
    evidence = tags + [str(model.get("base_model") or "").casefold()]
    hits = set()
    for family, aliases in HF_BASE_FAMILIES.items():
        for token in evidence:
            if any(re.search(r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])", token) for alias in aliases):
                hits.add(family)
                break
    if not hits:
        repo = str(model.get("id") or "").casefold()
        for family, aliases in HF_BASE_FAMILIES.items():
            if any(re.search(r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])", repo) for alias in aliases):
                hits.add(family)
    # Pony and Illustrious are SDXL-derived but have distinct LoRA ecosystems.
    if "pony" in hits: hits.discard("sdxl")
    if "illustrious" in hits: hits.discard("sdxl")
    return next(iter(hits)) if len(hits) == 1 else ""

HF_SORTS = {"Trending": "trendingScore", "Most Downloaded": "downloads", "Most Liked": "likes", "Newest": "createdAt"}

def local_shas(db):
    return {r[0] for r in db.execute("SELECT DISTINCT sha256 FROM models WHERE sha256 IS NOT NULL")}

def folder_for(model_type, file_type, base_model=None):
    folder = FILE_FOLDERS.get(file_type) or TYPE_FOLDERS.get(model_type) or "checkpoints"
    family = next((name for name, start in FAMILY_FOLDERS if re.match(start, (base_model or "").lower())), None)
    if folder == "checkpoints" and family in DIFFUSION_ONLY_FAMILIES:
        folder = "diffusion_models"
    return f"{folder}/{family}" if family and folder in FAMILY_PARENTS else folder

def valid_folder(folder):
    parent, _, family = (folder or "").partition("/")
    return parent in FOLDERS and (not family or parent in FAMILY_PARENTS and family in dict(FAMILY_FOLDERS))

# ModelScope's open API filters by task but has no LoRA tag or trending sort; search "lora" for LoRAs.
MS_KINDS = {"": "text-to-image-synthesis", "image-to-image": "image-to-image",
            "text-to-video": "text-to-video-synthesis", "image-to-video": "image-to-video"}
MS_SORTS = {"Most Downloaded": "downloads", "Most Liked": "likes", "Recently Updated": "last_modified"}
MS_PAGE_SIZE = 30

def search_modelscope(query, kind, sort, page, get=fetch):
    """List ModelScope repositories; an empty query lists the top ones for the kind and sort."""
    query = (query or "").strip()
    if len(query) > 120:
        raise HTTPException(422, "Search text too long")
    if kind not in MS_KINDS or sort not in MS_SORTS or not 1 <= page <= 50:
        raise HTTPException(422, "Unsupported filter")
    params = {"filter.task": MS_KINDS[kind], "sort": MS_SORTS[sort], "page_size": MS_PAGE_SIZE, "page_number": page}
    if query:
        params["search"] = query
    body = get("https://www.modelscope.cn/openapi/v1/models?" + urlencode(params))
    data = (json.loads(body) if body else {}).get("data") or {}
    items = []
    for m in data.get("models") or []:
        repo = str(m.get("id") or "")
        try:
            validate_repo(repo)
        except HTTPException:
            continue
        items.append({"provider": "modelscope", "id": repo, "url": "https://modelscope.cn/models/" + repo,
                      "downloads": m.get("downloads"), "likes": m.get("likes"), "created_at": m.get("created_at"),
                      "folder": "loras" if "lora" in repo.casefold() else "checkpoints"})
    more = page * MS_PAGE_SIZE < int(data.get("total_count") or 0) and len(items) > 0
    return {"items": items, "next_cursor": str(page + 1) if more else None}

def modelscope_url(repo, path):
    return "https://modelscope.cn/models/" + quote(repo, safe="/") + "/resolve/master/" + quote(path, safe="/")

def list_modelscope_files(repo, get=fetch):
    """Model files in a ModelScope repository with their published SHA-256, in the Hugging Face listing's shape."""
    repo = validate_repo(repo)
    body = get(f"https://modelscope.cn/api/v1/models/{quote(repo, safe='/')}/repo/files?Revision=master&Recursive=true")
    if not body:
        raise HTTPException(404, "Repository not found on ModelScope")
    files = []
    for f in ((json.loads(body).get("Data") or {}).get("Files") or [])[:9000]:
        path, sha = f.get("Path"), str(f.get("Sha256") or "").lower()
        if f.get("Type") != "blob" or not isinstance(path, str) or not path.lower().endswith(_EXTENSIONS):
            continue
        size = f.get("Size")
        files.append({"path": path, "name": path.rsplit("/", 1)[-1],
                      "size_bytes": size if isinstance(size, int) and size >= 0 else None,
                      "sha256": sha if re.fullmatch(r"[0-9a-f]{64}", sha) else None,
                      "url": "https://modelscope.cn/models/" + quote(repo, safe="/") + "/file/view/master/" + quote(path, safe="/")})
    files.sort(key=lambda x: x["path"].casefold())
    return {"repository": repo, "url": "https://modelscope.cn/models/" + repo + "/files", "files": files}

def search_huggingface(query, kind, sort, get=fetch, base="", author=""):
    """List Hugging Face repositories; an empty query lists the top ones for the kind and sort."""
    query = (query or "").strip()
    if len(query) > 120:
        raise HTTPException(422, "Search text too long")
    if kind not in HF_KINDS or sort not in HF_SORTS or base not in ("", *HF_BASE_FAMILIES):
        raise HTTPException(422, "Unsupported filter")
    params = {**HF_KINDS[kind], "sort": HF_SORTS[sort], "direction": "-1", "limit": 100 if base else 30}
    if query:
        params["search"] = query
    if author:
        params["author"] = author
    body = get("https://huggingface.co/api/models?" + urlencode(params))
    items = []
    for m in json.loads(body) if body else []:
        repo = str(m.get("id") or "")
        if not repo or len(repo) > 193:
            continue
        family = huggingface_base_family(m)
        if base and family != base:
            continue
        lora = "lora" in (m.get("tags") or [])
        tags = [str(t)[:80] for t in (m.get("tags") or []) if isinstance(t, str)]
        pipeline = str(m.get("pipeline_tag") or "")[:80]
        gated = bool(m.get("gated"))
        # Listing metadata is advisory; file-level compatibility is determined after expansion.
        items.append({"provider": "huggingface", "id": repo, "url": "https://huggingface.co/" + repo,
                      "downloads": m.get("downloads"), "likes": m.get("likes"), "created_at": m.get("createdAt"),
                      "updated_at": m.get("lastModified"), "pipeline_tag": pipeline,
                      "tags": tags[:24] + [t for t in tags[24:] if t.startswith("base_model:quantized:")], "gated": gated, "base_family": family,
                      "base_label": HF_BASE_LABELS.get(family, "Unknown / unverified"),
                      "folder": "loras" if lora else "checkpoints"})
    return {"items": items[:30], "base_filter": base,
            "filter_note": "Hugging Face family matching uses published tags and repository names. Unclassified repositories are excluded from family-specific results." if base else ""}

def search_civitai(query, model_type, base_model, sort, cursor, shas, get=fetch, hw=None, host=None):
    query = (query or "").strip()
    if len(query) > 120 or len(base_model or "") > 60:
        raise HTTPException(422, "Search text too long")
    if model_type and model_type not in TYPES:
        raise HTTPException(422, "Unsupported model type")
    if sort not in SORTS:
        raise HTTPException(422, "Unsupported sort")
    if cursor and not CURSOR.fullmatch(cursor):
        raise HTTPException(422, "Invalid page cursor")
    if host is not None and host not in CIVITAI_HOSTS:
        raise HTTPException(422, "Unsupported Civitai host")
    target_host = host or CIVITAI_HOSTS[0]
    nsfw_param = "false" if host == CIVITAI_HOSTS[0] else "true"
    params = {"limit": 20, "nsfw": nsfw_param, "sort": sort}
    params.update({k: v for k, v in (("query", query), ("types", model_type), ("baseModels", base_model),
                                     ("cursor", cursor)) if v})
    body = get(f"https://{target_host}/api/v1/models?{urlencode(params)}")
    data = json.loads(body) if body else {}
    items = []
    for m in data.get("items") or []:
        if not isinstance(m.get("id"), int):
            continue
        nsfw = bool(m.get("nsfw"))
        versions, installed = [], None
        for v in (m.get("modelVersions") or [])[:MAX_VERSIONS]:
            files = []
            for f in v.get("files") or []:
                sha = _file_sha(f)
                if not isinstance(f.get("id"), int) or not sha:
                    continue
                files.append({"id": f["id"], "name": str(f.get("name") or "")[:200], "type": f.get("type"),
                              "primary": bool(f.get("primary")), "size_bytes": int(float(f.get("sizeKB") or 0) * 1024),
                              "on_pc": sha in shas, "folder": folder_for(m.get("type"), f.get("type"), v.get("baseModel")),
                              "fit": rate(str(f.get("name") or ""), int(float(f.get("sizeKB") or 0) * 1024), hw, f.get("metadata")),
                              "recommendation": recommend_file(str(f.get("name") or ""), int(float(f.get("sizeKB") or 0) * 1024), hw, f.get("metadata"))})
            # Pruned/full and fp16/fp32 copies of the weights are variants; VAEs and text encoders are not.
            mark_recommended(files, lambda f: "main" if f["type"] in MAIN_FILE_TYPES else f["type"])
            if any(f["on_pc"] for f in files) and installed is None:
                installed = str(v.get("name") or "")
            versions.append({"id": v.get("id"), "name": str(v.get("name") or "")[:250], "base_model": v.get("baseModel"),
                             "published_at": v.get("publishedAt"), "files": files})
        image = next((i for v in m.get("modelVersions") or [] for i in v.get("images") or []
                      if i.get("type", "image") == "image" and str(i.get("url", "")).startswith("https://")), None)
        items.append({"id": m["id"], "name": str(m.get("name") or "")[:250], "type": m.get("type"), "nsfw": nsfw,
            "url": civitai_url(m["id"], None, True if host == CIVITAI_HOSTS[1] else nsfw), "creator": str((m.get("creator") or {}).get("username") or "")[:100],
            "downloads": (m.get("stats") or {}).get("downloadCount"),
            # Mature previews are hidden in the dashboard unless the viewer turns them on.
            "image": image and {"url": image["url"], "nsfw_level": int(image.get("nsfwLevel") or 0)},
            "installed_version": installed, "latest_installed": bool(versions) and installed == versions[0]["name"],
            "versions": versions})
    next_cursor = str((data.get("metadata") or {}).get("nextCursor") or "") or None
    return {"items": items, "next_cursor": next_cursor if next_cursor and CURSOR.fullmatch(next_cursor) else None}

def mark_huggingface(listing, shas):
    return {**listing, "files": [{**f, "on_pc": bool(f.get("sha256")) and f["sha256"].lower() in shas}
                                 for f in listing["files"]]}
