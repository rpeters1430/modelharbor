# Source identification and update checks

ModelHarbor identifies models by **exact file hash**, not by filename, and checks the source for newer versions. Identification and update checks download, replace and delete nothing; files change on the PC only after you press **Download update** (see below).

## How it works

1. **The PC's agent:** during each inventory sync it computes the SHA-256 of every ComfyUI model file and sends it with the inventory. Hashes are cached in `hashes.json` in the agent's config folder (`%APPDATA%\ModelHarbor` on Windows, `~/.config/ModelHarbor` on Linux) and recomputed only when a file's size or modified time changes. Hard links are hashed once. The first sync reads the whole library (roughly 10–15 minutes per 750 GB on NVMe). Set `"hash_models": false` in `agent.json` to turn this off.
2. **NAS background checker** (every 5 minutes, bounded and rate-limited):
   - **Civitai:** each new hash is looked up with `/api/v1/model-versions/by-hash/{sha256}` on `civitai.com`, falling back to `civitai.red`. A hit is an exact match: model, version, base model and trigger words are stored. For LoRAs the recommended weight is stored too: the median strength the LoRA was used at in the version's example images (matched by version id, resource name or `<lora:name:weight>` tag), or none when the images don't say. LoRAs identified before this was added are read from their version once. comfy-mobile reads these through `GET /api/models` to fill trigger words and strengths. Hashes Civitai doesn't know are retried weekly.
   - **Civitai updates:** once a day per model, `/api/v1/models/{id}` is read. An update is a version with the **same name apart from a higher version number** (`Turbo v1.0 → Turbo v3.0`), for the same base model, that contains the **same kind of file** you have (main weights, text encoder, VAE…). Inpainting, DMD, quantized, other-base versions, and files Civitai can't place are not reported.
   - **Ollama:** once a day per model, the registry manifest is fetched from `registry.ollama.ai`. Its SHA-256 is the digest Ollama reports locally, so a different value means a newer build. Models pulled from other registries are skipped.
   - **Hugging Face:** matches you selected after verification are rechecked daily; a changed SHA-256 on `main` is reported as an update.
3. **Dashboard:** rows show `✓ Civitai` / `⬆ Update`, the details dialog shows the source, base model, trigger words and links, and the library has an **Updates available only** filter. Mature models link to `civitai.red`.

Hugging Face verification requests now resolve instantly from the inventory hash; the hash worker is only needed for files the agent could not hash.

Set `MODELHARBOR_SOURCE_CHECKS=0` on the container to turn off all outbound checks.

## Downloading updates

Open a model with **⬆ Update** in the dashboard and press **Download update**. Nothing downloads without that press.

- The NAS decides exactly which file to fetch and the SHA-256 it must have: for Civitai, the file of the same kind (main weights, text encoder, VAE…) in the newer version; for Hugging Face, the changed file on `main`; for Ollama, the newer build of the same tag.
- The PC's agent's background task downloads it **next to the old file**, only from `civitai.com`, `civitai.red`, `huggingface.co` or `modelscope.cn`, after checking free disk space. The file is written as `.partial`, its SHA-256 is checked, and only then is it renamed. A mismatch deletes the partial file.
- A download never overwrites anything. An existing file with the same name stops the download. Hugging Face copies get a hash suffix (`name.1a2b3c4d.safetensors`) because the upstream filename is unchanged.
- Ollama updates run `ollama pull` for the same tag through the local Ollama API.
- The new file appears in the dashboard after the next inventory sync.
- Once the download has finished and passed its hash check, the new file **replaces the old one automatically**: it takes over the old file's source link (shown as identified straight away, with no update left) and the old file is queued for deletion. Pressing **Download update** is the consent to this. The agent re-hashes both files first and permanently deletes the old one only if the new file still matches its verified hash and the old file is exactly the one in the inventory. Otherwise nothing is deleted and the reason is shown. A rescan runs afterwards so the dashboard updates.
- A file linked by hand to different contents (your own conversion, say) is **not** deleted automatically, because the update is in the original format. **Delete old version** appears for it instead, and also after an automatic delete that failed; nothing is deleted until you confirm.
- Ollama needs no cleanup, because a pull replaces the old build.

### Update all

**Update all** (in the Updates card on Overview, and in the Library while the Updates filter is on) queues a download for every model with an update, after one confirmation. Each file is queued once, even when it has several hard-linked names, and a file that already has a download in progress is left alone. Lemonade and LM Studio models are skipped, because those servers keep their own copies, and so is any update the NAS can't fetch with a verified hash (a Civitai version without a matching file, for example). The dashboard lists what was skipped and why. Models on an LLM server the agent can't reach right now aren't included. Everything else works as for a single **Download update**, including replacing the old file once the new one is verified.

### Download tokens

Some downloads need an account: gated or private Hugging Face models, and some Civitai models. Enter the tokens once, in the dashboard's **Tokens ⚙** (top right). The NAS keeps them encrypted, uses the Hugging Face token to read gated files' SHA-256, and sends the PC's agent the right token with each download. Nothing needs setting on the PCs. See [Where each token goes](TOKENS.md), including the LLM servers that need their own token.

Set `"downloads_enabled": false` in `agent.json` to turn downloads off on that PC.

## Linking a model by hand

### Same weights, edited file info

A safetensors file stores its info (trigger words, training settings) in a header before the weights. Editing or stripping that header changes the file's SHA-256 but not the model. The PC's agent therefore also hashes the weights alone, which is Civitai's AutoV3, and files the full hash doesn't find are looked up by it. Such a match is shown as "same weights; file info differs" and counts as verified. Adding this hash makes the agent re-read each safetensors file once after updating.

### Checking search results

Searching Civitai under **Find model online** compares every file in the results with yours:

- **✓ Found your file**: identical, or the same weights. Press the link button; this is safe.
- **≈ Same size, different contents**: probably an edited or re-saved copy. Not a safe match.
- **✗ Not your file**: the result lists that model's file sizes next to yours.

When nothing matches, the dashboard says so. The file may be a deleted version, a re-upload, or from another site: try another search or press **Mark as local only**. **Link anyway** is only for a conversion you made yourself (see below).

For a file the hash lookup didn't find, open it, search Civitai under **Find model online**, and press **Link to my file** on the right result. Pick the version and file you have: **✓** marks a file whose SHA-256 is identical to yours, which links as an exact match. Linking to a different file asks first and is shown as "linked by hand, hash differs". Update checks and downloads work either way, and downloads are still verified against the new file's published hash. **Unlink** removes the link, and the file is looked up by hash again.

## Browsing and downloading new models

The **Browse** tab searches Civitai (`civitai.com` for normal results, or `civitai.red` for mature results — filter by type, base model and sort, with Load more) or Hugging Face (filter by image models, image LoRAs, image editing, text-to-video, image-to-video or video LoRAs; sort by trending, downloads, likes or newest). Leave the search empty on any site to list the top models for the filters.
- **ModelScope** (Alibaba's model hub, with official Qwen, Wan and Z-Image releases and many ComfyUI repackages) is browsed like Hugging Face: filter by image models, image editing, text-to-video or image-to-video, sort by downloads, likes or recently updated, with Load more. It has no LoRA filter, so search "lora". Files are matched by their published SHA-256 and downloaded from `modelscope.cn` only; no key is needed for public models. ModelScope is used for browsing and downloading only, not for identifying existing files or update checks.

- Every file is compared with your inventory by **SHA-256**: **✓ On your PC** means you already have exactly that file. "Other version on your PC" means you have a different version of the model.
- **Download** queues the file for your PC. The NAS takes the URL, file name and expected hash from the provider, never from the browser. The agent saves it into a fixed ComfyUI folder under your first configured models root and keeps it only if the hash matches:
  - Civitai: by file type, then model type. LoRA/LyCORIS → `loras`, Checkpoint → `checkpoints`, UNet/Diffusion Model → `diffusion_models`, Text Encoder → `text_encoders`, VAE → `vae`, Embedding → `embeddings`, ControlNet → `controlnet`, Upscaler → `upscale_models`.
  - Civitai files for a known base model go into a family subfolder named like your library's own, so ComfyUI and comfy-mobile group them: `SD15`, `SD2`, `SDXL` (also Illustrious and NoobAI), `Pony`, `PonyV7`, `Krea2`, `Flux`, `Qwen`, `Wan`, `LTX`, `MOSS`, `ZImage`. This applies under `checkpoints`, `loras`, `diffusion_models` and `controlnet`, for example `loras/SDXL`. MOSS checkpoints from Civitai go into `diffusion_models/MOSS` rather than `checkpoints/MOSS`, because they hold only the diffusion model (load them with ComfyUI's Load Diffusion Model node).
  - Hugging Face and ModelScope: the folder you pick on the card (default `loras`, or the detected family folder such as `loras/MOSS`).
- **Paste a Hugging Face link:** paste any Hugging Face model or LoRA link (e.g. `https://huggingface.co/axiomofmind/Moss-image-nsfw-uncensored-lora` or a direct `.safetensors` file link) into the link input or Browse search box. ModelHarbor inspects the repository, figures out what base model it is (e.g. `MOSS`) and what kind of model it is (e.g. LoRA), selects the correct ComfyUI folder (`loras/MOSS`), recommends the primary ComfyUI file to download (or lets you browse and download any file in the repo), links it to the Hugging Face page in your inventory, and tracks updates on `main`.
- A finished download requests a rescan, so the card and library show it as on your PC.
- With more than one PC connected, a **Download to** picker chooses which one.
- Mature preview images are hidden unless **Show mature previews** is ticked. That setting is remembered per browser.

### Converted files

A file you converted yourself (fp8, GGUF, a different precision) has a different SHA-256 from anything on the site, so the hash lookup can't find it. Open it, search under **Find model online** (the search box drops conversion words like `fp8` or `Q4_K_M` from the name so the original turns up), and press **Link to my file** on the original. It is remembered by your file's hash as "linked by hand, hash differs", and update checks work. An update downloads the original format, so convert it again before deleting your old file.

## Suggestions for your PC

The PC's agent reports its GPU, VRAM and RAM with each sync (from the Windows registry, or Linux sysfs and `nvidia-smi`, so ComfyUI need not be running). Browse rates every file for the PC in **Download to**:

- **✓ Fits in your VRAM**: the weights fit with about 2 GB to spare.
- **⚠ Bigger than your VRAM**: ComfyUI offloads to RAM, so it runs slower. Older pickle files (`.ckpt`, `.pt`) and fp32 copies are flagged too.
- **✗ Won't run**: NVIDIA-only formats (NVFP4, MXFP4, SVDQuant/Nunchaku) on an AMD or Intel GPU, or too big for the PC.

When a version or repository offers the same model in several precisions (fp16, fp8, GGUF Q8/Q4…, pruned or full), **★ Best for your PC** marks the highest-precision copy that fits in VRAM, or the smallest one that runs if none fits.

For a pasted Hugging Face link, the **★ Recommended** file changes with **Save into**. For ComfyUI it is the best copy for the PC's GPU, as above. For an LLM server (llama.cpp, Ollama, Lemonade, LM Studio) it is the largest single-file GGUF quant that fits that server's PC with room for an 8K context, preferring Q8_0 over an unquantized F16/BF16, or the smallest one that runs if none fits. llama.cpp and Ollama are rated for the agent's own PC; Lemonade and LM Studio for the PC they report. Without hardware information it suggests Q4_K_M. A file named in the link itself stays selected. See [llama.cpp or Ollama?](LLAMACPP.md#llamacpp-or-ollama) for the per-file runtime hint.

## Deleting files from a PC

Open a ComfyUI file and press **Delete from <PC>…**. The confirmation lists every path. Copies that are hard links of the same file (a family folder next to the loose file) are deleted together, because deleting only one would free no space. The agent re-checks the SHA-256 first and deletes nothing if the file changed. Preview images and `.metadata.json`/`.civitai.info` files with the same name go too, unless another model file with that name is still in the folder (`a.ckpt` next to `a.safetensors`): those files belong to it as well, so they stay. Set `"deletes_enabled": false` in `agent.json` to turn this off on a PC.

## Storage and cleanup

The **Storage** tab shows how much space your models use on each PC and by model type, and where you could get some back:

- **Duplicate copies**: ComfyUI and llama.cpp files on the same PC with the same SHA-256 under different paths. Hard links (the same file under two names) are not duplicates and aren't counted, because deleting one frees nothing. Each group shows the space wasted; **Keep only this** deletes the other copies, and **Delete N extra copies** keeps the oldest copy in every group. Nothing is deleted before you confirm the list of paths. Deletes go through the PC's agent as above: it re-checks each file's hash first, and a PC with deletes turned off refuses them.
- **Space you could get back**: the 16- and 32-bit diffusion models and text encoders that [int8 conversion](#converted-files) would roughly halve, with a shortcut to the Convert tab, and your largest models.

Read-only (viewer) tokens see the figures but not the delete buttons.

## Unmatched files and auto-matching

The overview's **N to match →** (under "files identified") opens the library filtered to **Unmatched only**: hashed ComfyUI files no site has identified yet. For each one, open it and either:

- search under **Find model online** and use **Link to my file** (Civitai) or **Browse Hugging Face collection** to match it, or
- press **Mark as local only** for your own LoRAs and merges that are on no site. They are tagged "Local only" and leave the list; **Show in Unmatched again** undoes it.

- **Embedded safetensors metadata:** During scans, the PC's agent inspects safetensors headers for `modelspec.trigger_phrase`, `ss_trained_words`, `ss_tag_frequency`, base model version hints, and titles without loading heavy weights. Trigger words and base models are automatically populated in the model details even before online matching.
- **Reverse match suggestions:** When opening any unmatched model, ModelHarbor automatically searches Civitai and Hugging Face for matching candidates. High-confidence candidates (exact hash matches, same-weight conversions, or name matches) appear under **⚡ Suggested online matches** with a 1-click **Link to this model** button for Civitai or Hugging Face.
- **Auto-match wizard button:** In the Library view when filtered to unmatched models, **⚡ Auto-match candidates** lets you step through remaining unmatched files quickly.

Links and local-only marks are stored by the file's SHA-256, so they survive rescans, renames and moves.

## LoRA prompt tools, companion warnings & download tray

- **1-Click LoRA Prompt & Trigger Copy:** Model detail dialogs for LoRAs include quick copy buttons for `<lora:name:1.0>`, `<lora:name:1.0>, triggers...`, and full trigger phrases. In addition, individual trigger words appear as clickable chips that copy each word on click with instant visual feedback.
- **Companion / Prerequisite Model Warnings:** When inspecting or viewing a LoRA, LyCORIS, or ControlNet that requires a specific base model family (such as `MOSS`, `Flux`, `Wan`, `SDXL`), ModelHarbor checks your installed checkpoints and diffusion models. If you don't have the base model installed, an alert appears with a 1-click button to jump directly to Browse for compatible checkpoints.
- **Compatible with Installed Models Filter:** In the Browse tab, ticking **Compatible with installed base models** filters Civitai and Hugging Face listings to show only models matching the base architectures you currently have on your PC.
- **Active Download Queue Tray:** A docked download tray at the bottom right displays real-time progress for active, queued, and completed downloads with progress bars and verified destination paths.
