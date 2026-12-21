# ModelHarbor

Unsloth Desktop and Studio setup is documented in [docs/UNSLOTH.md](docs/UNSLOTH.md).

Self-hosted, mobile-friendly AI model inventory and management dashboard for **ComfyUI**, **llama.cpp**, **Ollama**, **Lemonade Server** and **LM Studio**. Designed for a lightweight Docker deployment on NAS hardware, with an inventory agent for Windows and Linux PCs.

## Features

- Responsive, dark-themed model inventory dashboard for mobile and desktop.
- Search, model type filters, device filters, and model detail views.
- SQLite-backed inventory API with token authentication.
- ComfyUI scanner and job agent for Windows and Linux. Downloads go straight into the matching ComfyUI model folder. See [Linux agent setup](docs/LINUX_AGENT.md).
- Storage tab: disk use per PC and per model type, duplicate copies of the same file with one-click cleanup (hard links don't count, and the oldest copy is kept), int8 savings and the largest models. **Update all** queues every available update at once. See [docs/SOURCES_AND_UPDATES.md](docs/SOURCES_AND_UPDATES.md#storage-and-cleanup).
- Convert tab: shrink diffusion models and text encoders (those that don't fit the GPU first) to ComfyUI's `int8_convrot` format on the PC, optionally deleting the original once the copy is verified, and recognise your own conversions. See [docs/WINDOWS_AGENT.md](docs/WINDOWS_AGENT.md).
- Paste an Ollama website link in **Browse → Inspect link**, or choose **Ollama** and enter `model:tag`. Select the PC and click **Download**. The PC’s agent asks local Ollama to pull the exact tag, including bundled layers and configuration. Progress and failures appear in the download tray. Names without a tag use `latest`; Ollama must be running on the PC.
- llama.cpp: hash-checked Hugging Face GGUF downloads straight into `llama-server`'s models folder, which then restarts so the model is ready. With [llama-swap](https://github.com/mostlygeek/llama-swap), the agent writes a model file for each GGUF instead. See [llama.cpp setup](docs/LLAMACPP.md).
- llama-server in router mode, on this PC or another: view, download, load, unload and delete its models through its API, and find the best GGUF for its hardware under **Browse → Best for llama.cpp**.
- Ollama, Lemonade and LM Studio inventory from their local APIs, with one-click import of Hugging Face GGUF files. Each is shown only while the PC's agent can reach it. LM Studio also supports queued load/unload actions; see [LM Studio setup](docs/LMSTUDIO.md).
- Edit installed LLM settings from the model details panel: pick or type a context length (reloading active models in place across llama-swap, Ollama, LM Studio, and Lemonade) and toggle thinking mode on or off for reasoning models in llama-swap and Lemonade.
- Multi-platform Docker image published to GitHub Container Registry (GHCR).

> **Current scope:** Exact SHA-256 source identification applies to files with accessible local hashes. Runtime-managed Ollama, Lemonade and LM Studio models use their respective APIs; LM Studio downloads are provider-managed and are not SHA-256 verified by ModelHarbor. See [docs/SOURCES_AND_UPDATES.md](docs/SOURCES_AND_UPDATES.md).

## Docker Compose — UGREEN NAS / Dockhand

Use this Compose file in Dockhand or save it as `compose.yaml` in your ModelHarbor directory:

```yaml
services:
  modelharbor:
    image: ghcr.io/rpeters1430/modelharbor:latest
    container_name: modelharbor
    restart: unless-stopped
    ports:
      - "8096:8096"
    environment:
      MODELHARBOR_DB: /data/modelharbor.sqlite3
      MODELHARBOR_AGENT_TOKEN: ${MODELHARBOR_AGENT_TOKEN:?Set MODELHARBOR_AGENT_TOKEN in .env}
      # Optional, recommended: see "Tokens" below.
      MODELHARBOR_DASHBOARD_TOKEN: ${MODELHARBOR_DASHBOARD_TOKEN:-}
      MODELHARBOR_VIEWER_TOKEN: ${MODELHARBOR_VIEWER_TOKEN:-}
    volumes:
      - modelharbor_data:/data
    security_opt:
      - no-new-privileges:true

volumes:
  modelharbor_data:
```

**Important:** The Compose file reads `MODELHARBOR_AGENT_TOKEN` from a local `.env` file. In Dockhand, set this variable through the stack's environment configuration. Do not put your actual token in GitHub.

Create a strong random token (for example, with `openssl rand -hex 32`) and add it to `.env`:

```dotenv
MODELHARBOR_AGENT_TOKEN=replace-with-your-generated-secret
```

On the NAS over SSH:

```bash
mkdir -p /volume1/docker/modelharbor
cd /volume1/docker/modelharbor
# Save compose.yaml and .env here, then:
docker compose pull
docker compose up -d
```

Open **http://NAS-IP:8096/** on a trusted LAN and enter the configured token. The container exposes the dashboard and API on port **8096**.

The `modelharbor_data` named volume persists the SQLite database across container recreation and image updates. Back up this volume before major changes.

### Update from GHCR

After a new `main` build completes:

```bash
cd /volume1/docker/modelharbor
docker compose pull
docker compose up -d --remove-orphans
```

In **Dockhand**, use its pull/redeploy functionality on the ModelHarbor stack. If the package is private, authenticate to GHCR first. Public image pulls normally require no login.

**GHCR package visibility:** GitHub may create the package as private by default. If anonymous pulls fail, open the repository's package settings and make the container package public, or authenticate your NAS to GHCR.

### Tokens

| Variable | Who uses it | What it can do |
| --- | --- | --- |
| `MODELHARBOR_AGENT_TOKEN` (required) | The PCs' agents | Report inventory and status, claim and finish jobs. With no dashboard token set, it is also the dashboard's token, as in earlier versions. |
| `MODELHARBOR_DASHBOARD_TOKEN` (optional) | You, in the dashboard | Everything in the dashboard. Once set, the agent token no longer opens the dashboard, and this token can't pose as an agent (send a fake inventory, or claim jobs and the download tokens they carry). |
| `MODELHARBOR_VIEWER_TOKEN` (optional) | Anyone who should only look | Browse the inventory, sources and jobs. Downloads, deletes, links and settings are refused, and the header shows **read-only**. |

Generate each with `openssl rand -hex 32` and keep them different. Setting a dashboard token needs no change on the PCs; enter the new token in the dashboard's ⚙.

**Hugging Face and Civitai tokens don't go here.** Enter them once in the dashboard's **Tokens ⚙** (top right); the NAS hands them to the PCs with each download. See [Where each token goes](docs/TOKENS.md).

### Database

The SQLite database (`MODELHARBOR_DB`, default `/data/modelharbor.sqlite3`) uses write-ahead logging, so the agents' job polls aren't held up while the NAS writes source checks or an inventory. Keep `/data` on the NAS's own disk. If it is on a network share (NFS or SMB), set `MODELHARBOR_SQLITE_WAL=0`, because WAL doesn't work over a network file system.

### Security

- Restrict port 8096 to your trusted LAN or Tailscale. Do not expose the dashboard directly to the public internet.
- HTTP does not encrypt the tokens. For access beyond a trusted LAN, put ModelHarbor behind an HTTPS reverse proxy, for example Caddy:

  ```caddyfile
  modelharbor.example.lan {
      tls internal
      reverse_proxy 127.0.0.1:8096
  }
  ```

  Then point the agents' `server` setting at the `https://` address. With `tls internal`, the agent's PC must trust Caddy's root certificate: set `REQUESTS_CA_BUNDLE` to its path in the agent's environment, or use a certificate from a public CA (Caddy's default when the name resolves publicly).
- The dashboard keeps its token in the browser's local storage ("Remember on this device") or only for the tab's session.
- Inventory scans change no installed models.

## Inventory agents

On Linux, follow [Linux agent setup](docs/LINUX_AGENT.md). On Windows:

Install Python 3.11+ and the agent dependencies:

```powershell
pip install -r agent/requirements.txt
python agent/scan.py --models-dir "C:\\path\\to\\ComfyUI\\models"
```

That only previews what is found. `agent/modelharbor_agent.py` does the uploading; see [Windows agent setup](docs/WINDOWS_AGENT.md). For LLM servers, see [llama.cpp setup](docs/LLAMACPP.md), [Lemonade setup](docs/LEMONADE.md), [Ollama setup](docs/OLLAMA.md) and [LM Studio setup](docs/LMSTUDIO.md). See [Dashboard setup](docs/DASHBOARD.md) and [Phase 1 instructions](docs/PHASE1.md) for details.

## Container publishing

[Docker publish workflow](.github/workflows/docker-publish.yml) builds Linux AMD64 and ARM64 images. Pushes to `main` publish `latest` and a commit-SHA tag; version tags beginning with `v` publish matching version tags. Pull requests build but do not publish images.

## Roadmap

- **ModelHarbor 2.0 foundation:** LM Studio inventory, Hugging Face GGUF download, and explicit load/unload controls. See [LM Studio setup](docs/LMSTUDIO.md).
- **Model sets:** save named collections and see missing or unknown model requirements per device/runtime.
- **Fit and storage insight:** add explainable context-aware LLM fit estimates. (Duplicate and storage reporting is in the Storage tab.)
- **Job recovery:** improve reconciliation and safe controls for long-running operations.

Licensed as specified in the repository. No license is implied by this README.

### Removing an old device

In **Devices**, offline PC agents have a **Remove device** button. Confirm to remove the device, its ComfyUI/Ollama/Lemonade/LM Studio inventory, and related jobs and model links from ModelHarbor. Actual model files on the computer are untouched. Online devices cannot be removed. If the agent reconnects, it registers again and its next sync restores its inventory.
