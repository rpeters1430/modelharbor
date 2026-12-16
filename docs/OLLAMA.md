# Ollama inventory — Phase 2

The PC's agent (`modelharbor_agent.py`) queries the Ollama `/api/tags` endpoint on every sync and uploads the list under the agent's device name with an `:ollama` suffix, so it cannot overwrite the ComfyUI scan for the same machine. Set `ollama_enabled` and `ollama_url` in `agent.json`.

Browse rates GGUF files for Ollama with the agent PC's GPU and memory. If `ollama_url` points at another machine, that hardware is unknown, so files are shown without a fit rating for Ollama.

## Preview (Windows PowerShell)

```powershell
python agent/ollama_scan.py --ollama-url http://127.0.0.1:11434
```

This only prints what the agent would find; it never uploads.

## Import a Hugging Face GGUF into Ollama

In Browse, paste a Hugging Face repository or file link. Choose Ollama (import GGUF) as the destination, then select a supported single-file .gguf model. ModelHarbor asks the PC's agent to call the PC's local Ollama /api/pull; Ollama downloads and verifies the model itself. The Browse row shows the pull status and recognizes the model after the Ollama inventory sync.

The import uses the exact GGUF filename as the Hugging Face tag (for example, hf.co/owner/repo:model-Q4_K_M.gguf), so files with different names remain selectable even when they share a quantization. If a repository contains duplicate filenames in different folders, the import is rejected because Ollama identifies the file by its filename tag.

Only single-file GGUF model files are offered to Ollama. Non-GGUF files, mmproj projectors, and split GGUF shards must use a different import workflow. Public repositories work directly. For private Hugging Face repositories, follow Ollama's Hugging Face instructions (https://huggingface.co/docs/hub/en/ollama) to configure repository access for Ollama; setting a token only in ModelHarbor does not authenticate Ollama's own pull.

Ollama is queried locally by default; avoid exposing its unauthenticated API to untrusted networks.

## Edit context length and view thinking capability

During inventory sync, the agent queries `/api/show` and `/api/ps` to read each model's max context length, configured `num_ctx`, loaded state, and capabilities (such as `thinking`, `tools`, and `vision`).

Open an Ollama model in the dashboard to change its context length using the preset chips or a custom token count. The PC's agent updates the model's `num_ctx` in place via `/api/create` (preserving existing parameters) and, if the model is currently loaded, unloads and reloads it so the new context takes effect immediately. Models that support thinking show a **Thinking** badge; Ollama controls thinking per chat request rather than as a saved model setting.
