# llama.cpp

If the PC runs [llama.cpp](https://github.com/ggml-org/llama.cpp)'s `llama-server` in router mode (`--models-dir <folder>`), the PC's agent can list the models in that folder and download Hugging Face GGUF files into it from Browse.

llama-server offers every `.gguf` file in its models folder under the file name without `.gguf`. A download of `gpt-oss-20b-MXFP4.gguf` is therefore the model `gpt-oss-20b-MXFP4` to any app connected to llama-server.

## Configure the agent

In the agent's `agent.json`:

```json
"llamacpp_models_dir": "/srv/ai/llama-cpp/models",
"llamacpp_restart_command": ["docker", "restart", "llama-cpp"]
```

- `llamacpp_models_dir` is the folder llama-server reads with `--models-dir`, as seen from the PC. If llama-server runs in Docker, use the host folder that is mounted into the container. Leave it out to turn llama.cpp off; on the next sync its models are cleared from the dashboard. If the folder can't be read (an unmounted drive, say), its models are hidden until it is back, rather than cleared.
- `llamacpp_restart_command` runs after a model is downloaded or deleted. llama-server reads its models folder only when it starts, so without a restart a new model doesn't appear. The default restarts a Docker container named `llama-cpp`. The agent's user must be able to run the command (for Docker, be in the `docker` group). Set it to `[]` if you restart llama-server yourself.
- `llamacpp_url` is llama-server's address as seen from the PC (default `http://127.0.0.1:8080`). Each sync asks it which models are loaded, so the dashboard can show the status and offer **Load** and **Unload**. If llama-server was started with `--api-key`, put the key in `LLAMACPP_API_KEY` in the agent's environment (on Linux, `~/.config/ModelHarbor/agent.env`), never in `agent.json`.

Restart the agent's background task after changing the config. On Linux, run `systemctl --user restart modelharbor-worker`.

## Download a model

In Browse, open a Hugging Face GGUF repository, choose **llama.cpp (download GGUF)** under "Save into", and click Download. The option appears only for PCs whose agent has `llamacpp_models_dir` set, and it is chosen by default there.

The agent:

1. downloads the file into the models folder, next to nothing it would overwrite (a file with the same name is refused),
2. checks it against the SHA-256 that Hugging Face publishes, and deletes it if the hash doesn't match,
3. runs `llamacpp_restart_command`, so llama-server lists the new model.

Only single-file GGUF models can be downloaded. Split models (`-00001-of-00003.gguf`) are refused, because llama-server needs extra setup for them. You can't pick a vision projector (`mmproj-*.gguf`) on its own. Instead, when you download a model from a repository that has one, the projector is downloaded too and saved as `mmproj-<model file name>` (for `Qwen3-VL-8B-Q6_K.gguf`, `mmproj-Qwen3-VL-8B-Q6_K.gguf`). If the repository has several projectors, the F16 one is used, then BF16, Q8_0, F32, then the smallest. With llama-swap, the projector is added to the model's file with `--mmproj`, so the model can see images. The dashboard doesn't list projectors as models of their own. A model with one says **Vision** and names its projector on its card. Deleting the model from the dashboard deletes its projector too. If a repository has two files with the same name in different folders, pick a repository without duplicates, since the file name is the model's name.

A pasted link to a language model (a Hugging Face repository whose pipeline is text generation, or one with only GGUF files and nothing marking it as an image or video model) is shown as **Language model**. It is offered only to the LLM servers on the PC, never a ComfyUI folder such as `checkpoints`, and it has no base-model warning. If the PC has no LLM server, the card says so instead of offering a download. The NAS also refuses any Hugging Face or ModelScope GGUF saved into `checkpoints`, because ComfyUI's checkpoint loader can't read GGUF; ComfyUI-GGUF diffusion models go in `diffusion_models`.

## What a model is good for

A language-model card lists what the model is **good for** (general chat, coding, roleplay and creative writing, reasoning, math, agents and tool use, multilingual, medical) and its **features**: vision, tool calling, a thinking mode, long context, many languages, or uncensored. **Why these?** shows the evidence for each. These come from what Hugging Face publishes:

- the repository's name, file names and tags, and the tags and pipeline of the model it was made from (its base model);
- the chat template: tool calling is ✓ only if the template formats tools and tool calls, and a thinking section means a thinking mode;
- the model card's text, where a use counts only when it is mentioned at least three times outside code and benchmark tables. These show with a dashed border, as a weaker hint;
- the files: vision is ✓ only when the repository has an `mmproj` vision projector to load with the model (`--mmproj` in llama.cpp). A model that can see images but has no `mmproj` here shows ✗, because its GGUF runs text-only.

These are hints from metadata, not benchmarks. Gated base models (Llama, Mistral) can't be read without a login, so only the repository's own metadata counts for those.

## How much memory a model needs

A language model needs memory for its weights and for its context (the KV cache), which grows with every token of context. For a language-model link, the NAS reads the first 2 MB of one of its GGUF files from Hugging Face: the header that lists the model's layers and attention heads. That gives the context's exact memory per token. The card shows the architecture, the longest context the model was trained for, and the context memory at the chosen size.

Pick the context you'll run with under **Context** (4K to 256K, up to what the model supports; 8K by default, remembered in this browser). Every file's fit and the recommended file are worked out again for it: a longer context can make a smaller quant the best choice. Without the header (a gated repository, say), a rule of thumb is used instead. Layers that don't keep the whole context are counted for what they really hold, when the header marks them: a sliding-window layer (Gemma) only its window, and a recurrent layer (Qwen's hybrid models) only its fixed-size state. A model whose header doesn't mark its layers is counted as if every layer kept the whole context. The estimate assumes an f16 KV cache, so with a quantized cache (`-ctk q8_0`) it errs on the high side.

## llama.cpp or Ollama?

When **Save into** is an LLM server, each GGUF file shows which server it suits best on the PC:

- **⚡ Optimized for llama.cpp**: I-quants (`IQ4_XS`, `IQ3_M`, `TQ1_0`…), Unsloth Dynamic quants (`UD-Q4_K_XL`), split models and vision projectors (`mmproj`), which Ollama can't import, and mixture-of-experts models (`A3B`, `gpt-oss`, `Mixtral`…) that are bigger than the PC's VRAM, because llama.cpp can keep the experts in system RAM (`--cpu-moe`) and run them much faster than Ollama's layer split.
- **⚡ Optimized for Ollama**: standard quants (`Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, `Q4_0`), the kind Ollama's own library ships. They run just as well in llama.cpp.
- **⇄ Runs well in both**: everything else, such as `BF16`, `F16` or `MXFP4`.

When Ollama is the destination and a file is optimized for llama.cpp, the hint suggests saving it into llama.cpp instead, and Ollama's recommended file skips llama.cpp-tuned quants when another one fits. This is advice from the file name, size and the PC's GPU, not a benchmark.

## Use llama-swap instead of router mode

[llama-swap](https://github.com/mostlygeek/llama-swap) starts `llama-server` on demand for whichever model a request names, with each model's own command-line flags (context size, KV-cache type, projector, GPU). The agent can write one llama-swap model file per GGUF in the models folder:

```json
"llamacpp_models_dir": "/home/me/AI/llm-models",
"llamacpp_url": "http://127.0.0.1:9292",
"llamacpp_restart_command": ["/home/me/modelharbor/agent/.venv/bin/python", "/home/me/modelharbor/agent/llamaswap.py"],
"llamaswap_config_dir": "/home/me/.config/llama-swap/models.d",
"llamaswap_args": ["-dev", "Vulkan0", "-c", "32768", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--jinja"],
"llamaswap_ttl": 900
```

Start llama-swap with `-config-dir <llamaswap_config_dir> -watch-config` (optionally also `-config <file>` for global settings). Then:

- Each model gets `<model id>.yaml` in `llamaswap_config_dir`, where the id is the file name without `.gguf`. The `cmd` is `llama-server --port ${PORT} -m <file>` plus `llamaswap_args` (default `-c 32768 -fa on --jinja`); `ttl` unloads an idle model after that many seconds. A projector named `mmproj-<model id>.gguf` is added with `--mmproj`. For a split model, only the first part is used, and the `-00001-of-0000N` suffix is left out of the id.
- The files are written when the agent syncs and when `llamacpp_restart_command` runs after a download or delete (that command is `llamaswap.py`). llama-swap reloads within a few seconds, so no restart is needed.
- Edit a file by hand to tune a model, and the agent never touches it again. A file still exactly as the agent wrote it is refreshed when it falls out of date, such as when the model's projector arrives after the model, or `llamaswap_args` changes. When a model's GGUF is deleted, its file is removed only if it is still exactly what the agent wrote. A file you edited is kept for you to delete.
- With `llamacpp_url` pointing at llama-swap, the dashboard shows which models are loaded. **Load** sends a request to the model's server, which starts it, and **Unload** calls llama-swap's `/api/models/unload/<model>`.
- **Edit context & thinking from the dashboard:** When `llamaswap_config_dir` is set, the agent inspects each local GGUF header for its trained max context length and chat-template thinking support, and reads its current `-c` / `--reasoning` flags from the llama-swap YAML. Open any model in the dashboard to change its context length or switch thinking **On**, **Off**, or **Default** (when the model supports thinking). The agent updates only those flags in `<model id>.yaml` (preserving all other flags), and if the model is currently loaded in llama-swap it unloads and reloads it so the change takes effect immediately.

Run `python agent/llamaswap.py` to write the files by hand.

## Connect to a llama-server in router mode

The setup above needs llama-server's models folder on the agent's PC. If llama-server runs somewhere else, or you want it to manage its own downloads, connect to its API instead. Start llama-server **without** a model (no `-m` or `-hf`), which is router mode; its model-management API is needed (`POST` and `DELETE /models`), so use a recent build. If it runs on another PC, start it with `--host 0.0.0.0` and an `--api-key`:

```bash
llama-server --host 0.0.0.0 --port 8080 --api-key <key>
```

In the agent's `agent.json`:

```json
"llamaserver_enabled": true,
"llamaserver_url": "http://192.168.1.50:8080",
"llamaserver_vram_gb": 24,
"llamaserver_ram_gb": 64
```

- `llamaserver_url` is the server's address as seen from the agent's PC. A trailing `/v1` is ignored.
- Put the API key in `LLAMASERVER_API_KEY` in the agent's environment (on Linux, `~/.config/ModelHarbor/agent.env`), never in `agent.json`. Without it, `LLAMACPP_API_KEY` is used. The key is sent unencrypted over plain `http://`, so use that only on a network you trust.
- `llamaserver_vram_gb` and `llamaserver_ram_gb` say what the server's PC has, and override what was detected. GPU memory is detected when the server is on the agent's own PC, or when it runs with `--models-memory-margin` and has measured at least one model. llama-server never reports its PC's RAM, so without `llamaserver_ram_gb` a remote server's files are only rated against GPU memory. `llamaserver_gpu` optionally names the GPU.

Restart the agent's background task. Both setups can be used together; models already listed from the folder of the same server are not listed twice.

| Action | What happens |
| --- | --- |
| **View** | Every model the router offers is listed under `<PC>:llamaserver`, with its status and whether it comes from the download cache, the models folder or a preset. A model's exact size is known once ModelHarbor downloaded it or it has been loaded. Until then, a server running with `--models-memory-margin` gives an estimate, shown with a `~`: the measured memory of the weights, without a vision model's `mmproj`. It can be below or above the file's size, most noticeably for very small models. If the server can't be reached, its models are hidden until it is back, and the Devices tab says why. |
| **Download** | In Browse, choose **llama-server (router downloads GGUF)** under "Save into". The agent asks the server to download `owner/repo:QUANT` into its cache and follows its progress. Split models are fetched whole, and llama-server also fetches a vision model's `mmproj`. The model is listed without a restart. |
| **Load / Unload** | As below, on the server. |
| **Delete** | Removes the model from the server's download cache; a loaded model is stopped first. Models from a folder or preset can't be deleted through llama-server. The cache can be shared with other apps on that PC. |

llama-server picks the file itself from the quant, so a file is offered only when its quant names exactly one model in the repository. llama-server does its own download checks; ModelHarbor does not verify the SHA-256. A gated repository needs `HF_TOKEN` in **llama-server's own** environment: its download API takes no token, so the one in the dashboard's Tokens can't reach it (see [Where each token goes](TOKENS.md)).

## Best models for llama.cpp

In Browse, choose **Best for llama.cpp** as the site, then Chat, Coding or Vision. It lists trending models published by llama.cpp's maintainers (`ggml-org`), Unsloth, bartowski and LM Studio Community, each with the largest quant that fits the PC at the chosen context length. Models that fit in VRAM come first, then those that need system RAM. They download into llama-server when it is connected, otherwise into the models folder. This is an estimate from file size, quant and the GGUF header, not a benchmark. **Other sizes and details** opens the whole repository.

## Load and unload a model

Open a llama.cpp model on the dashboard. The **llama.cpp** section shows its status in llama-server's router (loaded, not loaded, sleeping, or failed to load) and a **Load in llama.cpp** or **Unload from llama.cpp** button. The PC's agent passes the request to llama-server (`POST /models/load` or `/models/unload`), and the status updates after its rescan. Loading uses the settings llama-server was started with, such as its context size. If the agent couldn't reach llama-server on its last sync, the section says so instead of offering the buttons. A read-only viewer token sees the status but no buttons.

## Delete a model

Open the model on the dashboard and use **Delete from <PC>**. The agent re-checks the file's SHA-256, deletes it, and restarts llama-server so the model disappears from it too.

## Connect apps

Apps talk to llama-server, not to ModelHarbor. Use its OpenAI-compatible address, for example `http://<PC address>:8080/v1`, with the API key llama-server was started with (`--api-key` or `--api-key-file`), and the model name described above.
