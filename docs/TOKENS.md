# Where each token goes

ModelHarbor has two kinds of token: its **own** tokens, which let the dashboard and the PCs' agents talk to the NAS, and the **download sites'** tokens (Hugging Face, Civitai).

## The download sites: Hugging Face and Civitai

**Set them in one place: the dashboard's `Tokens ⚙` button (top right).** Nothing goes on the PCs, and nothing extra goes on the NAS.

| Token | Where to get it | When you need it |
| --- | --- | --- |
| Hugging Face | huggingface.co → Settings → Access Tokens → **Read** token | Only for gated or private models, such as Gemma and Llama. Also accept the model's licence on its Hugging Face page with the same account. |
| Civitai | civitai.com → Account settings → API Keys | Only for models that need a login. |

Public models need no token at all.

What happens to them:
- The NAS stores them encrypted in its database. The key is `MODELHARBOR_CREDENTIAL_KEY` if you set one, otherwise a `credential.key` file the NAS creates next to the database the first time you save a token. Back up the two together: a database restored without its key can't decrypt the tokens, and you just enter them again.
- The NAS uses the Hugging Face token to read a gated repository's file list, because Hugging Face hides the files' SHA-256 without it and ModelHarbor needs that hash to check the download.
- When a PC's agent picks up a download, the NAS sends it the token for that site along with the job. This covers downloads into ComfyUI, into the llama.cpp models folder, and through Unsloth.
- **Test** in the dialog checks the token with the site. For Hugging Face, it also shows which account the token belongs to.

### What the dashboard's token can't reach

Some LLM servers download models themselves rather than through the agent. They read the Hugging Face token from their own environment, and their APIs have no way to pass one in. For a **gated** model, give each of them `HF_TOKEN` yourself:

| Server | Where to set it |
| --- | --- |
| llama-server in router mode | `HF_TOKEN` in llama-server's environment (or its `--hf-token` option). With a systemd unit, add `Environment=HF_TOKEN=hf_…`, or an `EnvironmentFile`, then restart it. |
| Lemonade | `HF_TOKEN` in the environment Lemonade runs in. |
| Ollama | Follow Ollama's Hugging Face instructions: https://huggingface.co/docs/hub/en/ollama |

Public models need nothing here either.

### Older setups

These still work, but only as a fallback when no token is saved in the dashboard. Once you save tokens in the dashboard, you can remove them.

| Old setting | Where |
| --- | --- |
| `MODELHARBOR_HF_TOKEN` | NAS container. The dashboard says "Using MODELHARBOR_HF_TOKEN from the NAS's environment" while it is the one in use. |
| `HF_TOKEN`, `CIVITAI_API_TOKEN` | The PC's agent (`~/.config/ModelHarbor/agent.env` on Linux, user environment on Windows) |
| `UNSLOTH_HF_TOKEN` | The PC's agent, for Unsloth |

## ModelHarbor's own tokens

These go in the NAS container's environment. See [Tokens in the README](../README.md#tokens).

| Token | Set on the NAS | Also needed |
| --- | --- | --- |
| `MODELHARBOR_AGENT_TOKEN` (required) | Yes | On each PC, as `MODELHARBOR_AGENT_TOKEN` in the agent's environment |
| `MODELHARBOR_DASHBOARD_TOKEN` (optional) | Yes | Typed into the dashboard's ⚙ |
| `MODELHARBOR_VIEWER_TOKEN` (optional) | Yes | Typed into the dashboard's ⚙ by whoever should only look |
| `LLAMASERVER_API_KEY`, `LMSTUDIO_API_KEY`, … (optional) | No | On the PC's agent, only if that LLM server was started with an API key |
