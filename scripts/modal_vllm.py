"""Modal app: Qwen3-30B-A3B-Instruct-2507 (FP8) behind vLLM's OpenAI-compatible server (micro-phase 2.1).

Deployed after gate G2 (decision 0014). Weights are pre-downloaded by the CPU-only ``download_weights``.

What it serves: ``Qwen/Qwen3-30B-A3B-Instruct-2507-FP8`` on one H100, vLLM 0.35.0 (pinned), prefix caching on,
prompt-token details on (so ``usage.prompt_tokens_details.cached_tokens`` is reported), JSON-schema output via
``response_format`` (vLLM's structured-outputs backend, default ``auto``). Endpoint: ``<url>/v1/chat/completions``.
Hard guard against runaway cost: ``max_containers=1`` (never more than one GPU), ``min_containers=0``, 120 s scaledown.

Client notes: on macOS python.org builds, set ``SSL_CERT_FILE=/etc/ssl/cert.pem`` (or certifi's path) if HTTPS calls
fail certificate checks. Crowd and replay runs must keep at least 16 calls in flight (A2), or the cost per step rises
about 7x (the GPU is billed by wall time; results/2.1-smoke.md).

How the human deploys it (after G2), from the repo root with the venv that has modal==1.7.0:
  1. Set the spend limit FIRST (see below).
  2. ``modal token new`` (once; authenticates the CLI).
  3. Create the API-key secret (pick any long random string; it is never stored in this repo):
       modal secret create ecosim-vllm-key ECOSIM_VLLM_API_KEY=<random-string>
  4. ``modal run scripts/modal_vllm.py::download_weights`` (CPU only, ~31 GB into a Volume), then
     ``python -m modal deploy scripts/modal_vllm.py`` (prints the URL)
  5. Export for the client:
       export ECOSIM_LLM_BASE_URL=https://<workspace>--ecosim-vllm-serve.modal.run/v1   # URL from step 4, plus /v1
       export ECOSIM_LLM_MODEL=Qwen/Qwen3-30B-A3B-Instruct-2507-FP8
       export ECOSIM_LLM_API_KEY=<the same random-string>
  6. Stop it when done: ``modal app stop ecosim-vllm``. (Idle containers scale to zero after 120 s anyway.)

Spend limit (Modal docs, https://modal.com/docs/guide/budgets): Workspace Owners/Managers set the "Workspace budget"
(a monthly usage ceiling) and the spend limit (monthly cap on out-of-pocket charges after credits) at
https://modal.com/settings/usage. When the limit is reached Modal stops workloads. This is a monthly, workspace-wide
cap; the per-allocation $20 cap is enforced separately in code by ``ecosim/infrastructure/spend.py``.

Overrides at deploy time (env vars read when this file is imported by ``modal deploy``):
  ECOSIM_VLLM_GPU (default "H100"; try "L40S" or "A100-80GB"), ECOSIM_VLLM_MODEL, ECOSIM_VLLM_MAX_LEN (default 16384),
  ECOSIM_VLLM_CONCURRENCY (default 64), ECOSIM_VLLM_APP_NAME (default "ecosim-vllm"; a second model needs its own),
  ECOSIM_VLLM_DEFAULT_CHAT_KWARGS (default none; '{"enable_thinking": false}' for Qwen3-8B).
Second model (Qwen3-8B, thinking off): exact values, commands and checks are in docs/serving.md.
"""
from __future__ import annotations

import os
import subprocess

import modal

APP_NAME = os.environ.get("ECOSIM_VLLM_APP_NAME", "ecosim-vllm")  # a second model gets its own app (docs/serving.md)
MODEL = os.environ.get("ECOSIM_VLLM_MODEL", "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8")
GPU = os.environ.get("ECOSIM_VLLM_GPU", "H100")
MAX_LEN = int(os.environ.get("ECOSIM_VLLM_MAX_LEN", "16384"))  # shopper prompts are a page's text + persona + history
CONCURRENCY = int(os.environ.get("ECOSIM_VLLM_CONCURRENCY", "64"))  # ~50 parallel shoppers + headroom
# JSON object of chat-template defaults for every request, e.g. '{"enable_thinking": false}' for hybrid Qwen3-8B.
DEFAULT_CHAT_KWARGS = os.environ.get("ECOSIM_VLLM_DEFAULT_CHAT_KWARGS", "")
SECRET_NAME = "ecosim-vllm-key"  # Modal Secret; must define ECOSIM_VLLM_API_KEY
PORT = 8000
SCALEDOWN_S = 120
VLLM_VERSION = "0.35.0"

hf_cache = modal.Volume.from_name("ecosim-hf-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("ecosim-vllm-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(f"vllm=={VLLM_VERSION}", "huggingface_hub[hf_transfer]")
    .env({"HF_HOME": "/hf-cache", "HF_HUB_ENABLE_HF_TRANSFER": "1", "VLLM_CACHE_ROOT": "/vllm-cache",
          # The container re-imports this file and does NOT see the deploy shell's environment, so the deploy-time
          # choices travel inside the image env. Without this a model override would deploy but serve the default model.
          "ECOSIM_VLLM_APP_NAME": APP_NAME, "ECOSIM_VLLM_MODEL": MODEL, "ECOSIM_VLLM_MAX_LEN": str(MAX_LEN),
          "ECOSIM_VLLM_CONCURRENCY": str(CONCURRENCY), "ECOSIM_VLLM_DEFAULT_CHAT_KWARGS": DEFAULT_CHAT_KWARGS})
)

app = modal.App(APP_NAME)


@app.function(image=image, volumes={"/hf-cache": hf_cache}, timeout=60 * 60)  # CPU-only: no GPU seconds for the ~31 GB
def download_weights():
    """Run once before the first request: ``modal run scripts/modal_vllm.py::download_weights``."""
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL)
    hf_cache.commit()


@app.function(image=image)
def vllm_source() -> str:
    """CPU-only: the vLLM CLI-argument sources (``vllm serve --help`` needs a GPU to infer the device)."""
    root = "/usr/local/lib/python3.12/site-packages/vllm"
    out = subprocess.run(["grep", "-rhoE", r"(--[a-z0-9-]+|enable_prefix_caching|enable_prompt_tokens_details"
                          r"|max_num_seqs|structured_outputs_config|served_model_name|api_key)\b",
                          f"{root}/engine/arg_utils.py", f"{root}/entrypoints/openai/cli_args.py",
                          f"{root}/entrypoints/common/cli_args.py"], capture_output=True, text=True)
    return out.stdout


@app.local_entrypoint()
def check_flags():
    """``modal run scripts/modal_vllm.py`` prints which of the names we rely on this vLLM version's sources contain."""
    names = set(vllm_source.remote().split())
    for f in ("enable_prefix_caching", "enable_prompt_tokens_details", "max_num_seqs", "served_model_name",
              "api_key", "structured_outputs_config", "--max-model-len", "--gpu-memory-utilization",
              "--default-chat-template-kwargs", "--reasoning-parser"):
        print(f, "OK" if f in names else "MISSING")


@app.function(
    image=image,
    gpu=GPU,
    volumes={"/hf-cache": hf_cache, "/vllm-cache": vllm_cache},
    secrets=[modal.Secret.from_name(SECRET_NAME)],
    scaledown_window=SCALEDOWN_S,
    timeout=60 * 60,
    min_containers=0,
    max_containers=1,  # cost guard: never more than one GPU at a time
)
@modal.concurrent(max_inputs=CONCURRENCY)
@modal.web_server(port=PORT, startup_timeout=15 * 60)
def serve():
    cmd = [
        "vllm", "serve", MODEL,
        "--host", "0.0.0.0", "--port", str(PORT),
        "--served-model-name", MODEL,
        "--max-model-len", str(MAX_LEN),
        "--max-num-seqs", str(CONCURRENCY),
        "--gpu-memory-utilization", "0.92",
        "--enable-prefix-caching",
        "--enable-prompt-tokens-details",  # usage.prompt_tokens_details.cached_tokens
    ]
    if DEFAULT_CHAT_KWARGS:  # e.g. thinking off for Qwen3-8B; a request's own chat_template_kwargs still wins
        cmd += ["--default-chat-template-kwargs", DEFAULT_CHAT_KWARGS]
    # The key goes in via VLLM_API_KEY (from the Modal Secret), not argv, so vLLM's startup arg dump can't log it.
    env = {**os.environ, "VLLM_API_KEY": os.environ["ECOSIM_VLLM_API_KEY"]}
    subprocess.Popen(cmd, env=env)  # web_server expects a process listening on PORT; Modal waits for it
