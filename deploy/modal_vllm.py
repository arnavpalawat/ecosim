"""Modal app: Qwen3-30B-A3B-Instruct-2507 (FP8) behind vLLM's OpenAI-compatible server (micro-phase 2.1).

NOT DEPLOYED. Deploying is blocked on gate G2 (the human's Modal spend cap). Nothing here has been run on Modal.

What it serves: ``Qwen/Qwen3-30B-A3B-Instruct-2507-FP8`` on one H100, vLLM 0.35.0 (pinned), prefix caching on,
prompt-token details on (so ``usage.prompt_tokens_details.cached_tokens`` is reported), JSON-schema output via
``response_format`` (vLLM's structured-outputs backend, default ``auto``). Endpoint: ``<url>/v1/chat/completions``.
Hard guard against runaway cost: ``max_containers=1`` (never more than one GPU), ``min_containers=0``, 120 s scaledown.

How the human deploys it (after G2), from the repo root with the venv that has modal==1.7.0:
  1. Set the spend limit FIRST (see below).
  2. ``modal token new`` (once; authenticates the CLI).
  3. Create the API-key secret (pick any long random string; it is never stored in this repo):
       modal secret create ecosim-vllm-key ECOSIM_VLLM_API_KEY=<random-string>
  4. ``modal deploy deploy/modal_vllm.py``   (prints the URL; the first request downloads ~31 GB into a Volume,
     later cold starts load from it)
  5. Export for the client:
       export ECOSIM_LLM_BASE_URL=https://<workspace>--ecosim-vllm-serve.modal.run/v1   # URL from step 4, plus /v1
       export ECOSIM_LLM_MODEL=Qwen/Qwen3-30B-A3B-Instruct-2507-FP8
       export ECOSIM_LLM_API_KEY=<the same random-string>
  6. Stop it when done: ``modal app stop ecosim-vllm``. (Idle containers scale to zero after 120 s anyway.)

Spend limit (Modal docs, https://modal.com/docs/guide/budgets): Workspace Owners/Managers set the "Workspace budget"
(a monthly usage ceiling) and the spend limit (monthly cap on out-of-pocket charges after credits) at
https://modal.com/settings/usage. When the limit is reached Modal stops workloads. This is a monthly, workspace-wide
cap; the per-allocation $20 cap is enforced separately in code by ``ecosim/spend.py``.

Overrides at deploy time (env vars read when this file is imported by ``modal deploy``):
  ECOSIM_VLLM_GPU (default "H100"; try "L40S" or "A100-80GB"), ECOSIM_VLLM_MODEL, ECOSIM_VLLM_MAX_LEN (default 16384),
  ECOSIM_VLLM_CONCURRENCY (default 64).
"""
from __future__ import annotations

import os
import subprocess

import modal

APP_NAME = "ecosim-vllm"
MODEL = os.environ.get("ECOSIM_VLLM_MODEL", "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8")
GPU = os.environ.get("ECOSIM_VLLM_GPU", "H100")
MAX_LEN = int(os.environ.get("ECOSIM_VLLM_MAX_LEN", "16384"))  # shopper prompts are a page's text + persona + history
CONCURRENCY = int(os.environ.get("ECOSIM_VLLM_CONCURRENCY", "64"))  # ~50 parallel shoppers + headroom
SECRET_NAME = "ecosim-vllm-key"  # Modal Secret; must define ECOSIM_VLLM_API_KEY
PORT = 8000
SCALEDOWN_S = 120
VLLM_VERSION = "0.35.0"

hf_cache = modal.Volume.from_name("ecosim-hf-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("ecosim-vllm-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(f"vllm=={VLLM_VERSION}", "huggingface_hub[hf_transfer]")
    .env({"HF_HOME": "/hf-cache", "HF_HUB_ENABLE_HF_TRANSFER": "1", "VLLM_CACHE_ROOT": "/vllm-cache"})
)

app = modal.App(APP_NAME)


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
        "--api-key", os.environ["ECOSIM_VLLM_API_KEY"],  # from the Modal Secret; not echoed
        "--served-model-name", MODEL,
        "--max-model-len", str(MAX_LEN),
        "--max-num-seqs", str(CONCURRENCY),
        "--gpu-memory-utilization", "0.92",
        "--enable-prefix-caching",
        "--enable-prompt-tokens-details",  # usage.prompt_tokens_details.cached_tokens
    ]
    subprocess.Popen(cmd)  # web_server expects a process listening on PORT; Modal waits for it
