"""Modal app: the checker model, Qwen4-35B-A3B (FP8), behind vLLM's OpenAI-compatible server (micro-phase 3.5).

NOT DEPLOYED. Written from the vLLM recipe and blog of 2026-12-04 (see docs/checker.md for sources and what is
unconfirmed). Decision 0017 chose the model (gate G5). Modelled on scripts/modal_vllm.py: CPU-only weight download to
a Volume, the same Modal secret for the key, ``max_containers=1``, a short scaledown.

Differences from the shopper server, all from the recipe:
  * image ``vllm/vllm-openai:qwen4`` (the 2026-12-04 day-0 image; vLLM 0.36.0 was not released when this was written,
    and the 2.1 pin 0.35.0 does not serve Qwen4). The tag is mutable: pin a digest after the first good start.
  * ~39.7 GB of FP8 weights on the GPU (fits one H100 80 GB) PLUS a ~20.5 GB n-gram embedding table that vLLM keeps in
    HOST memory, so the container asks for ``memory`` (default 49152 MiB) as well as the GPU.
  * ``--trust-remote-code``, ``--reasoning-parser qwen4``, ``--kv-cache-dtype nvfp4`` (recipe; the blog says NVFP4 KV
    runs on SM90 = H100). MTP speculative decoding is OFF by default (recipe has it on; at 16+ concurrent calls it
    may not help; set ECOSIM_CHECKER_MTP=1 to turn it on).
  * thinking is ON by default in this model. The server cannot turn it off; the REQUEST does. Use
    ``ecosim.evaluation.checker.CheckerClient`` (it sends ``chat_template_kwargs``) or ``checker_client_from_env()``.

Commands (repo root, venv with modal installed; spend limit set first, as in modal_vllm.py; the key secret
``ecosim-vllm-key`` already exists from 2.1):
  deploy step 1, weights (CPU only, ~60 GB, no GPU seconds):
      modal run scripts/modal_vllm_checker.py::download_weights
  deploy step 2:
      python -m modal deploy scripts/modal_vllm_checker.py          # prints the URL
  warm-up (the first request pays the cold start; do this once, just before the check run, then run at once):
      modal run scripts/modal_vllm_checker.py::warm_up              # sends one tiny request, prints seconds
      or: curl -s -H "Authorization: Bearer $ECOSIM_LLM_API_KEY" $ECOSIM_LLM_BASE_URL/models
  environment for the client:
      export ECOSIM_LLM_BASE_URL=https://<workspace>--ecosim-vllm-checker-serve.modal.run/v1
      export ECOSIM_LLM_MODEL=Qwen/Qwen4-35B-A3B-FP8
      export ECOSIM_LLM_API_KEY=<the same random string as the shopper server>
  stop (do this the moment the check run ends; idle containers also scale to zero after SCALEDOWN_S):
      modal app stop -y ecosim-vllm-checker

Overrides read at deploy time: ECOSIM_CHECKER_GPU (default "H100"; "H200" if the 80 GB card runs out of KV room),
ECOSIM_CHECKER_MAX_LEN (16384), ECOSIM_CHECKER_CONCURRENCY (64), ECOSIM_CHECKER_MEMORY_MIB (49152),
ECOSIM_CHECKER_MTP (0), ECOSIM_CHECKER_IMAGE (vllm/vllm-openai:qwen4), ECOSIM_CHECKER_KV_DTYPE (nvfp4; "auto" to fall back).
"""
from __future__ import annotations

import os
import subprocess

import modal

APP_NAME = "ecosim-vllm-checker"
MODEL = "Qwen/Qwen4-35B-A3B-FP8"
GPU = os.environ.get("ECOSIM_CHECKER_GPU", "H100")
MAX_LEN = int(os.environ.get("ECOSIM_CHECKER_MAX_LEN", "16384"))
CONCURRENCY = int(os.environ.get("ECOSIM_CHECKER_CONCURRENCY", "64"))
MEMORY_MIB = int(os.environ.get("ECOSIM_CHECKER_MEMORY_MIB", "49152"))  # host RAM for the ~20.5 GB n-gram table
MTP = os.environ.get("ECOSIM_CHECKER_MTP", "0") == "1"
KV_DTYPE = os.environ.get("ECOSIM_CHECKER_KV_DTYPE", "nvfp4")
IMAGE = os.environ.get("ECOSIM_CHECKER_IMAGE", "vllm/vllm-openai:qwen4")
SECRET_NAME = "ecosim-vllm-key"  # the same secret as the shopper server; must define ECOSIM_VLLM_API_KEY
PORT = 8000
SCALEDOWN_S = 60

# Same Volume names as the shopper server would collide on HF_HOME contents only by model folder, which is distinct.
hf_cache = modal.Volume.from_name("ecosim-hf-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("ecosim-vllm-cache", create_if_missing=True)

image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])  # the vllm-openai image's entrypoint is the server itself; we start it ourselves
    .env({"HF_HOME": "/hf-cache", "VLLM_CACHE_ROOT": "/vllm-cache", "VLLM_USE_RUST_FRONTEND": "1"})
)

app = modal.App(APP_NAME)


@app.function(image=image, volumes={"/hf-cache": hf_cache}, timeout=60 * 60)  # CPU-only: no GPU seconds for the ~60 GB
def download_weights():
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL)
    hf_cache.commit()


def _cmd() -> list[str]:
    cmd = [
        "vllm", "serve", MODEL,
        "--host", "0.0.0.0", "--port", str(PORT),
        "--served-model-name", MODEL,
        "--trust-remote-code",
        "--max-model-len", str(MAX_LEN),
        "--max-num-seqs", str(CONCURRENCY),
        "--gpu-memory-utilization", "0.92",
        "--enable-prefix-caching",
        "--enable-prompt-tokens-details",  # usage.prompt_tokens_details.cached_tokens (flag exists in 0.35; recheck)
        "--reasoning-parser", "qwen4",
        "--kv-cache-dtype", KV_DTYPE,
    ]
    if KV_DTYPE == "nvfp4":
        cmd += ["--attention-config.indexer_kv_dtype", "fp8"]
    if MTP:
        cmd += ["--speculative-config",
                '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}']
    return cmd


@app.function(
    image=image,
    gpu=GPU,
    memory=MEMORY_MIB,
    volumes={"/hf-cache": hf_cache, "/vllm-cache": vllm_cache},
    secrets=[modal.Secret.from_name(SECRET_NAME)],
    scaledown_window=SCALEDOWN_S,
    timeout=60 * 60,
    min_containers=0,
    max_containers=1,  # cost guard: never more than one GPU at a time
)
@modal.concurrent(max_inputs=CONCURRENCY)
@modal.web_server(port=PORT, startup_timeout=20 * 60)
def serve():
    # The key goes in via VLLM_API_KEY (from the Modal Secret), not argv, so vLLM's startup arg dump can't log it.
    env = {**os.environ, "VLLM_API_KEY": os.environ["ECOSIM_VLLM_API_KEY"]}
    subprocess.Popen(_cmd(), env=env)


@app.local_entrypoint()
def warm_up():
    """Touch the endpoint so the cold start happens now. Prints the wall seconds (the cold-start figure to record)."""
    import time
    import urllib.request

    url = serve.get_web_url().rstrip("/") + "/health"
    t0 = time.monotonic()
    with urllib.request.urlopen(url, timeout=25 * 60) as r:
        print("health", r.status, f"{time.monotonic() - t0:.0f}s")
