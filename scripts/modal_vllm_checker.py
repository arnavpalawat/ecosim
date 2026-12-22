"""Modal app: the checker model, Qwen4-35B-A3B (FP8), behind vLLM's OpenAI-compatible server (micro-phase 3.5).

Written from the vLLM recipe and blog of 2026-12-04, re-checked 2026-12-22 against the registries and the model
repo itself (see docs/checker.md for sources and what is unconfirmed). Decision 0017 chose the model (gate G5).
Modelled on scripts/modal_vllm.py: CPU-only weight download to a Volume, a CPU-only flag check, the same Modal secret
for the key, ``max_containers=1``, a short scaledown.

Differences from the shopper server, all from the recipe:
  * image ``vllm/vllm-openai:qwen4``, PINNED BY DIGEST (``IMAGE_DIGEST`` below: what the tag pointed to on
    2026-12-22, pushed 2026-12-04). vLLM 0.36.0 is still not released (PyPI latest is 0.35.0, Docker Hub has no
    v0.36.x tag), so the day-0 image is still the route; the tag is mutable, the digest is not.
  * ~39.7 GB of FP8 weights on the GPU (fits one H100 80 GB) PLUS a ~20.5 GB n-gram embedding table that vLLM keeps in
    HOST memory, so the container asks for ``memory`` (default 49152 MiB) as well as the GPU.
  * ``--trust-remote-code``, ``--reasoning-parser qwen4``, ``--kv-cache-dtype nvfp4`` (recipe; the blog says NVFP4 KV
    runs on SM90 = H100). MTP speculative decoding is OFF by default (recipe has it on; at 16+ concurrent calls it
    may not help; set ECOSIM_CHECKER_MTP=1 to turn it on). ``--disable-flashinfer-autotune`` is from the recipe too
    ("speeds up startup"): the cold start is billed GPU time.
  * thinking is ON by default in this model. The server cannot turn it off; the REQUEST does. Use
    ``ecosim.evaluation.checker.CheckerClient`` (it sends ``chat_template_kwargs``) or ``checker_client_from_env()``.

Commands (repo root, venv with modal installed; spend limit set first, as in modal_vllm.py; the key secret
``ecosim-vllm-key`` already exists from 2.1):
  flag check (CPU only; every line must say OK before a deploy; re-run after changing the image or a flag):
      modal run scripts/modal_vllm_checker.py::check_flags
  deploy step 1, weights (CPU only, 60.2 GB, no GPU seconds; prints the file count and bytes on the Volume):
      modal run scripts/modal_vllm_checker.py::download_weights
  deploy step 2:
      python -m modal deploy scripts/modal_vllm_checker.py          # prints the URL
  warm-up (the first request pays the cold start; do this once, just before the check run, then run at once):
      modal run scripts/modal_vllm_checker.py::warm_up              # GETs the deployed app's /health, prints seconds
      or: curl -s -H "Authorization: Bearer $ECOSIM_LLM_API_KEY" $ECOSIM_LLM_BASE_URL/models
  environment for the client:
      export ECOSIM_LLM_BASE_URL=https://<workspace>--ecosim-vllm-checker-serve.modal.run/v1
      export ECOSIM_LLM_MODEL=Qwen/Qwen4-35B-A3B-FP8
      export ECOSIM_LLM_API_KEY=<the same random string as the shopper server>
  stop (do this the moment the check run ends; idle containers also scale to zero after SCALEDOWN_S):
      modal app stop -y ecosim-vllm-checker

Every ``modal run`` of this file (flag check, download, warm-up) creates a temporary app that also carries a ``serve``
endpoint (a ``...-serve-dev`` URL) until the run ends. It costs nothing unless something requests that URL; never do.

Overrides read at deploy time: ECOSIM_CHECKER_GPU (default "H100"; "H200" if the 80 GB card runs out of KV room),
ECOSIM_CHECKER_MAX_LEN (16384), ECOSIM_CHECKER_CONCURRENCY (64), ECOSIM_CHECKER_MEMORY_MIB (49152),
ECOSIM_CHECKER_MTP (0), ECOSIM_CHECKER_IMAGE (the pinned digest), ECOSIM_CHECKER_KV_DTYPE (nvfp4; "auto" to fall back),
ECOSIM_CHECKER_RUST_FRONTEND (1, as the recipe; 0 = vLLM's Python API server). The container re-imports this file
without the deploy shell's environment, so every override travels inside the image env (as in modal_vllm.py).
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
RUST_FRONTEND = os.environ.get("ECOSIM_CHECKER_RUST_FRONTEND", "1")
# Docker Hub, 2026-12-22: tag ``qwen4`` (pushed 2026-12-04) is this multi-arch index. A digest cannot move; the tag can.
IMAGE_DIGEST = "sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286"
IMAGE = os.environ.get("ECOSIM_CHECKER_IMAGE", f"vllm/vllm-openai@{IMAGE_DIGEST}")
SECRET_NAME = "ecosim-vllm-key"  # the same secret as the shopper server; must define ECOSIM_VLLM_API_KEY
PORT = 8000
SCALEDOWN_S = 60

# Same Volume names as the shopper server would collide on HF_HOME contents only by model folder, which is distinct.
hf_cache = modal.Volume.from_name("ecosim-hf-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("ecosim-vllm-cache", create_if_missing=True)

image = (
    # The image has ``python3`` (with vLLM installed) but no ``python``, and Modal looks for ``python``: without the
    # link the build stops at "unable to determine the version of Python installed in the Image". Not add_python=:
    # that would put a second, empty Python first on PATH, without vllm or huggingface_hub.
    modal.Image.from_registry(IMAGE, setup_dockerfile_commands=["RUN ln -sf /usr/bin/python3 /usr/local/bin/python"])
    .entrypoint([])  # the vllm-openai image's entrypoint is the server itself; we start it ourselves
    .env({"HF_HOME": "/hf-cache", "VLLM_CACHE_ROOT": "/vllm-cache", "VLLM_USE_RUST_FRONTEND": RUST_FRONTEND,
          # Deploy-time choices, carried into the container (it re-imports this file without the deploy shell's env).
          "ECOSIM_CHECKER_GPU": GPU, "ECOSIM_CHECKER_MAX_LEN": str(MAX_LEN),
          "ECOSIM_CHECKER_CONCURRENCY": str(CONCURRENCY), "ECOSIM_CHECKER_MEMORY_MIB": str(MEMORY_MIB),
          "ECOSIM_CHECKER_MTP": "1" if MTP else "0", "ECOSIM_CHECKER_KV_DTYPE": KV_DTYPE,
          "ECOSIM_CHECKER_IMAGE": IMAGE, "ECOSIM_CHECKER_RUST_FRONTEND": RUST_FRONTEND})
)

app = modal.App(APP_NAME)


@app.function(image=image, volumes={"/hf-cache": hf_cache}, timeout=60 * 60)  # CPU-only: no GPU seconds for the ~60 GB
def download_weights() -> dict:
    """CPU only. Returns (and prints) what is on the Volume, so a finished download can be told from a partial one."""
    from pathlib import Path

    from huggingface_hub import snapshot_download

    path = Path(snapshot_download(MODEL))
    hf_cache.commit()
    files = [f for f in path.rglob("*") if f.is_file()]  # is_file follows the snapshot's symlinks into blobs/
    out = {"model": MODEL, "revision": path.name, "files": len(files), "bytes": sum(f.stat().st_size for f in files),
           "incomplete": len(list(path.parents[1].rglob("*.incomplete")))}
    print(out)
    return out


def _cmd(mtp: bool | None = None) -> list[str]:
    cmd = [
        "vllm", "serve", MODEL,
        "--host", "0.0.0.0", "--port", str(PORT),
        "--served-model-name", MODEL,
        "--trust-remote-code",
        "--max-model-len", str(MAX_LEN),
        "--max-num-seqs", str(CONCURRENCY),
        "--gpu-memory-utilization", "0.92",
        "--enable-prefix-caching",
        "--enable-prompt-tokens-details",  # usage.prompt_tokens_details.cached_tokens
        "--disable-flashinfer-autotune",  # recipe: faster startup (slower prefill); the cold start is billed
        "--reasoning-parser", "qwen4",
        "--kv-cache-dtype", KV_DTYPE,
    ]
    if KV_DTYPE == "nvfp4":
        cmd += ["--attention-config.indexer_kv_dtype", "fp8"]
    if MTP if mtp is None else mtp:
        cmd += ["--speculative-config",
                '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}']
    return cmd


# ------------------------------------------------------------------------------------------ the CPU-only flag check

_FLAG_RE = r"(?<![\w-])--[A-Za-z0-9](?:[\w.-]*\w)?"  # ends on a word character: "see --foo." is --foo
VALUE_FLAGS = ("--reasoning-parser", "--kv-cache-dtype")  # flags whose VALUE must also be one the image knows


def help_flags(text: str) -> set[str]:
    """Every ``--flag`` named anywhere in a help text (``--no-x`` twins and dotted ``--a.b`` forms included)."""
    import re
    return set(re.findall(_FLAG_RE, text))


def flag_choices(text: str, flag: str) -> set[str] | None:
    """The choices printed right after ``flag``, as argparse's ``{a,b,c}`` or as a Python list ``['a', 'b']`` (this
    vLLM build prints ``--kv-cache-dtype`` that way); None if the help lists none for it."""
    import re
    m = re.search(re.escape(flag) + r"(?![\w.-])[ =]*(?:\{([^}]*)\}|\[([^\]]*)\])", text)
    if not m:
        return None
    return {c.strip(" '\"") for c in (m.group(1) or m.group(2) or "").split(",") if c.strip(" '\"")}


def help_excerpt(text: str, flag: str, lines: int = 8) -> str:
    """The help lines from the one that defines ``flag`` onwards (for a human to read next to the verdicts)."""
    import re
    ls = text.splitlines()
    for i, ln in enumerate(ls):
        if re.match(r"\s*" + re.escape(flag) + r"(?![\w.-])", ln):
            return "\n".join(ls[i:i + lines])
    return "(not in the help)"


def used_flags(cmd: list[str]) -> list[tuple[str, str | None]]:
    """``(flag, value)`` for every ``--flag`` in a serve command; value is None for a switch."""
    out = []
    for i, tok in enumerate(cmd):
        if tok.startswith("--"):
            nxt = cmd[i + 1] if i + 1 < len(cmd) else None
            out.append((tok, None if nxt is None or nxt.startswith("--") else nxt))
    return out


def check_cmd(cmd: list[str], help_text: str, source_text: str = "") -> list[tuple[str, str]]:
    """``(what, verdict)`` for every flag of ``cmd``, and for the value of each flag in ``VALUE_FLAGS``. A verdict
    starts with ``OK`` or ``MISSING``. The help text is the authority; ``source_text`` (words grepped from the
    installed vLLM's sources) only settles what a help text cannot show: a dotted ``--group.key`` flag (help lists
    ``--group``; the key must be in the sources) and a value whose flag prints no choice list."""
    import re
    flags, words = help_flags(help_text), set(re.findall(r"[\w.-]+", source_text))
    out = []
    for flag, value in used_flags(cmd):
        if flag in flags:
            verdict = "OK"
        elif "." in flag and flag.split(".")[0] in flags and flag.split(".", 1)[1] in words:
            verdict = "OK (help lists the group flag; the key is in the sources)"
        else:
            verdict = "MISSING"
        out.append((flag, verdict))
        if flag in VALUE_FLAGS and value is not None:
            choices = flag_choices(help_text, flag)
            if choices is not None:
                verdict = "OK" if value in choices else f"MISSING (choices: {','.join(sorted(choices))})"
            else:
                verdict = "OK (no choice list in the help; the name is in the sources)" if value in words else "MISSING"
            out.append((f"{flag} {value}", verdict))
    return out


# ``vllm serve --help`` builds vLLM's default configs, and DeviceConfig raises "Failed to infer device type" on a
# machine with no GPU. This runs the same CLI with the detected platform's device type set to "cuda" first. Nothing
# touches a GPU: argparse prints the help and exits. The flags and choice lists are the real parser's.
_HELP_ON_CPU = """
import sys
import vllm.platforms as P
plat = P.current_platform
if not getattr(plat, "device_type", None):
    try:
        plat.device_type = "cuda"
    except Exception:
        type(plat).device_type = "cuda"
from vllm.entrypoints.cli.main import main
sys.argv = ["vllm", "serve", "--help=all"]
main()
"""

# Source lines that name what the help cannot show: 'qwen4' as a quoted string (the parser registration) and the
# indexer_kv_dtype field with its allowed values. (nvfp4 is in the help's own choice list for --kv-cache-dtype.)
_EVIDENCE = r"""
import pathlib, re, sys
pat = re.compile(r'''["']qwen4["']|IndexerKVDType\s*=''')
n = 0
for f in sorted(pathlib.Path(sys.argv[1]).rglob("*.py")):
    for i, line in enumerate(f.read_text(errors="replace").splitlines(), 1):
        if pat.search(line) and n < 40:
            n += 1
            print(f"{f.relative_to(sys.argv[1])}:{i}: {line.strip()[:160]}")
"""


@app.function(image=image, timeout=15 * 60)  # CPU only: no gpu=, so no GPU seconds
def vllm_help() -> dict:
    """CPU-only: ``vllm serve --help=all`` from the pinned image (device type forced, see ``_HELP_ON_CPU``), the vLLM
    version, and words from its sources."""
    import sys

    def run(cmd, **kw):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=600, **kw)
            return {"rc": r.returncode, "out": r.stdout, "err": r.stderr[-4000:]}
        except Exception as e:  # a missing binary or a timeout is a finding, not a crash
            return {"rc": -1, "out": "", "err": repr(e)}

    # Locate the package without importing it (importing vllm may probe for a GPU).
    root = run([sys.executable, "-c", "import importlib.util as u; print(u.find_spec('vllm').submodule_search_locations[0])"])
    src = run(["grep", "-rhoE", r"[A-Za-z_][A-Za-z0-9_.-]*", "--include=*.py",
               root["out"].strip() or "/nonexistent"])
    pkg = root["out"].strip() or "/nonexistent"
    # Where the sources name the values we pass (the help prints no choice list for --reasoning-parser).
    evidence = run([sys.executable, "-c", _EVIDENCE, pkg])
    return {"version": run([sys.executable, "-c", "from importlib.metadata import version; print(version('vllm'))"]),
            "evidence": evidence, "help": run([sys.executable, "-c", _HELP_ON_CPU]),
            "help_python": run([sys.executable, "-c", _HELP_ON_CPU],
                               env={**os.environ, "VLLM_USE_RUST_FRONTEND": "0"}),
            "root": root, "source_words": "\n".join(sorted(set(src["out"].split()))),
            "rust_frontend": os.environ.get("VLLM_USE_RUST_FRONTEND", ""), "python": sys.version.split()[0],
            # Cold-start facts: are FlashInfer's kernels prebuilt in the image, or JIT-compiled on the first GPU start?
            "flashinfer": run(["bash", "-c", "pip list 2>/dev/null | grep -i -E 'flashinfer|^vllm|^torch |xgrammar|transformers|"
                               "llguidance'; flashinfer --help 2>&1 | tail -15; "
                               "du -sh ~/.cache/flashinfer /vllm-cache 2>&1; ls ~/.cache 2>&1"])}


@app.local_entrypoint()
def check_flags():
    """``modal run scripts/modal_vllm_checker.py::check_flags``: OK or MISSING for every flag the serve command uses
    (MTP included, whether or not it is on). CPU only. Exits 1 if anything is missing."""
    r = vllm_help.remote()
    print("image", IMAGE)
    print("vllm version:", (r["version"]["out"] or r["version"]["err"]).strip()[-200:])
    print("package root:", r["root"]["out"].strip() or r["root"]["err"][-300:])
    print("python", r["python"], "\n-- flashinfer and packages:\n" + r["flashinfer"]["out"].strip())
    bad = 0
    for label, key in ((f"VLLM_USE_RUST_FRONTEND={r['rust_frontend']} (as served)", "help"),
                       ("VLLM_USE_RUST_FRONTEND=0 (Python API server)", "help_python")):
        h = r[key]
        text = h["out"]  # stdout only: a traceback on stderr must never be read as a help text
        print(f"-- vllm serve --help=all (no GPU: device type forced to cuda), {label}: rc {h['rc']}, {len(h['out'])} chars, "
              f"{len(help_flags(h['out']))} flags")
        if h["rc"] != 0 or not help_flags(h["out"]):
            print("   help not usable:", h["err"][-600:].strip())
        for what, verdict in check_cmd(_cmd(mtp=True), text, r["source_words"]):
            print(f"   {what}: {verdict}")
            bad += key == "help" and verdict.startswith("MISSING")
    print("-- where the sources name qwen4 / indexer_kv_dtype:\n" + r["evidence"]["out"].rstrip())
    for flag in ("--reasoning-parser", "--kv-cache-dtype", "--attention-config"):
        print(f"-- help for {flag}:\n" + help_excerpt(r["help"]["out"], flag))
    if bad:
        raise SystemExit(f"{bad} flag(s) or value(s) MISSING for the frontend as served: do not deploy")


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
    """Touch the DEPLOYED endpoint so the cold start happens now. Prints the wall seconds (the cold-start figure to
    record). The URL is looked up from the deployed app by name: ``serve.get_web_url()`` here would be the endpoint
    of the temporary app that ``modal run`` creates, and touching that would start a second, wasted GPU container."""
    import time
    import urllib.request

    url = modal.Function.from_name(APP_NAME, "serve").get_web_url().rstrip("/") + "/health"
    print("warming", url)
    t0 = time.monotonic()
    with urllib.request.urlopen(url, timeout=25 * 60) as r:
        print("health", r.status, f"{time.monotonic() - t0:.0f}s")
