# Serving the two Test 1 models on Modal

Authority: `docs/PREREGISTRATION.md` section 3 and A2, A3, A5. One script, `scripts/modal_vllm.py`, serves either
model; the model is configuration (env vars read at deploy time, and carried into the container through the image env).
Each model is its own Modal app, so both can exist without clobbering each other. Never deploy from a lane: the lead does.

| | Qwen3-30B-A3B (default) | Qwen3-8B |
|---|---|---|
| `ECOSIM_VLLM_APP_NAME` | `ecosim-vllm` (default) | `ecosim-vllm-8b` |
| `ECOSIM_VLLM_MODEL` | `Qwen/Qwen3-30B-A3B-Instruct-2507-FP8` | `Qwen/Qwen3-8B-FP8` (official Qwen FP8, Apache-2.0) |
| `ECOSIM_VLLM_GPU` | `H100` | `H100` for Test 1 (pre-registration A7; an L40S smoke was slower per step) |
| `ECOSIM_VLLM_MAX_LEN` | 32768 | 32768 (its native limit) |
| `ECOSIM_VLLM_CONCURRENCY` | 64 | 64 |
| `ECOSIM_VLLM_DEFAULT_CHAT_KWARGS` | unset | `{"enable_thinking": false}` |
| Client `ECOSIM_LLM_EXTRA_BODY` | unset | `{"chat_template_kwargs": {"enable_thinking": false}}` (belt and braces) |
| `ECOSIM_GPU_USD_PER_SECOND` (budget meter) | `0.001192` (H100) | `0.000553` (L40S); L4 `0.000206`, A100-80GB `0.000747` |
| Weights | ~31 GB FP8 | ~9 GB FP8 (about 16 GB for BF16 `Qwen/Qwen3-8B`) |
| URL | `https://<ws>--ecosim-vllm-serve.modal.run/v1` | `https://<ws>--ecosim-vllm-8b-serve.modal.run/v1` |

Prices: Modal pricing page, per second (https://modal.com/pricing, read 2026-12-22). H100 matches `results/2.1-smoke.md`.
Pass `--gpu-type` / `--gpu-usd-per-hour` to `ecosim_replay.py run` must be the same GPU and rate as served.

## Qwen3-8B (thinking off), exact commands

Run from the repo root with the venv that has modal==1.7.0, after the spend limit, `modal token new` and the secret
`ecosim-vllm-key` exist (same secret for both apps).

```
export ECOSIM_VLLM_APP_NAME=ecosim-vllm-8b ECOSIM_VLLM_MODEL=Qwen/Qwen3-8B-FP8 ECOSIM_VLLM_GPU=L40S
export ECOSIM_VLLM_DEFAULT_CHAT_KWARGS='{"enable_thinking": false}'
modal run scripts/modal_vllm.py::download_weights     # CPU only, ~9 GB into the shared hf-cache Volume, no GPU seconds
modal run scripts/modal_vllm.py                       # CPU only flag check: every line must say OK, including
                                                      #   --default-chat-template-kwargs (else stop: the flag is missing in 0.35.0)
python -m modal deploy scripts/modal_vllm.py          # prints the URL
```

Warm-up (first request pays the cold start; every later call is warm). Use any tiny request:
```
export ECOSIM_LLM_BASE_URL=https://<ws>--ecosim-vllm-8b-serve.modal.run/v1 ECOSIM_LLM_MODEL=Qwen/Qwen3-8B-FP8 ECOSIM_LLM_API_KEY=<key>
export SSL_CERT_FILE=/etc/ssl/cert.pem     # macOS python.org builds
python3 scripts/verify_thinking_off.py     # warms the server AND verifies thinking is off
```
Verify thinking is off: `scripts/verify_thinking_off.py` sends three schema-constrained requests (server default,
explicit off, explicit on) without the client's extra body, prints per-request reasoning/`<think>`/token facts, and
exits 0 on PASS. Because the server runs with no reasoning parser and the JSON grammar applies from the first token,
`<think>` text could not appear in `content` either way; the test therefore compares prompt token counts (thinking
off adds Qwen3's empty `<think></think>` block): default must equal explicit-off and exceed explicit-on. Run it during
the tuning-user dev run, before the freeze, and put the result in section 9. Run it again after any redeploy.

Stop, and confirm stopped:
```
modal app stop -y ecosim-vllm-8b
modal app list        # ecosim-vllm-8b must read "stopped" (the 30B app is separate: modal app stop -y ecosim-vllm)
```
Idle containers also scale to zero after 120 s, and `max_containers=1` caps it at one GPU per app.

## Keeping at least 16 calls in flight (A2, A5)

Cost per step is GPU wall seconds over steps, so an idle GPU is billed. `ecosim_replay.py run` defaults to
`--concurrency 32` and refuses below 16; keep the default. For crowd runs use the runner's concurrency of 16 to 48.
Measured on the 30B: $0.00186 per step at 1 in flight, $0.00027 at 16, $0.00020 at 48 (`results/2.1-smoke.md`).
If a run averaged under 16 in flight, rule 4 (cheapest model) is not applied and that is reported (A5).

## Cold start and cost

- 30B on H100 (measured): first request 131 s, about $0.16 per bring-up; warm repeat 1.3 s; idle tail up to 120 s x $0.001192 = $0.14.
- 8B on L40S: **not measured.** Expect about 1.5 to 2.5 minutes cold (smaller download and graph capture), about
  $0.05 to $0.08 per bring-up and at most $0.066 idle tail at $0.000553/s. Record the real figures in section 9.
- Per step: the 30B's $0.0002 to $0.0003 (c = 16 to 48, 4,700-token prompts) is for a 3B-active model. Test 1 pages are up to
  8,000 tokens and mostly uncached, so prefill dominates and the dense 8B does more work per step than the 30B-A3B. Do not
  assume the 8B is cheaper per step; A5 compares measured GPU dollars per step.

## Which GPU for the 8B (reasoning, unmeasured)

FP8 weights of ~9 GB fit anywhere (L4 24 GB would leave ~13 GB of KV, about 90k tokens at ~0.15 MB per token in bf16,
i.e. only about 11 concurrent 8k-token prompts, and it is slow: 300 GB/s and weak prefill). A100 has no FP8 compute (weights
dequantize), so it is the worst value. The step is prefill-bound (about 8k prompt tokens, ~300 output), so raw FP8 dense
FLOPs per dollar-hour is the first-order guide: H100 about 1979 TFLOPS / $4.29 = 460, L4 about 242 / $0.74 = 330, L40S about
366 / $1.99 = 184. That says H100 is not obviously wasteful for a prefill-heavy step, and L40S is not obviously cheapest. Real
utilisation differs from the peak figures. I would default the 8B to **L40S** (48 GB, FP8-capable, lowest floor per
bring-up and idle), and settle it with a bake-off during the tuning run: about 100 tuning steps at concurrency 32 on L40S then on H100
(`ECOSIM_VLLM_GPU=H100`, redeploy), cost about $0.05 each, compare `rate x wall / steps`, and use the cheaper one for the test run. The 30B stays on H100.
