"""Check that a live vLLM server runs a hybrid Qwen3 model with thinking OFF (pre-registration A5). Standard library.

    SSL_CERT_FILE=/etc/ssl/cert.pem ECOSIM_LLM_BASE_URL=https://<ws>--ecosim-vllm-8b-serve.modal.run/v1 \\
      ECOSIM_LLM_MODEL=Qwen/Qwen3-8B-FP8 ECOSIM_LLM_API_KEY=<key> python3 scripts/verify_thinking_off.py

It sends three schema-constrained requests (about 3 cents of GPU at most, plus a cold start if the server is asleep),
none of them with the client's ``ECOSIM_LLM_EXTRA_BODY``, so it tests the SERVER's default:
  default : no ``chat_template_kwargs``      (what the server does on its own)
  off     : ``enable_thinking: false``       (explicit)
  on      : ``enable_thinking: true``        (explicit; the control)
Why three: the server runs without a reasoning parser and with schema-constrained output, so the JSON grammar applies
from the first token and a thinking-on request could not emit ``<think>`` text in ``content`` either. The reliable
signal is the prompt: with thinking off Qwen3's chat template appends an empty ``<think>\\n\\n</think>\\n\\n`` block, so
the off prompt has MORE tokens than the on prompt. PASS needs: default prompt_tokens == off prompt_tokens > on
prompt_tokens, and the default reply has valid JSON, no ``<think>`` text and no reasoning field. Exit 0 on PASS, 1 on FAIL.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["answer", "confidence"],
          "properties": {"answer": {"type": "string", "enum": ["yes", "no"]}, "confidence": {"type": "integer"}}}
PROMPT = ("A shopper has 40 dollars and sees a lamp for 35 dollars with 8 dollars shipping. Think carefully about "
          "whether they can afford it, then answer. Reply as JSON.")


def analyze(reply: dict) -> dict:
    """The facts we check, from one chat-completions response body (no network)."""
    msg = (reply.get("choices") or [{}])[0].get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
    usage = reply.get("usage") or {}
    try:
        json.loads(content)
        valid = True
    except ValueError:
        valid = False
    return {"has_reasoning_field": bool(str(reasoning).strip()),
            "has_think_text": "<think>" in content or "</think>" in content,
            "valid_json": valid, "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens")}


def judge(default: dict, off: dict, on: dict) -> tuple[bool, list[str]]:
    """PASS/FAIL from three ``analyze`` results, with the reasons for a FAIL."""
    why = []
    if default["has_reasoning_field"]:
        why.append("default reply carries reasoning content")
    if default["has_think_text"]:
        why.append("default reply contains <think> text")
    if not default["valid_json"]:
        why.append("default reply is not valid JSON")
    d, o, n = default["prompt_tokens"], off["prompt_tokens"], on["prompt_tokens"]
    if None in (d, o, n):
        why.append("a response had no usage.prompt_tokens")
    else:
        if not o > n:
            why.append(f"explicit-off prompt ({o}) is not longer than explicit-on ({n}): the template did not switch")
        if d != o:
            why.append(f"default prompt ({d}) differs from explicit-off ({o}): the server default is not thinking-off")
    return (not why), why


def _post(base: str, model: str, key: str | None, extra: dict | None) -> dict:
    body = {"model": model, "temperature": 0, "max_tokens": 400,
            "messages": [{"role": "user", "content": PROMPT}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "check", "schema": SCHEMA, "strict": True}}}
    body.update(extra or {})
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", json.dumps(body).encode(), headers)
    with urllib.request.urlopen(req, timeout=300) as r:  # a cold start can take ~2 minutes
        return json.loads(r.read())


def main() -> int:
    base, model, key = os.environ.get("ECOSIM_LLM_BASE_URL"), os.environ.get("ECOSIM_LLM_MODEL"), os.environ.get("ECOSIM_LLM_API_KEY")
    if not base or not model:
        print("set ECOSIM_LLM_BASE_URL and ECOSIM_LLM_MODEL (and ECOSIM_LLM_API_KEY)", file=sys.stderr)
        return 2
    res = {}
    for name, extra in (("default", None), ("off", {"chat_template_kwargs": {"enable_thinking": False}}),
                        ("on", {"chat_template_kwargs": {"enable_thinking": True}})):
        res[name] = analyze(_post(base, model, key, extra))
        print(f"{name:8s} {res[name]}")
    ok, why = judge(res["default"], res["off"], res["on"])
    print("PASS: thinking is off by server default" if ok else "FAIL: " + "; ".join(why))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
