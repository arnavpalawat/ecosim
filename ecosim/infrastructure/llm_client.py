"""Client for any OpenAI-compatible chat-completions endpoint (micro-phase 2.1). Standard library only.

Contract (frozen for 2.5, 5.4, 6.3):

    complete(messages, schema, *, max_tokens, temperature=0.0) -> (parsed_json, Usage)

Config comes from the environment: ``ECOSIM_LLM_BASE_URL`` (e.g. ``https://x.modal.run/v1``), ``ECOSIM_LLM_MODEL``,
optional ``ECOSIM_LLM_API_KEY``, optional ``ECOSIM_LLM_EXTRA_BODY`` (a JSON object merged into every request body, e.g.
``{"chat_template_kwargs": {"enable_thinking": false}}`` to run a hybrid Qwen3 model without thinking; never logged). The key is sent as a Bearer header and never logged or put in an exception.

Output is constrained with the server's JSON-schema support (``response_format: json_schema``), then checked
locally against the schema (type / required / enum / nested properties / items). Failure handling:
- 429, 5xx, timeouts and connection errors: retried with exponential backoff (honours ``Retry-After``).
- Invalid JSON or schema-invalid output: one retry (at ``temperature >= 0.3`` and with a different seed,
  ``stable_hash(seed, "retry", 2)``, so it is not a repeat of the same request), then ``LLMOutputError``. Pass
  ``content_retry=False`` for the one-greedy-prediction replay (Test 1): an invalid reply raises ``LLMOutputError`` at
  once, with no second request. Transport retries (above) resend the same request either way.
- One deadline (``deadline_s``, default 180 s, monotonic) covers every attempt of a call, backoff waits included;
  when it passes, ``LLMDeadlineError`` is raised.
- Usage sums every attempt, because every attempt is billed. An error raised after a billed attempt carries the
  usage on ``error.usage`` so the caller can account for it.

Operational notes:
- On macOS python.org builds there is no CA bundle; if HTTPS calls fail certificate checks, set
  ``SSL_CERT_FILE=/etc/ssl/cert.pem`` (or the path from ``certifi.where()``).
- Crowd and replay runs must keep at least 16 calls in flight (A2). Serially the cost per step is about 7x higher
  (measured $0.00186 at concurrency 1 vs $0.00027 at 16; results/2.1-smoke.md).
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any


def stable_hash(*parts) -> int:
    """A hash of ``parts`` that is the same in every process, on every machine and Python version.

    Python's built-in ``hash()`` is randomised per process for ``str`` (PYTHONHASHSEED), so it cannot seed anything
    that must reproduce. This is SHA-256 of the JSON encoding of ``parts`` (so ``(1, "2")`` and ``("1", 2)`` differ),
    folded to a non-negative 31-bit integer, which every inference server accepts as a sampling seed.
    ``parts`` must be JSON-serialisable (ints, strings, floats, bools, None, lists, dicts).
    """
    blob = json.dumps(parts, separators=(",", ":"), sort_keys=True, ensure_ascii=True).encode()
    return int.from_bytes(hashlib.sha256(blob).digest()[:8], "big") % (2 ** 31)


class LLMError(Exception):
    """Base class. Messages never contain the API key. ``usage`` is the ``Usage`` of attempts that were already
    billed when the error was raised (``None`` if nothing was billed)."""

    usage: "Usage | None" = None
    transport_retries: int = 0  # resends of the same request before the error was raised


class LLMConfigError(LLMError):
    pass


class LLMRequestError(LLMError):
    """Non-retryable HTTP error, or retries exhausted."""


class LLMOutputError(LLMError):
    """The model returned invalid JSON or schema-invalid JSON after the one allowed retry."""


class LLMDeadlineError(LLMError):
    """The overall deadline of one ``complete`` call passed (all attempts, backoff waits included). Transient: the
    session loop treats it like an invalid output."""


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int = 0
    cached_tokens: int = 0  # subset of prompt_tokens served from the prefix cache
    completion_tokens: int = 0
    latency_s: float = 0.0  # wall time of all attempts, including retries and backoff waits
    attempts: int = 1  # model replies received (a content retry makes it 2); transport retries are not counted here
    transport_retries: int = 0  # resends of the same request after a timeout, connection error, 429 or 5xx
    served_model: str | None = None  # the model id the server says answered (response ``model``), for audit

    def __add__(self, o: "Usage") -> "Usage":
        return Usage(self.prompt_tokens + o.prompt_tokens, self.cached_tokens + o.cached_tokens,
                     self.completion_tokens + o.completion_tokens, self.latency_s + o.latency_s,
                     self.attempts + o.attempts, self.transport_retries + o.transport_retries,
                     o.served_model or self.served_model)


@dataclass(frozen=True)
class Config:
    base_url: str
    model: str
    api_key: str | None = None
    extra_body: dict | None = None  # merged into every request (never overrides the client's own fields)

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "Config":
        e = os.environ if env is None else env
        base, model = e.get("ECOSIM_LLM_BASE_URL"), e.get("ECOSIM_LLM_MODEL")
        if not base or not model:
            raise LLMConfigError("set ECOSIM_LLM_BASE_URL and ECOSIM_LLM_MODEL")
        extra = None
        raw = e.get("ECOSIM_LLM_EXTRA_BODY")
        if raw:
            try:
                extra = json.loads(raw)
            except ValueError:
                extra = None
            if not isinstance(extra, dict):  # the value itself is not echoed
                raise LLMConfigError("ECOSIM_LLM_EXTRA_BODY must be a JSON object")
        return cls(base.rstrip("/"), model, e.get("ECOSIM_LLM_API_KEY") or None, extra)

    def __repr__(self) -> str:  # keep the key out of any repr/log
        return f"Config(base_url={self.base_url!r}, model={self.model!r}, api_key={'<set>' if self.api_key else None})"


_TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}


def validate(value: Any, schema: dict, path: str = "$") -> None:
    """Minimal JSON-schema check (type, required, enum, properties, items). Raises ValueError."""
    t = schema.get("type")
    if t:
        ok = False
        for name in ([t] if isinstance(t, str) else t):
            if name == "integer":
                ok = ok or (isinstance(value, int) and not isinstance(value, bool))
            elif name == "number":
                ok = ok or (isinstance(value, (int, float)) and not isinstance(value, bool))
            elif name in _TYPES:
                ok = ok or isinstance(value, _TYPES[name])
        if not ok:
            raise ValueError(f"{path}: expected {t}, got {type(value).__name__}")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{path}: {value!r} not in enum")
    if isinstance(value, dict):
        for k in schema.get("required", []):
            if k not in value:
                raise ValueError(f"{path}: missing required key {k!r}")
        for k, sub in schema.get("properties", {}).items():
            if k in value:
                validate(value[k], sub, f"{path}.{k}")
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for i, v in enumerate(value):
            validate(v, schema["items"], f"{path}[{i}]")


class Client:
    def __init__(self, config: Config | None = None, *, timeout: float = 120.0, max_retries: int = 4,
                 backoff_base: float = 1.0, backoff_max: float = 30.0, deadline_s: float = 180.0):
        self.config = config or Config.from_env()
        self.timeout, self.max_retries, self.deadline_s = timeout, max_retries, deadline_s
        self.backoff_base, self.backoff_max = backoff_base, backoff_max

    # -- internals ---------------------------------------------------------------------------------
    def _scrub(self, text: str) -> str:
        k = self.config.api_key
        return text.replace(k, "<redacted>") if k else text

    def _post(self, body: dict, deadline: float | None = None, retries: list | None = None) -> tuple[dict, float]:
        """One HTTP round trip with transient-error retries. Returns (response json, seconds spent). ``deadline`` is
        a ``time.monotonic()`` value; past it, ``LLMDeadlineError``. ``retries`` (a list) gets one item per resend."""
        url = self.config.base_url + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        data = json.dumps(body).encode()
        t0 = time.monotonic()
        for attempt in range(self.max_retries + 1):
            wait = min(self.backoff_max, self.backoff_base * 2 ** attempt) * random.uniform(0.5, 1.0)
            left = None if deadline is None else deadline - time.monotonic()
            if left is not None and left <= 0:
                raise LLMDeadlineError("deadline passed before the request could be sent")
            try:
                req = urllib.request.Request(url, data=data, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=self.timeout if left is None else min(self.timeout, left)) as r:
                    return json.loads(r.read()), time.monotonic() - t0
            except urllib.error.HTTPError as e:
                status = e.code
                detail = self._scrub(e.read(500).decode("utf-8", "replace"))
                if status != 429 and status < 500:
                    raise LLMRequestError(f"HTTP {status}: {detail}") from None
                ra = e.headers.get("Retry-After") if e.headers else None
                if ra and ra.isdigit():
                    wait = min(self.backoff_max, float(ra))
                err = f"HTTP {status}: {detail}"
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
                err = f"{type(e).__name__}: {self._scrub(str(e))}"
            if attempt == self.max_retries:
                raise LLMRequestError(f"gave up after {attempt + 1} attempts; last error: {err}") from None
            if deadline is not None and time.monotonic() + wait >= deadline:
                raise LLMDeadlineError(f"deadline passed while retrying; last error: {err}") from None
            if retries is not None:
                retries.append(attempt)
            time.sleep(wait)
        raise AssertionError("unreachable")

    # -- public ------------------------------------------------------------------------------------
    def complete(self, messages: list[dict], schema: dict, *, max_tokens: int, temperature: float = 0.0,
                 name: str = "response", meter: Any = None, allocation: str | None = None,
                 est_prompt_tokens: int | None = None, seed: int | None = None,
                 deadline_s: float | None = None, content_retry: bool = True) -> tuple[dict, Usage]:
        """Schema-constrained chat completion. ``seed`` (when not None) is sent as the OpenAI-compatible ``seed``
        field, for reproducible sampling (2.5). If ``meter`` and ``allocation`` are given (a ``spend.Meter``), the
        call reserves its worst-case cost first (raises ``BudgetExceeded`` before any request is sent) and then
        settles the real usage. The retry after an invalid output uses ``stable_hash(seed, "retry", 2)`` as its seed.
        ``deadline_s`` (default: the client's) bounds the whole call. ``content_retry=False`` makes an invalid reply
        final (``LLMOutputError`` after the first reply), so a caller that needs exactly one greedy prediction gets it."""
        deadline = time.monotonic() + (self.deadline_s if deadline_s is None else deadline_s)
        res = None
        if meter is not None:
            if not allocation:
                raise LLMConfigError("allocation is required when a meter is given")
            if est_prompt_tokens is None:
                est_prompt_tokens = sum(len(str(m.get("content", ""))) for m in messages) // 3 + 50
            res = meter.reserve(allocation, meter.estimate_usd(est_prompt_tokens, max_tokens, allocation))
        total = Usage(attempts=0)
        retried = 0  # transport resends over the whole call, also when it failed
        try:
            for try_no in range(2 if content_retry else 1):
                body = {
                    **(self.config.extra_body or {}),
                    "model": self.config.model, "messages": messages, "max_tokens": max_tokens,
                    "temperature": temperature if try_no == 0 else max(temperature, 0.3),
                    "response_format": {"type": "json_schema",
                                        "json_schema": {"name": name, "schema": schema, "strict": True}},
                }
                if seed is not None:
                    body["seed"] = seed if try_no == 0 else stable_hash(seed, "retry", try_no + 1)
                resent: list = []
                try:
                    resp, secs = self._post(body, deadline, resent)
                except LLMError:
                    retried += len(resent)
                    raise
                retried += len(resent)
                u = resp.get("usage") or {}
                det = u.get("prompt_tokens_details") or {}
                total = total + Usage(int(u.get("prompt_tokens") or 0), int(det.get("cached_tokens") or 0),
                                      int(u.get("completion_tokens") or 0), secs, 1, len(resent),
                                      resp.get("model") if isinstance(resp.get("model"), str) else None)
                try:
                    text = resp["choices"][0]["message"]["content"]
                    parsed = json.loads(text)
                    validate(parsed, schema)
                    out = parsed
                    break
                except (KeyError, IndexError, TypeError, ValueError) as e:  # JSONDecodeError is a ValueError
                    last = f"{type(e).__name__}: {self._scrub(str(e))[:200]}"
            else:
                raise LLMOutputError(f"invalid output{' after retry' if content_retry else ''}: {last}")
        except BaseException as e:
            if isinstance(e, LLMError):
                e.transport_retries = retried
                if total.attempts:
                    e.usage = total
            if res is not None:
                meter.settle(res, total) if total.attempts else meter.release(res)
            raise
        if res is not None:
            meter.settle(res, total)
        return out, total


def complete(messages: list[dict], schema: dict, *, max_tokens: int, temperature: float = 0.0, **kw) -> tuple[dict, Usage]:
    """Module-level convenience: a client built from the environment."""
    return Client().complete(messages, schema, max_tokens=max_tokens, temperature=temperature, **kw)
