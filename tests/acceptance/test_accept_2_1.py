"""Acceptance tests for micro-phase 2.1 (inference backend). Offline only: local fake server, tmp_path ledgers."""
import json
import multiprocessing as mp
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from ecosim.infrastructure import llm_client
from ecosim.infrastructure.llm_client import Client, Config, LLMOutputError, Usage
from ecosim.infrastructure.spend import ALLOCATIONS, BudgetExceeded, Meter, Prices

ROOT = Path(__file__).resolve().parents[2]
MODAL_SRC = ROOT / "scripts" / "modal_vllm.py"
SCHEMA = {"type": "object", "required": ["action", "confidence"],
          "properties": {"action": {"type": "string", "enum": ["click", "leave"]},
                         "confidence": {"type": "number"}}}
KEY = "sk-ACCEPT-SECRET-9f3a"
P = Prices(prompt_per_m=1.0, cached_per_m=0.1, completion_per_m=2.0, gpu_usd_per_hour=3.6)


class Fake:
    """OpenAI-compatible fake. Tracks requests; reports cached_tokens when the same prompt text was seen before."""

    def __init__(self, contents=None, delay=0.0):
        self.contents = list(contents or [])
        self.requests, self.headers = [], []
        self.seen, self.lock, self.delay = set(), threading.Lock(), delay
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                key = json.dumps(body["messages"], sort_keys=True)
                with outer.lock:
                    outer.requests.append(body)
                    outer.headers.append(dict(self.headers))
                    hit = key in outer.seen
                    outer.seen.add(key)
                    content = outer.contents.pop(0) if outer.contents else '{"action":"click","confidence":0.5}'
                if outer.delay:
                    import time
                    time.sleep(outer.delay)
                out = json.dumps({"choices": [{"message": {"content": content}}],
                                  "usage": {"prompt_tokens": 1000, "completion_tokens": 20,
                                            "prompt_tokens_details": {"cached_tokens": 900 if hit else 0}}}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}/v1"

    def close(self):
        self.srv.shutdown()


@pytest.fixture
def fake():
    made = []

    def make(*a, **k):
        f = Fake(*a, **k)
        made.append(f)
        return f
    yield make
    for f in made:
        f.close()


def client(f, key=KEY):
    return Client(Config(f.url, "test-model", key), backoff_base=0.01)


MSGS = [{"role": "system", "content": "shared prefix"}, {"role": "user", "content": "tail"}]


# ---- Deliverable: schema-guided request shape; "smoke returns schema-valid JSON" (offline analogue) ----------

def test_request_is_strict_json_schema_with_all_fields(fake):
    """2.1 done-when (smoke, offline): request carries strict json_schema response_format, model, messages, max_tokens."""
    f = fake()
    out, _ = client(f).complete(MSGS, SCHEMA, max_tokens=77, name="shopper_step")
    body = f.requests[0]
    rf = body["response_format"]
    assert rf == {"type": "json_schema", "json_schema": {"name": "shopper_step", "schema": SCHEMA, "strict": True}}
    assert body["messages"] == MSGS and body["model"] == "test-model" and body["max_tokens"] == 77
    assert f.headers[0]["Content-Type"] == "application/json"
    validate_ok = out["action"] in SCHEMA["properties"]["action"]["enum"]
    assert validate_ok


def test_returned_json_is_schema_valid_or_raises(fake):
    """2.1 done-when: the client never hands back schema-invalid JSON (wrong enum twice -> LLMOutputError)."""
    f = fake(['{"action":"buy","confidence":1}', '{"action":"click"}'])
    with pytest.raises(LLMOutputError):
        client(f).complete(MSGS, SCHEMA, max_tokens=10)


def test_contract_returns_json_and_usage_tuple(fake):
    """2.1 contract: complete(messages, schema, max_tokens) -> (json, Usage)."""
    f = fake()
    res = client(f).complete(MSGS, SCHEMA, max_tokens=10)
    assert isinstance(res, tuple) and len(res) == 2
    assert isinstance(res[0], dict) and isinstance(res[1], Usage)


def test_module_level_complete_uses_environment(fake, monkeypatch):
    """2.1 deliverable: model id and endpoint come from environment variables (module-level complete())."""
    f = fake()
    monkeypatch.setenv("ECOSIM_LLM_BASE_URL", f.url)
    monkeypatch.setenv("ECOSIM_LLM_MODEL", "env-model")
    monkeypatch.setenv("ECOSIM_LLM_API_KEY", KEY)
    out, _ = llm_client.complete(MSGS, SCHEMA, max_tokens=10)
    assert out["action"] == "click"
    assert f.requests[0]["model"] == "env-model"
    assert f.headers[0]["Authorization"] == f"Bearer {KEY}"


# ---- Done when: second call with the same prefix shows a cache hit ------------------------------------------

def test_cache_hit_surfaces_in_usage(fake):
    """2.1 done-when: a repeated prompt reports cached_tokens > 0 in Usage (first call reports 0)."""
    f = fake()
    c = client(f)
    _, u1 = c.complete(MSGS, SCHEMA, max_tokens=10)
    _, u2 = c.complete(MSGS, SCHEMA, max_tokens=10)
    assert u1.cached_tokens == 0 and u2.cached_tokens == 900
    assert u2.cached_tokens <= u2.prompt_tokens


# ---- Deliverable: every call logs tokens, latency, cost -----------------------------------------------------

def test_metered_call_logs_tokens_latency_cost(fake, tmp_path):
    """2.1 deliverable: each metered call writes a ledger charge row with tokens, latency and dollars."""
    f = fake(delay=0.02)
    m = Meter(tmp_path / "l.jsonl", P)
    _, u = client(f).complete(MSGS, SCHEMA, max_tokens=10, meter=m, allocation="test1-dev")
    rows = [json.loads(x) for x in (tmp_path / "l.jsonl").read_text().splitlines()]
    assert [r["kind"] for r in rows] == ["reserve", "charge"]
    ch = rows[1]
    assert ch["id"] == rows[0]["id"] and ch["alloc"] == "test1-dev"
    assert (ch["prompt"], ch["cached"], ch["completion"]) == (1000, 0, 20)
    assert ch["latency_s"] >= 0.02 and ch["latency_s"] == pytest.approx(u.latency_s, abs=1e-3)
    assert ch["usd"] == pytest.approx(P.cost(u)) and ch["usd"] == pytest.approx((1000 * 1.0 + 20 * 2.0) / 1e6)


def test_cached_tokens_priced_lower(fake, tmp_path):
    """2.1 deliverable (cost): a cache-hit call costs less than a cold call of equal size."""
    f = fake()
    m = Meter(tmp_path / "l.jsonl", P)
    c = client(f)
    _, u1 = c.complete(MSGS, SCHEMA, max_tokens=10, meter=m, allocation="test1-dev")
    s1 = m.spent("test1-dev")
    _, u2 = c.complete(MSGS, SCHEMA, max_tokens=10, meter=m, allocation="test1-dev")
    assert m.spent("test1-dev") - s1 < s1


def test_retry_attempts_all_billed(fake, tmp_path):
    """2.1 deliverable (cost): a bad-output retry bills both attempts in the ledger."""
    f = fake(["not json", '{"action":"leave","confidence":0.1}'])
    m = Meter(tmp_path / "l.jsonl", P)
    _, u = client(f).complete(MSGS, SCHEMA, max_tokens=10, meter=m, allocation="test1-dev")
    assert u.attempts == 2 and u.prompt_tokens == 2000 and u.cached_tokens == 900
    # attempt 2 repeats the prompt, so the fake reports 900 cached tokens for it
    assert m.spent("test1-dev") == pytest.approx((1040 + 100 + 90 + 40) / 1e6)


def test_failed_output_still_billed_and_hold_closed(fake, tmp_path):
    """2.1 deliverable (cost): when output is invalid twice, the real usage is charged and no reservation stays open."""
    f = fake(["x", "y"])
    m = Meter(tmp_path / "l.jsonl", P)
    with pytest.raises(LLMOutputError):
        client(f).complete(MSGS, SCHEMA, max_tokens=10, meter=m, allocation="test1-dev")
    t = m.totals()["test1-dev"]
    assert t["reserved"] == 0 and t["spent"] == pytest.approx((1040 + 100 + 90 + 40) / 1e6)


# ---- Spend cap enforced in code, before the call ------------------------------------------------------------

def test_cap_refuses_before_any_request_and_records_nothing(fake, tmp_path):
    """2.1 deliverable: the cap is checked before sending; over-cap call sends no request and writes no row."""
    f = fake()
    m = Meter(tmp_path / "l.jsonl", P, {"a": 0.001})
    with pytest.raises(BudgetExceeded):
        client(f).complete(MSGS, SCHEMA, max_tokens=5000, meter=m, allocation="a", est_prompt_tokens=1000)
    assert f.requests == []
    assert not (tmp_path / "l.jsonl").exists() or (tmp_path / "l.jsonl").read_text() == ""


def test_cap_stops_a_sequence_of_calls_at_the_cap(fake, tmp_path):
    """2.1 deliverable: repeated calls stop once the allocation is exhausted; spent never exceeds the cap."""
    f = fake()
    per_call = (1000 * 1.0 + 20 * 2.0) / 1e6  # actual cost; reservation is larger (max_tokens=50)
    cap = per_call * 5.5
    m = Meter(tmp_path / "l.jsonl", P, {"a": cap})
    done = 0
    for _ in range(50):
        try:
            client(f).complete(MSGS, SCHEMA, max_tokens=20, meter=m, allocation="a", est_prompt_tokens=1000)
            done += 1
        except BudgetExceeded:
            break
    assert 1 <= done < 50
    assert m.spent("a") <= cap + 1e-12
    assert len(f.requests) == done


def test_unknown_allocation_and_missing_allocation(fake, tmp_path):
    """2.1 deliverable: a meter without an allocation, or an unknown allocation, is refused before any request."""
    f = fake()
    m = Meter(tmp_path / "l.jsonl", P)
    with pytest.raises(llm_client.LLMConfigError):
        client(f).complete(MSGS, SCHEMA, max_tokens=5, meter=m)
    with pytest.raises(KeyError):
        client(f).complete(MSGS, SCHEMA, max_tokens=5, meter=m, allocation="nope")
    assert f.requests == []


def test_threads_cannot_overspend_through_client(fake, tmp_path):
    """2.1 deliverable (G2 cap): concurrent metered calls reserve first, so committed spend stays within the cap."""
    f = fake(delay=0.01)
    per_call = (1000 * 1.0 + 20 * 2.0) / 1e6
    cap = per_call * 10.5
    path = tmp_path / "l.jsonl"
    ok, refused = [], []

    def run():
        m = Meter(path, P, {"a": cap})
        try:
            client(f).complete(MSGS, SCHEMA, max_tokens=20, meter=m, allocation="a", est_prompt_tokens=1000)
            ok.append(1)
        except BudgetExceeded:
            refused.append(1)

    ts = [threading.Thread(target=run) for _ in range(40)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    m = Meter(path, P, {"a": cap})
    assert m.spent("a") <= cap + 1e-12 and m.totals()["a"]["reserved"] == 0
    assert len(ok) + len(refused) == 40 and len(f.requests) == len(ok) and refused


def _reserve_worker(args):
    path, n = args
    m = Meter(path, P, {"a": 1.0})
    got = 0
    for _ in range(n):
        try:
            m.reserve("a", 0.01)
            got += 1
        except BudgetExceeded:
            pass
    return got


def test_concurrent_processes_reservations_never_exceed(tmp_path):
    """2.1 deliverable: reservations from many processes on one ledger cannot jointly exceed the cap."""
    path = str(tmp_path / "l.jsonl")
    with mp.get_context("fork").Pool(8) as pool:
        got = pool.map(_reserve_worker, [(path, 25)] * 8)  # 200 holds of $0.01 vs $1.00
    assert sum(got) == 100
    # The cap, read from the ledger itself before any other meter touches it: 100 holds totalling exactly $1.00.
    rows = [json.loads(l) for l in Path(path).read_text().splitlines()]
    assert [r["kind"] for r in rows] == ["reserve"] * 100
    assert sum(r["usd"] for r in rows) == pytest.approx(1.0) and len({r["id"] for r in rows}) == 100
    # The workers have exited, so a new meter gives their holds back (docs/session.md, "Reservations of a dead process").
    t = Meter(path, P, {"a": 1.0}).totals()["a"]
    assert t["reserved"] == pytest.approx(0.0) and t["remaining"] == pytest.approx(1.0) and t["spent"] == 0
    after = [json.loads(l) for l in Path(path).read_text().splitlines()][100:]
    assert [r["kind"] for r in after] == ["release"] * 100 and {r["id"] for r in after} == {r["id"] for r in rows}


def test_cap_per_allocation_is_independent(tmp_path):
    """2.1 deliverable: exhausting one allocation does not block another."""
    m = Meter(tmp_path / "l.jsonl", P, {"a": 0.1, "b": 0.1})
    m.charge("a", Usage(prompt_tokens=100_000))
    with pytest.raises(BudgetExceeded):
        m.charge("a", Usage(prompt_tokens=1000))
    m.charge("b", Usage(prompt_tokens=100_000))


def test_gpu_seconds_charge_respects_cap(tmp_path):
    """2.1 deliverable: GPU-second charges go through the same cap check and are refused without recording."""
    m = Meter(tmp_path / "l.jsonl", P, {"a": 0.05})  # 3.6 $/h = 0.001 $/s
    m.charge_gpu_seconds("a", 40)
    with pytest.raises(BudgetExceeded):
        m.charge_gpu_seconds("a", 20)
    assert m.spent("a") == pytest.approx(0.04)


def test_torn_final_line_does_not_break_ledger(tmp_path):
    """2.1 deliverable: a crashed writer's torn last line is ignored; existing spend still counts."""
    path = tmp_path / "l.jsonl"
    m = Meter(path, P, {"a": 1.0})
    m.charge("a", Usage(prompt_tokens=100_000))
    with open(path, "a") as fh:
        fh.write('{"kind":"charge","alloc":"a","usd":')
    assert m.spent("a") == pytest.approx(0.1)


def test_allocations_sum_to_preregistered_total():
    """2.1 deliverable (G2): code-level caps sum to the $20 preregistered total."""
    assert sum(ALLOCATIONS.values()) == pytest.approx(20.0)


# ---- Keys only from env, never in ledger / logs / errors ----------------------------------------------------

def test_key_not_in_ledger_or_exceptions(fake, tmp_path):
    """2.1 deliverable: the API key never reaches the spend ledger, even through retries and failures."""
    f = fake(["bad", "bad"])
    m = Meter(tmp_path / "l.jsonl", P)
    with pytest.raises(LLMOutputError) as ei:
        client(f).complete(MSGS, SCHEMA, max_tokens=10, meter=m, allocation="test1-dev")
    assert KEY not in str(ei.value)
    f2 = fake()
    client(f2).complete(MSGS, SCHEMA, max_tokens=10, meter=m, allocation="test1-dev")
    assert KEY not in (tmp_path / "l.jsonl").read_text()
    assert "Authorization" not in (tmp_path / "l.jsonl").read_text()


def test_key_echoed_by_server_is_scrubbed(tmp_path):
    """2.1 deliverable: an error body that echoes the key is redacted from the raised exception."""
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            msg = f"bad key {self.headers.get('Authorization')}".encode()
            self.send_response(401)
            self.send_header("Content-Length", str(len(msg)))
            self.end_headers()
            self.wfile.write(msg)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        c = Client(Config(f"http://127.0.0.1:{srv.server_address[1]}/v1", "m", KEY), backoff_base=0.01)
        with pytest.raises(llm_client.LLMRequestError) as ei:
            c.complete(MSGS, SCHEMA, max_tokens=5)
        assert KEY not in str(ei.value) and "<redacted>" in str(ei.value)
    finally:
        srv.shutdown()


def test_key_only_from_env_and_not_in_repr_or_source():
    """2.1 deliverable: key is read from ECOSIM_LLM_API_KEY only; repr hides it; client source has no key literal."""
    c = Config.from_env({"ECOSIM_LLM_BASE_URL": "http://x/v1", "ECOSIM_LLM_MODEL": "m", "ECOSIM_LLM_API_KEY": KEY})
    assert c.api_key == KEY and KEY not in repr(c) and KEY not in str(c)
    assert Config.from_env({"ECOSIM_LLM_BASE_URL": "http://x/v1", "ECOSIM_LLM_MODEL": "m"}).api_key is None
    assert Config.from_env({"ECOSIM_LLM_BASE_URL": "http://x/v1", "ECOSIM_LLM_MODEL": "m",
                            "ECOSIM_LLM_API_KEY": ""}).api_key is None
    src = (ROOT / "ecosim" / "infrastructure" / "llm_client.py").read_text()
    assert "ECOSIM_LLM_API_KEY" in src and not re.search(r"sk-[A-Za-z0-9]{8,}", src)


# ---- Modal app (static read; never imported, never deployed) ------------------------------------------------

@pytest.fixture(scope="module")
def modal_src():
    return MODAL_SRC.read_text()


def test_modal_app_sets_prefix_caching_and_prompt_token_details(modal_src):
    """2.1 done-when (cache hit): the vLLM command enables prefix caching and prompt-token details (cached_tokens)."""
    assert '"--enable-prefix-caching"' in modal_src
    assert '"--enable-prompt-tokens-details"' in modal_src


def test_modal_app_serves_expected_model_and_name(modal_src):
    """2.1 deliverable: serves Qwen3-30B-A3B-Instruct-2507 FP8 and exposes the same id as served-model-name."""
    assert '"Qwen/Qwen3-30B-A3B-Instruct-2507-FP8"' in modal_src
    assert re.search(r'"--served-model-name",\s*MODEL', modal_src)
    assert re.search(r'"vllm",\s*"serve",\s*MODEL', modal_src)


def test_modal_app_cost_guards(modal_src):
    """2.1 deliverable (G2): one GPU max, scale to zero, pinned vLLM version."""
    assert "max_containers=1" in modal_src and "min_containers=0" in modal_src
    assert re.search(r"scaledown_window=SCALEDOWN_S", modal_src) and re.search(r"SCALEDOWN_S\s*=\s*120\b", modal_src)
    assert re.search(r'VLLM_VERSION\s*=\s*"\d+\.\d+\.\d+"', modal_src)
    assert 'f"vllm=={VLLM_VERSION}"' in modal_src


def test_modal_app_key_from_secret_not_argv_or_literal(modal_src):
    """2.1 deliverable: the server key comes from a Modal Secret via env, never argv or a literal in the file."""
    assert 'modal.Secret.from_name(SECRET_NAME)' in modal_src
    assert 'os.environ["ECOSIM_VLLM_API_KEY"]' in modal_src and '"VLLM_API_KEY"' in modal_src
    cmd = modal_src[modal_src.index("cmd = ["):modal_src.index("]", modal_src.index("cmd = ["))]
    assert "api-key" not in cmd and "API_KEY" not in cmd
    assert not re.search(r"sk-[A-Za-z0-9]{8,}", modal_src)


def test_modal_app_python_parses_without_importing_modal(modal_src):
    """2.1 deliverable: the deploy file is syntactically valid Python (compiled only, never executed)."""
    compile(modal_src, str(MODAL_SRC), "exec")


def test_smoke_report_records_measurements():
    """2.1 done-when: cache hit and throughput were measured and recorded in results/2.1-smoke.md."""
    p = ROOT / "results" / "2.1-smoke.md"
    if not p.exists():
        pytest.skip("results/2.1-smoke.md absent")
    t = p.read_text()
    assert "cached_tokens" in t and "Prefix caching works" in t
    assert "Out tok/s" in t and re.search(r"\|\s*48\s*\|", t)
