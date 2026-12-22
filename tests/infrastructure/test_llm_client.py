import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from ecosim.infrastructure.llm_client import (Client, Config, LLMConfigError, LLMDeadlineError, LLMOutputError, LLMRequestError, Usage,
                                              stable_hash, validate)

SCHEMA = {"type": "object", "required": ["action", "n"],
          "properties": {"action": {"type": "string", "enum": ["click", "leave"]}, "n": {"type": "integer"}}}
KEY = "sk-SECRET-KEY-123"


class Fake:
    """Fake OpenAI-compatible server. `script` is a list of (status, content, headers) consumed per request."""

    def __init__(self, script):
        self.script, self.requests, self.auth = list(script), [], []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append((self.path, body))
                outer.auth.append(self.headers.get("Authorization"))
                status, content = outer.script.pop(0) if outer.script else outer.default
                if status != 200:
                    self.send_response(status)
                    self.send_header("Content-Length", "4")
                    self.end_headers()
                    self.wfile.write(b"oops")
                    return
                out = json.dumps({"model": "served-id", "choices": [{"message": {"content": content}}],
                                  "usage": {"prompt_tokens": 100, "completion_tokens": 7,
                                            "prompt_tokens_details": {"cached_tokens": 64}}}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        self.default = (200, '{"action":"click","n":1}')
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}/v1"

    def close(self):
        self.srv.shutdown()


@pytest.fixture
def fake():
    made = []

    def make(script=()):
        f = Fake(script)
        made.append(f)
        return f
    yield make
    for f in made:
        f.close()


def client(f, key=KEY, **kw):
    return Client(Config(f.url, "m", key), backoff_base=0.01, **kw)


def test_schema_passthrough_and_usage(fake):
    f = fake()
    out, u = client(f).complete([{"role": "user", "content": "hi"}], SCHEMA, max_tokens=50)
    assert out == {"action": "click", "n": 1}
    path, body = f.requests[0]
    assert path == "/v1/chat/completions"
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["schema"] == SCHEMA
    assert body["model"] == "m" and body["max_tokens"] == 50 and body["temperature"] == 0.0
    assert (u.prompt_tokens, u.cached_tokens, u.completion_tokens, u.attempts) == (100, 64, 7, 1)
    assert u.latency_s > 0
    assert f.auth[0] == f"Bearer {KEY}"


def test_seed_sent_only_when_given(fake):
    f = fake()
    client(f).complete([], SCHEMA, max_tokens=5)
    client(f).complete([], SCHEMA, max_tokens=5, seed=0)
    client(f).complete([], SCHEMA, max_tokens=5, seed=1234)
    assert "seed" not in f.requests[0][1]
    assert f.requests[1][1]["seed"] == 0 and f.requests[2][1]["seed"] == 1234


def test_no_auth_header_without_key(fake):
    f = fake()
    client(f, key=None).complete([], SCHEMA, max_tokens=5)
    assert f.auth[0] is None


def test_retry_500_then_success(fake):
    f = fake([(500, ""), (503, ""), (429, "")])
    out, u = client(f).complete([], SCHEMA, max_tokens=5)
    assert out["action"] == "click" and len(f.requests) == 4


def test_retries_exhausted_and_4xx_not_retried(fake):
    f = fake([(500, "")] * 10)
    with pytest.raises(LLMRequestError):
        client(f, max_retries=2).complete([], SCHEMA, max_tokens=5)
    assert len(f.requests) == 3
    f2 = fake([(400, "")])
    with pytest.raises(LLMRequestError):
        client(f2).complete([], SCHEMA, max_tokens=5)
    assert len(f2.requests) == 1


def test_invalid_json_retry_then_ok_and_usage_sums(fake):
    f = fake([(200, "{not json"), (200, '{"action":"leave","n":2}')])
    out, u = client(f).complete([], SCHEMA, max_tokens=5)
    assert out["action"] == "leave" and u.prompt_tokens == 200 and u.attempts == 2
    assert f.requests[1][1]["temperature"] >= 0.3


def test_schema_invalid_twice_raises(fake):
    f = fake([(200, '{"action":"jump","n":1}'), (200, '{"action":"click"}')])
    with pytest.raises(LLMOutputError):
        client(f).complete([], SCHEMA, max_tokens=5)
    assert len(f.requests) == 2


def test_api_key_never_in_exceptions_or_repr(fake):
    f = fake([(401, "")])
    with pytest.raises(LLMRequestError) as ei:
        client(f).complete([], SCHEMA, max_tokens=5)
    assert KEY not in str(ei.value) and KEY not in repr(Config(f.url, "m", KEY))
    f2 = fake([(200, "x")] * 2)
    with pytest.raises(LLMOutputError) as ei:
        client(f2).complete([], SCHEMA, max_tokens=5)
    assert KEY not in str(ei.value)


def test_connection_refused_is_request_error():
    c = Client(Config("http://127.0.0.1:9/v1", "m", KEY), max_retries=1, backoff_base=0.01, timeout=2)
    with pytest.raises(LLMRequestError) as ei:
        c.complete([], SCHEMA, max_tokens=5)
    assert KEY not in str(ei.value)


def test_config_from_env():
    with pytest.raises(LLMConfigError):
        Config.from_env({})
    c = Config.from_env({"ECOSIM_LLM_BASE_URL": "http://x/v1/", "ECOSIM_LLM_MODEL": "m", "ECOSIM_LLM_API_KEY": "k"})
    assert c.base_url == "http://x/v1" and c.api_key == "k"


def test_validate_nested():
    s = {"type": "object", "required": ["a"], "properties": {"a": {"type": "array", "items": {"type": "number"}}}}
    validate({"a": [1, 2.5]}, s)
    with pytest.raises(ValueError):
        validate({"a": [True]}, s)
    with pytest.raises(ValueError):
        validate([], s)


def test_meter_integration(fake, tmp_path):
    from ecosim.infrastructure.spend import BudgetExceeded, Meter
    m = Meter(tmp_path / "l.jsonl")
    f = fake()
    client(f).complete([{"role": "user", "content": "hi"}], SCHEMA, max_tokens=50, meter=m, allocation="test1-dev")
    assert 0 < m.spent("test1-dev") < 0.001 and m.totals()["test1-dev"]["reserved"] == 0
    tiny = Meter(tmp_path / "t.jsonl", allocations={"x": 1e-9})
    n = len(f.requests)
    with pytest.raises(BudgetExceeded):
        client(f).complete([{"role": "user", "content": "hi"}], SCHEMA, max_tokens=50, meter=tiny, allocation="x")
    assert len(f.requests) == n  # no request sent
    f2 = fake([(400, "")])
    with pytest.raises(LLMRequestError):
        client(f2).complete([], SCHEMA, max_tokens=5, meter=m, allocation="test1-dev")
    assert m.totals()["test1-dev"]["reserved"] == 0  # hold released on failure


def test_extra_body_merged_into_every_request_and_never_overrides(fake):
    f = fake()
    extra = {"chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 1}
    c = Client(Config(f.url, "m", KEY, extra), backoff_base=0.01)
    c.complete([], SCHEMA, max_tokens=50)
    c.complete([], SCHEMA, max_tokens=50, seed=3)
    for _, body in f.requests:
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert body["max_tokens"] == 50 and body["model"] == "m"
    assert "chat_template_kwargs" not in str(Config(f.url, "m", KEY, extra))  # repr hides it


def test_extra_body_from_env():
    env = {"ECOSIM_LLM_BASE_URL": "http://x/v1", "ECOSIM_LLM_MODEL": "m",
           "ECOSIM_LLM_EXTRA_BODY": '{"chat_template_kwargs": {"enable_thinking": false}}'}
    assert Config.from_env(env).extra_body == {"chat_template_kwargs": {"enable_thinking": False}}
    assert Config.from_env({k: v for k, v in env.items() if k != "ECOSIM_LLM_EXTRA_BODY"}).extra_body is None
    for bad in ("[1]", "not json", '"x"'):
        with pytest.raises(LLMConfigError) as ei:
            Config.from_env({**env, "ECOSIM_LLM_EXTRA_BODY": bad})
        assert bad not in str(ei.value)

def test_the_invalid_json_retry_uses_a_different_seed(fake):
    f = fake([(200, "{not json"), (200, '{"action":"leave","n":2}')])
    client(f).complete([], SCHEMA, max_tokens=5, seed=42)
    first, second = f.requests[0][1], f.requests[1][1]
    assert first["seed"] == 42 and second["seed"] == stable_hash(42, "retry", 2) != 42
    assert second["temperature"] >= 0.3
    # without a seed nothing is invented
    f2 = fake([(200, "{not json"), (200, '{"action":"leave","n":2}')])
    client(f2).complete([], SCHEMA, max_tokens=5)
    assert "seed" not in f2.requests[1][1]


def test_an_output_error_carries_the_usage_of_both_attempts(fake):
    f = fake([(200, "{not json"), (200, '{"action":"click"}')])
    with pytest.raises(LLMOutputError) as e:
        client(f).complete([], SCHEMA, max_tokens=5, seed=1)
    u = e.value.usage
    assert (u.prompt_tokens, u.cached_tokens, u.completion_tokens, u.attempts) == (200, 128, 14, 2)


def test_a_request_error_after_a_billed_attempt_carries_its_usage(fake):
    f = fake([(200, "{not json"), (400, "")])
    with pytest.raises(LLMRequestError) as e:
        client(f).complete([], SCHEMA, max_tokens=5)
    assert e.value.usage.prompt_tokens == 100 and e.value.usage.attempts == 1
    f2 = fake([(400, "")])
    with pytest.raises(LLMRequestError) as e2:
        client(f2).complete([], SCHEMA, max_tokens=5)
    assert e2.value.usage is None  # nothing was billed


def test_one_deadline_covers_all_attempts(fake):
    f = fake([(500, "")] * 10)
    c = Client(Config(f.url, "m", KEY), backoff_base=5.0, deadline_s=0.2)
    t0 = time.monotonic()
    with pytest.raises(LLMDeadlineError):
        c.complete([], SCHEMA, max_tokens=5)
    assert time.monotonic() - t0 < 2.0 and len(f.requests) == 1  # it did not sit out the 2.5-5 s backoff
    # the per-call override
    with pytest.raises(LLMDeadlineError):
        client(f, deadline_s=60).complete([], SCHEMA, max_tokens=5, deadline_s=0.0)


def test_content_retry_off_makes_the_first_invalid_reply_final(fake):
    f = fake([(200, "{not json"), (200, '{"action":"leave","n":2}')])
    with pytest.raises(LLMOutputError) as e:
        client(f).complete([], SCHEMA, max_tokens=5, seed=42, content_retry=False)
    assert len(f.requests) == 1 and f.requests[0][1]["temperature"] == 0.0 and f.requests[0][1]["seed"] == 42
    assert e.value.usage.attempts == 1 and e.value.usage.prompt_tokens == 100  # the one reply was billed
    assert "after retry" not in str(e.value)
    # the default is unchanged: one content retry at temperature >= 0.3
    f2 = fake([(200, "{not json"), (200, '{"action":"leave","n":2}')])
    out, u = client(f2).complete([], SCHEMA, max_tokens=5)
    assert out["action"] == "leave" and u.attempts == 2 and f2.requests[1][1]["temperature"] >= 0.3


def test_transport_retries_resend_the_same_request_and_are_counted(fake):
    f = fake([(500, ""), (429, "")])
    out, u = client(f).complete([], SCHEMA, max_tokens=5, seed=7, content_retry=False)
    assert out["action"] == "click" and u.attempts == 1 and u.transport_retries == 2
    assert len(f.requests) == 3 and f.requests[0][1] == f.requests[1][1] == f.requests[2][1]  # identical bodies
    out, u = client(fake()).complete([], SCHEMA, max_tokens=5)
    assert u.transport_retries == 0 and u.served_model == "served-id"  # the server's own model id, for the audit
    # a call that gave up reports how many resends it made, with no billed usage
    f3 = fake([(500, "")] * 10)
    with pytest.raises(LLMRequestError) as e:
        client(f3, max_retries=2).complete([], SCHEMA, max_tokens=5)
    assert e.value.transport_retries == 2 and e.value.usage is None
