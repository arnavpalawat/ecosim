"""Parsing and verdict logic of scripts/verify_thinking_off.py against canned responses (no server)."""
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("verify_thinking_off", Path(__file__).resolve().parents[2] / "scripts" / "verify_thinking_off.py")
v = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v)


def reply(content, prompt, completion=12, **msg):
    return {"choices": [{"message": {"content": content, **msg}}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": completion}}


OK = '{"answer": "no", "confidence": 80}'


def test_thinking_off_reply_passes():
    off, on = v.analyze(reply(OK, 60)), v.analyze(reply(OK, 55))
    default = v.analyze(reply(OK, 60))
    assert v.judge(default, off, on) == (True, [])


def test_think_text_and_reasoning_field_are_detected():
    a = v.analyze(reply("<think>hmm</think>" + OK, 55, 900))
    assert a["has_think_text"] and not a["valid_json"] and a["completion_tokens"] == 900
    b = v.analyze(reply(OK, 55, reasoning="let me think"))
    assert b["has_reasoning_field"]
    c = v.analyze(reply(OK, 55, reasoning_content="old name"))
    assert c["has_reasoning_field"]


def test_default_that_is_thinking_on_fails():
    on = v.analyze(reply(OK, 55)); off = v.analyze(reply(OK, 60))
    ok, why = v.judge(v.analyze(reply(OK, 55)), off, on)
    assert not ok and any("not thinking-off" in w for w in why)


def test_template_not_switching_fails():
    same = v.analyze(reply(OK, 60))
    ok, why = v.judge(same, same, same)
    assert not ok and any("did not switch" in w for w in why)


def test_reasoning_in_default_fails_and_missing_usage_fails():
    on, off = v.analyze(reply(OK, 55)), v.analyze(reply(OK, 60))
    ok, why = v.judge(v.analyze(reply(OK, 60, reasoning="x")), off, on)
    assert not ok and any("reasoning" in w for w in why)
    ok, why = v.judge(v.analyze({"choices": [{"message": {"content": OK}}]}), off, on)
    assert not ok
