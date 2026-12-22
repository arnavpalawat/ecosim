"""Quick tests for ecosim_simulate.py's guards (no browser, no model calls)."""
import ecosim_simulate as sim


def _env(monkeypatch, tmp_path):
    monkeypatch.setenv("ECOSIM_LLM_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("ECOSIM_LLM_MODEL", "m")
    monkeypatch.setenv("ECOSIM_SPEND_LEDGER", str(tmp_path / "ledger.jsonl"))
    monkeypatch.setattr(sim, "_git_short", lambda: "abc1234")


def test_refuses_to_append_to_an_existing_output_without_resume(tmp_path, monkeypatch, capsys):
    _env(monkeypatch, tmp_path)
    out = tmp_path / "o.jsonl"
    out.write_text('{"session_id": "x"}\n')
    rc = sim.main(["--store", "tamsin-hollow", "--n", "1", "--out", str(out), "--allow-dirty"])
    text = capsys.readouterr().out
    assert rc == 2 and "SMOKE TEST" in text and "refusing to append" in text
    assert out.read_text() == '{"session_id": "x"}\n'


def test_a_prompt_commit_that_is_not_head_is_refused_unless_allowed(tmp_path, monkeypatch):
    import pytest
    _env(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="prompt_commit"):
        sim.main(["--store", "tamsin-hollow", "--n", "1", "--out", str(tmp_path / "new.jsonl")])


def test_goals_come_from_the_store_or_an_override_or_the_default(tmp_path, capsys):
    from types import SimpleNamespace
    from ecosim.world.store import load_store
    store = load_store("tamsin-hollow")
    assert len(sim._load_goals(store, None)) == 10
    f = tmp_path / "mine.json"
    f.write_text('[{"goal": "a rug", "weight": 2}]')
    assert sim._load_goals(store, str(f)) == [{"goal": "a rug", "weight": 2}]
    assert sim._load_goals(SimpleNamespace(root=tmp_path / "none", slug="x"), None) is None
    assert "default goals" in capsys.readouterr().out
