"""tools/freeze_prompt.py against a temporary git repo (GIT_* scrubbed, as tests/test_ctx.py does)."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from freeze_fixture import build_tree

TOOL = Path(__file__).resolve().parents[2] / "tools" / "freeze_prompt.py"
ENV = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
ENV.update(GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@e.com", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@e.com",
           GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull)


def git(cwd, *a):
    return subprocess.run(["git", *a], cwd=cwd, env=ENV, capture_output=True, text=True, check=True).stdout


def tool(repo, *a):
    return subprocess.run([sys.executable, str(TOOL), "--root", str(repo), *a], cwd=repo, env=ENV,
                          capture_output=True, text=True)


def load_tool():
    spec = importlib.util.spec_from_file_location("fp", TOOL)
    fp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fp)
    return fp


@pytest.fixture
def repo(tmp_path):
    build_tree(load_tool(), tmp_path)
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "init")
    return tmp_path


def test_freeze_then_verify_passes(repo):
    r = tool(repo, "freeze", "--model-setting", 'qwen3-8b={"chat_template_kwargs":{"enable_thinking":false}}')
    assert r.returncode == 0, r.stderr
    rec = json.loads((repo / "docs/frozen_prompt.json").read_text())
    assert rec["commit"] == git(repo, "rev-parse", "HEAD").strip()
    assert rec["settings"]["ecosim/evaluation/opera_replay.py::MAX_TOKENS"] == 700
    assert rec["settings"]["model_settings"]["qwen3-8b"]["chat_template_kwargs"]["enable_thinking"] is False
    assert "PREREGISTRATION.md section 9" in r.stdout and rec["commit"][:12] in r.stdout
    git(repo, "add", "-A"); git(repo, "commit", "-qm", "freeze")  # committing the record is not drift
    assert tool(repo, "verify").returncode == 0


def test_edit_prompt_file_fails_verify_and_names_it(repo):
    assert tool(repo, "freeze").returncode == 0
    (repo / "ecosim/cognition/prompts.py").write_text("changed\n")
    r = tool(repo, "verify")
    assert r.returncode == 1 and "ecosim/cognition/prompts.py" in r.stderr


def test_changed_setting_and_symbol_fail_but_scorer_edit_does_not(repo):
    assert tool(repo, "freeze").returncode == 0
    rp = repo / "ecosim/evaluation/opera_replay.py"
    rp.write_text(rp.read_text().replace("'scoring'", "'scoring v2'"))
    assert tool(repo, "verify").returncode == 0
    rp.write_text(rp.read_text().replace("MAX_TOKENS = 700", "MAX_TOKENS = 500"))
    r = tool(repo, "verify")
    assert r.returncode == 1 and "MAX_TOKENS" in r.stderr
    rp.write_text(rp.read_text().replace("MAX_TOKENS = 500", "MAX_TOKENS = 700"))
    assert tool(repo, "verify").returncode == 0
    rp.write_text(rp.read_text().replace('return "call_step"', 'return "call_step v2"'))
    r = tool(repo, "verify")
    assert r.returncode == 1 and "opera_replay.py::call_step: changed" in r.stderr and "prepare_step" not in r.stderr


def test_every_name_the_tool_lists_exists_in_this_repo():
    # A renamed or moved function must fail here, in the lane that renames it, not at freeze time.
    fp = load_tool()
    c = fp.compute(TOOL.parents[1])
    assert set(c["symbols"]) == {f"{rel}::{s}" for rel, names in fp.SYMBOLS.items() for s in names}
    assert set(c["settings"]) == {f"{rel}::{n}" for rel, names in fp.CONSTANTS.items() for n in names} | {"model_settings"}
    assert set(fp.FILES) <= set(c["files"]) and len(c["files"]) > len(fp.FILES)      # the prior tables are found
    assert c["settings"]["ecosim/evaluation/opera_replay.py::PROMPT_VARIANT"] == "control"


@pytest.mark.parametrize("rel, old, new, named", [
    ("ecosim/evaluation/opera_replay.py", "def _prompt_history(", "def _history_lines(", "symbol _prompt_history not found"),
    ("ecosim/infrastructure/llm_client.py", "def complete(", "def send(", "symbol Client.complete not found"),
    ("ecosim/evaluation/opera_replay.py", "PROMPT_VARIANT =", "VARIANT =", "constant PROMPT_VARIANT not found or not a literal"),
    ("ecosim/evaluation/opera_replay.py", "MAX_TOKENS = 700", "MAX_TOKENS = limit()", "constant MAX_TOKENS not found or not a literal")])
def test_a_listed_name_that_is_gone_is_an_error_at_freeze_and_drift_at_verify(repo, rel, old, new, named):
    assert tool(repo, "freeze").returncode == 0
    git(repo, "add", "-A"); git(repo, "commit", "-qm", "freeze")
    f = repo / rel
    assert old in f.read_text()
    f.write_text(f.read_text().replace(old, new))
    r = tool(repo, "verify")
    assert r.returncode == 1 and named in r.stderr
    assert load_tool().verify(repo) == [f"{rel}: {named}"]
    git(repo, "add", "-A"); git(repo, "commit", "-qm", "rename")
    (repo / "docs/frozen_prompt.json").unlink()
    git(repo, "add", "-A"); git(repo, "commit", "-qm", "drop the record")
    r = tool(repo, "freeze")
    assert r.returncode == 2 and named in r.stderr and not (repo / "docs/frozen_prompt.json").exists()


def test_a_missing_listed_file_is_an_error_not_a_skip(repo):
    assert tool(repo, "freeze").returncode == 0
    (repo / "ecosim/world/transitions.py").unlink()
    r = tool(repo, "verify")
    assert r.returncode == 1 and "missing prompt file: ecosim/world/transitions.py" in r.stderr


def test_a_name_added_to_the_lists_after_the_freeze_is_drift(repo):
    # An old record cannot vouch for something it never hashed: the tree must be frozen again.
    assert tool(repo, "freeze").returncode == 0
    path = repo / "docs/frozen_prompt.json"
    rec = json.loads(path.read_text())
    del rec["symbols"]["ecosim/world/transitions.py::can_go_back"]
    del rec["settings"]["ecosim/evaluation/opera_replay.py::PROMPT_VARIANT"]
    path.write_text(json.dumps(rec))
    assert load_tool().verify(repo) == ["symbol ecosim/world/transitions.py::can_go_back: added",
                                        "setting ecosim/evaluation/opera_replay.py::PROMPT_VARIANT: added"]


def test_verify_returns_the_drift_list_and_raises_without_a_readable_record(repo):
    fp = load_tool()
    with pytest.raises(fp.FreezeError, match="not found"):
        fp.verify(repo)
    assert tool(repo, "freeze").returncode == 0
    assert fp.verify(repo) == []
    (repo / "ecosim/cognition/prompts.py").write_text("changed\n")
    b = repo / "ecosim/simulation/baseline.py"
    b.write_text(b.read_text().replace('("max_tokens", "temperature")', '("max_tokens",)'))
    assert fp.verify(repo) == ["file ecosim/cognition/prompts.py: changed",
                               "setting ecosim/simulation/baseline.py::SESSION_KEYS: changed"]
    for bad in ("{not json", "[]", '{"commit": "abc"}'):
        (repo / "docs/frozen_prompt.json").write_text(bad)
        with pytest.raises(fp.FreezeError):
            fp.verify(repo)
        assert tool(repo, "verify").returncode == 1


def test_an_assignment_can_be_hashed_as_a_symbol(tmp_path):
    fp = load_tool()
    (tmp_path / "m.py").write_text("_TYPES = {'a': dict}\nX: int = 3\nclass C:\n    K = (1, 2)\n")
    h = fp._symbol_hash(tmp_path, "m.py", "_TYPES")
    assert fp._symbol_hash(tmp_path, "m.py", "X") and fp._symbol_hash(tmp_path, "m.py", "C.K")
    (tmp_path / "m.py").write_text("_TYPES = {'a': list}\nX: int = 3\n")
    assert fp._symbol_hash(tmp_path, "m.py", "_TYPES") != h
    with pytest.raises(fp.FreezeError, match="symbol C.K not found"):
        fp._symbol_hash(tmp_path, "m.py", "C.K")


def test_dirty_tree_refuses_freeze(repo):
    (repo / "stores/tamsin-hollow/goals.json").write_text("edited\n")
    r = tool(repo, "freeze")
    assert r.returncode == 1 and "stores/tamsin-hollow/goals.json" in r.stderr
    assert not (repo / "docs/frozen_prompt.json").exists()


def test_untracked_prior_table_refuses_and_verify_without_record_fails(repo):
    (repo / "ecosim/profile/priors/b.json").write_text("{}")
    assert tool(repo, "freeze").returncode == 1
    git(repo, "add", "-A"); git(repo, "commit", "-qm", "b")
    assert tool(repo, "verify").returncode == 1  # no record yet
