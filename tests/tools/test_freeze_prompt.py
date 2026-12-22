"""tools/freeze_prompt.py against a temporary git repo (GIT_* scrubbed, as tests/test_ctx.py does)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[2] / "tools" / "freeze_prompt.py"
ENV = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
ENV.update(GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@e.com", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@e.com",
           GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull)


def git(cwd, *a):
    return subprocess.run(["git", *a], cwd=cwd, env=ENV, capture_output=True, text=True, check=True).stdout


def tool(repo, *a):
    return subprocess.run([sys.executable, str(TOOL), "--root", str(repo), *a], cwd=repo, env=ENV,
                          capture_output=True, text=True)


@pytest.fixture
def repo(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("fp", TOOL)
    fp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fp)
    for rel in fp.FILES + ["ecosim/profile/priors/a.json"]:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"# {rel}\n")
    consts = {"ecosim/evaluation/opera_replay.py": "SAMPLE_SEED = 20261222\nMAX_TOKENS = 700\nDECODE_SEED = SAMPLE_SEED\n"
              "def prepare_step(x):\n    return 1\ndef _prompt_history(x):\n    return 2\ndef call_step(x):\n    return 3\n"
              "def score(x):\n    return 'scoring'\n",
              "ecosim/profile/opera_adapter.py": "CAP_TOKENS = 8000\n",
              "ecosim/simulation/baseline.py": '_DEFAULT_SESSION = {"max_tokens": 700, "temperature": 0.7}\n',
              "ecosim/infrastructure/llm_client.py": "class Client:\n    def complete(self):\n        return 1\n    def other(self):\n        return 2\n"}
    for rel, text in consts.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    (tmp_path / "docs").mkdir()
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
    rp.write_text(rp.read_text().replace("MAX_TOKENS = 500", "MAX_TOKENS = 700").replace("return 3", "return 4"))
    r = tool(repo, "verify")
    assert r.returncode == 1 and "call_step" in r.stderr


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
