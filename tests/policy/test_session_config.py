"""Quick tests (no browser) for the session loop's pure parts: stable_hash and SessionConfig (micro-phase 2.5)."""
import dataclasses
import subprocess
from pathlib import Path
import sys

import pytest

from ecosim.policy.llm_policy import SessionConfig, stable_hash


def test_stable_hash_is_deterministic_and_in_range():
    assert stable_hash(1, 2) == stable_hash(1, 2)
    for parts in [(0, 0), (123456, 19), ("a", 1), (None,), ()]:
        assert 0 <= stable_hash(*parts) < 2 ** 31


def test_stable_hash_distinguishes_inputs():
    assert stable_hash(1, 2) != stable_hash(2, 1)
    assert stable_hash(1, "2") != stable_hash("1", 2)
    assert len({stable_hash(7, i) for i in range(200)}) == 200  # per-step seeds don't collide in a session


def test_stable_hash_known_values_do_not_move():
    # Pinned: changing the hash silently changes every seeded session. If this fails on purpose, say so in the commit.
    assert stable_hash(0, 0) == 1212944758
    assert stable_hash("tamsin-hollow", 3, 0) == 226984303


def test_stable_hash_ignores_pythonhashseed():
    code = "from ecosim.policy.llm_policy import stable_hash; print(stable_hash('tamsin-hollow', 3, 0), stable_hash(5, 6))"
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                           env={"PYTHONHASHSEED": seed, "PATH": ""},
                           cwd=Path(__file__).resolve().parents[2]).stdout for seed in ("1", "2", "random")}
    assert len(outs) == 1


def test_session_config_defaults_and_frozen():
    cfg = SessionConfig(store=None, crowd_id="c", page_version="A", edit=None, changed=None, seed=1, model="m",
                        prompt_commit="abc")
    assert (cfg.entry_path, cfg.variant, cfg.max_steps, cfg.max_tokens, cfg.temperature, cfg.allocation) == (
        "/index.html", "full", 20, 700, 0.7, "test2")
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.seed = 2
