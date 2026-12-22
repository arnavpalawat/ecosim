"""Test 2 runner end to end on the real browser, session loop and logger, with a scripted fake LLM (no model calls).

A tiny configuration: 12 baseline personas, 4a re-runs of 4 and 8, 6-pair pilots, and two edits: the mechanical
``remove-add-to-cart`` and the no-op ``rename-classes`` (reader output unchanged: nobody is exposed).
"""
from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path

import pytest

pytestmark = [pytest.mark.slow, pytest.mark.filterwarnings("ignore:crowd .*in-flight:RuntimeWarning")]

pytest.importorskip("playwright")
from ecosim.evaluation import scorer, test2  # noqa: E402
from ecosim.simulation.episode_logger import read_jsonl, validate_record  # noqa: E402
from ecosim.world.store import load_store  # noqa: E402
from tests.policy.test_llm_policy import FakeLLM, act, shopper  # noqa: E402


# the runner checks that the prompt commit is the current commit (orchestrator.check_prompt_commit)
PC = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True,
                    cwd=Path(__file__).resolve().parent).stdout.strip()


def script(pg, n):
    """The scripted shopper; with no Add to cart button on the product page (the mechanical edit) it gives up."""
    if pg.path.startswith("/products/") and pg.find("select", "Material")[1] == "Canvas" \
            and pg.find("select", "Size")[1] == "12 x 16 in" and pg.find("button", "Add to cart")[0] is None \
            and pg.find("link", "View cart")[0] is None:
        return act(type="leave")
    return shopper(pg)


def test_tiny_run_end_to_end(tmp_path):
    store = load_store(test2.STORE_SLUG)
    cfg = test2.Test2Config(model="fake-model", prompt_commit=PC, out_dir=str(tmp_path / "t2"), n_baseline=12,
                            determinism_pairs=4, null_pairs=8, mechanical_pairs=6, pilot_pairs=6, concurrency=4,
                            n_boot=100, edits=("remove-add-to-cart", "rename-classes"))
    llm = FakeLLM(script)
    backend = test2.LiveBackend(store, llm, model="fake-model", prompt_commit=PC, concurrency=4)
    # the freeze check reads docs/frozen_prompt.json from the repo; this test must not depend on whether one exists
    backend.prompt_freeze = lambda dev=False: {"state": "frozen", "commit": PC, "content_hash": "test"}
    out = asyncio.run(test2.run_test2(cfg, backend, log=lambda s: None))
    # 12 baseline personas cannot supply the 100-pair minimum of a neutral edit: that stage is INCOMPLETE (A6: a stage
    # is complete only at its requested count), everything before it finished and was scored
    assert out.status == "incomplete" and "ran out after 12 of 100 pairs" in out.message, out.message
    d = Path(cfg.out_dir)
    assert (d / "edit-remove-add-to-cart.done.json").exists() and not (d / "edit-rename-classes.done.json").exists()
    assert (d / "edit-rename-classes.incomplete.json").exists()
    for f in ("baseline", "determinism", "null-symmetry", "edit-remove-add-to-cart", "edit-rename-classes"):
        recs = list(read_jsonl(d / f"{f}.jsonl"))
        assert recs and all(validate_record(r) == [] for r in recs), f
    assert len(list(read_jsonl(d / "baseline.jsonl"))) == 12
    assert len(list(read_jsonl(d / "edit-remove-add-to-cart.jsonl"))) == 6

    md = (d / "report.md").read_text()
    assert scorer.MOCK_LABEL in md and PC in md and "fake-model" in md
    assert "pass (pipeline check: zero discordant pairs" in md                  # 4a: the scripted model never varies
    assert "Not run" in md and "vague-cta" in md                                  # edits outside this tiny run
    j = json.loads((d / "report.json").read_text())
    assert j["status"] == "incomplete" and j["provenance"]["page_hashes_seen"]["A"]
    assert j["scorer"]["results"]["mechanical"]["outcome"] == "add_to_cart"          # A6

    # the no-op edit: nobody is exposed, so every B session is the baseline session relabelled: a pipeline check
    rn = list(read_jsonl(d / "edit-rename-classes.jsonl"))
    assert rn and all(r["first_exposure_step"] is None and r["usage"]["calls"] == 0 for r in rn)
    recs = list(read_jsonl(d / "baseline.jsonl")) + rn
    ss = scorer.SampleSize("invariance", 6, 0.0, 1, 1, 1, 300, len(rn), None, False)
    r = scorer.invariance_test(recs, "rename-classes", {"crowd_id": test2.BASELINE_CROWD, "page_version": "A"},
                               {"crowd_id": test2.BASELINE_CROWD, "page_version": "B"}, sample_size=ss, n_boot=100)
    assert r.pipeline_check and r.classification == "pass" and "pipeline check" in r.verdict

    # a second run retries only the unfinished stage; nobody is exposed, so it makes no model call
    before = len(llm.calls)
    again = asyncio.run(test2.run_test2(cfg, backend, log=lambda s: None))
    assert again.status == "incomplete" and len(llm.calls) == before
