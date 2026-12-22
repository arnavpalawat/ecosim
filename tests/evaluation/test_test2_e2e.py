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
                            n_boot=100, edits=("remove-add-to-cart", "rename-classes"), dev=True)
    llm = FakeLLM(script)
    backend = test2.LiveBackend(store, llm, model="fake-model", prompt_commit=PC, concurrency=4)
    # the freeze check reads docs/frozen_prompt.json from the repo; this test must not depend on whether one exists
    backend.prompt_freeze = lambda dev=False: {"state": "frozen", "commit": PC, "content_hash": "test"}
    # sizes this small are refused by the real backend, before anything is written, unless the run is a dev run
    import dataclasses
    with pytest.raises(test2.Test2Error, match=r"mechanical_pairs=6 \(minimum 100\)"):
        asyncio.run(test2.run_test2(dataclasses.replace(cfg, dev=False), backend, log=lambda s: None))
    assert not llm.calls and not (Path(cfg.out_dir) / "run_log.jsonl").exists()
    out = asyncio.run(test2.run_test2(cfg, backend, log=lambda s: None))
    # a dev run's minimums scale with its sizes: the mechanical check needs its 6 pairs and the neutral edit's pilot
    # minimum is 6 (cap 18), so both stages finish and are scored (they used to finish and be scored "incomplete")
    assert out.status == "complete", out.message
    d = Path(cfg.out_dir)
    assert (d / "edit-remove-add-to-cart.done.json").exists() and (d / "edit-rename-classes.done.json").exists()
    assert not list(d.glob("*.incomplete.json"))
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
    assert j["status"] == "complete" and j["provenance"]["page_hashes_seen"]["A"]
    mech = j["scorer"]["results"]["mechanical"]
    assert mech["outcome"] == "add_to_cart" and mech["required_n"] == 6 and not mech["incomplete"]     # A6; scaled
    assert "REDUCED SIZES" in md and "`mechanical_pairs` 6 (registered 100)" in md and "incomplete (6 of 100" not in md
    # the exposure table is truthful for the relabel-only edit: every session a copy, no model call
    x = j["exposure"]["rename-classes"]
    assert x["sessions"] == x["never_exposed"] == 6 and x["forked"] == 0 and x["calls"] == 0
    assert x["baseline_error_steps"] == 0 and x["baseline_errors"] == 0
    assert j["exposure"]["remove-add-to-cart"]["forked"] > 0 and j["exposure"]["remove-add-to-cart"]["calls"] > 0

    # the no-op edit: nobody is exposed, so every B session is the baseline session relabelled: a pipeline check
    rn = list(read_jsonl(d / "edit-rename-classes.jsonl"))
    assert rn and all(r["first_exposure_step"] is None and r["usage"]["calls"] == 0 for r in rn)
    recs = list(read_jsonl(d / "baseline.jsonl")) + rn
    ss = scorer.SampleSize("invariance", 6, 0.0, 1, 1, 1, 300, len(rn), None, False)
    r = scorer.invariance_test(recs, "rename-classes", {"crowd_id": test2.BASELINE_CROWD, "page_version": "A"},
                               {"crowd_id": test2.BASELINE_CROWD, "page_version": "B"}, sample_size=ss, n_boot=100)
    assert r.pipeline_check and r.classification == "pass" and "pipeline check" in r.verdict

    # a second run finds everything finished and makes no model call; it still writes the report
    before = len(llm.calls)
    (d / "report.md").unlink()
    again = asyncio.run(test2.run_test2(cfg, backend, log=lambda s: None, only=["4c"]))
    assert again.status == "complete" and len(llm.calls) == before and (d / "report.md").exists()
