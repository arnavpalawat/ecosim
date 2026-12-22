"""The one-command compare end to end: the real browser, session loop, logger, edit guard, baseline reuse and scorer,
with a scripted model (no model calls, no Modal). One defect edit (``hide-price``) and the noise check, on 8 shoppers.
The report's numbers are checked against a hand count made straight from the session files."""
from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

import pytest

pytestmark = [pytest.mark.slow, pytest.mark.filterwarnings("ignore:crowd .*in-flight:RuntimeWarning")]

pytest.importorskip("playwright")
from ecosim_fakes import FakeLLM, act, shopper  # noqa: E402  (tests/helpers, put on sys.path by tests/conftest.py)

from ecosim.evaluation import compare as C  # noqa: E402
from ecosim.simulation.episode_logger import read_jsonl, validate_record  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "stores" / "tamsin-hollow"
EDIT = STORE / "edits" / "hide-price.edit.js"
PRICE = re.compile(r"reviews\) \$\d")      # the price next to the rating, under the product title


def script(pg, n):
    """The scripted shopper buys (home, collection, product, options, add to cart, cart, checkout) unless the product
    page shows no price: then it leaves at once, before choosing any option."""
    if pg.path.startswith("/products/") and not PRICE.search(pg.text) and pg.find("link", "View cart")[0] is None:
        return act(type="leave")
    return shopper(pg)


def hand(recs):
    """persona id -> (first_step, add_to_cart, exposed) read from raw records."""
    return {r["persona"]["persona_id"]: (int(bool(r["outcome"]["first_step"])), int(bool(r["outcome"]["add_to_cart"])),
                                         r["first_exposure_step"] is not None) for r in recs}


def test_one_defect_edit_and_the_noise_check_end_to_end(tmp_path):
    cfg = C.CompareConfig(store=str(STORE), edits=(str(EDIT),), out_dir=str(tmp_path / "cmp"), max_usd=1.0, pairs=8,
                          seed=3, noise_check=True, noise_pairs=4, concurrency=4, model="fake-model",
                          pilot_pairs_max=4, n_boot=200, dev=True, rung0_path=str(tmp_path / "none.json"))
    llm = FakeLLM(script)
    meter = C.run_meter(cfg, ledger=tmp_path / "ledger.jsonl")
    logs = []

    def backend():
        return C.LiveBackend(cfg, meter=meter, llm=llm, endpoint=lambda: ["fake-model"],
                             freeze=lambda dev: {"state": "dev", "why": "test"}, allow_dirty=True)

    out = asyncio.run(C.run_compare(cfg, backend(), meter=meter, log=logs.append))
    assert out.status == "complete", out.message
    assert [c["check"] for c in out.checks] == ["local store", "store", "prompt", "resume", "edit hide-price",
                                                "budget", "endpoint"] and all(c["ok"] for c in out.checks)
    assert "passes the edit guard and changes" in out.checks[4]["detail"] and "Plan (what is still to run" in logs[0]

    d = Path(cfg.out_dir)
    files = {f: list(read_jsonl(d / f"{f}.jsonl")) for f in ("baseline", "edit-hide-price", "noise-check")}
    assert all(validate_record(r) == [] for rs in files.values() for r in rs)
    assert [len(files[f]) for f in files] == [8, 8, 4]
    order = json.loads((d / "baseline.jsonl.meta.json").read_text())["persona_ids"]
    assert order == [f"s3-p{i:05d}" for i in range(8)]                    # sampled reproducibly from --seed
    assert {r["persona"]["goal"] for r in files["baseline"]} <= {
        g["goal"] for g in json.loads((STORE / "goals.json").read_text())}

    # ---- the hand count, from the session files alone
    a, b, nz = hand(files["baseline"]), hand(files["edit-hide-price"]), hand(files["noise-check"])
    assert sorted(a) == sorted(b) == sorted(order) and sorted(nz) == sorted(order[:4])
    n = len(order)
    fa, fb = sum(a[p][0] for p in order), sum(b[p][0] for p in order)
    ca, cb = sum(a[p][1] for p in order), sum(b[p][1] for p in order)
    exposed = sum(1 for p in order if b[p][2])
    assert (fa, fb, ca, cb, exposed) == (8, 0, 8, 0, 8)                   # everyone bought on A, everyone left on B
    # every edited session is a fork of its baseline session at the step the hidden price came into view
    for r in files["edit-hide-price"]:
        assert r["page_version"] == "B" and r["edit"] == "hide-price" and r["forked_from"]["step"] == r["first_exposure_step"]
        assert r["outcome"]["end"] == "leave"

    j = json.loads((d / "report.json").read_text())
    md = (d / "report.md").read_text()
    e = j["edits"]["hide-price"]
    fs, atc = e["first_step"], e["add_to_cart"]
    assert (fs["n"], fs["rate_a"], fs["rate_b"], fs["diff"]) == (n, fa / n, fb / n, (fb - fa) / n)
    assert (atc["n"], atc["rate_a"], atc["rate_b"], atc["diff"]) == (n, ca / n, cb / n, (cb - ca) / n)
    assert (fs["n01"], fs["n10"]) == (sum(1 for p in order if (a[p][0], b[p][0]) == (0, 1)),
                                      sum(1 for p in order if (a[p][0], b[p][0]) == (1, 0)))
    assert fs["p_two_sided"] == pytest.approx(2 * 0.5 ** 8)               # exact McNemar: 8 discordant, all one way
    assert e["exposure"]["b_exposed"] == exposed and e["exposure"]["b_never_exposed"] == n - exposed
    assert e["exposed_only"]["n"] == exposed and e["exposed_only"]["diff"] == (fb - fa) / n
    assert e["verdict"]["key"] == "less" and e["verdict"]["text"] == C.verdict_text("less")
    assert f"**{C.verdict_text('less')}**" in md and "-100.0 points" in md
    # the pilot (4 pairs) asked for more pairs than the 8-shopper crowd has: complete, and labelled underpowered
    assert e["sample"]["n_pairs"] == 8 and e["sample"]["capped_by_pairs"] is True and "underpowered" in md

    nc = j["noise_check"]
    same = sum(1 for p in order[:4] if a[p][0] == nz[p][0])
    assert nc["state"] == "done" and nc["first_step"]["n"] == 4 and same == 4     # the scripted model never varies
    assert nc["first_step"]["diff"] == 0 and nc["first_step"]["discordance"] == 0 and nc["differs"] is False
    assert {r["seed"] for r in files["noise-check"]}.isdisjoint({r["seed"] for r in files["baseline"]})
    assert C.NOISE_EXPLAIN in md and "Against the noise check" in md

    assert j["funnel"]["A"]["sessions"] == 8 and j["funnel"]["B:hide-price"]["first_step_rate"] == 0
    assert sum(r["left_here"] for r in j["sections"]["B:hide-price"]) == 8        # where the shoppers left
    assert C.LABEL in md and C.NOT_SHOWN in md and C.RUNG0_MISSING in md and C.DEV_LABEL in md
    assert j["provenance"]["edits"]["hide-price"].startswith("sha256:") and j["provenance"]["store"] == "tamsin-hollow"

    # cost: GPU time went through the meter to the adhoc allocation, and the spend files add up to the ledger
    spent = meter.spent(C.ADHOC)
    assert 0 < spent < cfg.max_usd and j["cost"]["gpu_usd_total"] == pytest.approx(spent, rel=0.02)
    assert meter.spent() == pytest.approx(spent)                          # nothing charged to a pre-registered allocation

    # ---- a second run: nothing is redrawn and no model call is made
    calls, before = len(llm.calls), {f: (d / f"{f}.jsonl").read_bytes() for f in files}
    again = asyncio.run(C.run_compare(cfg, backend(), meter=meter, log=lambda s: None))
    assert again.status == "complete" and [r.status for r in again.stages] == ["cached"] * 3
    assert len(llm.calls) == calls and before == {f: (d / f"{f}.jsonl").read_bytes() for f in files}
    assert len([x for x in C.read_run_log(d) if x["event"] == "start"]) == 2


def test_a_real_edit_that_fails_the_guard_or_shows_nothing_is_refused(tmp_path):
    hidden = tmp_path / "hidden.edit.js"
    hidden.write_text('/* ecosim-edit\n{"name": "hidden-note", "kind": "candidate", "pages": ["/products/*.html"]}\n*/\n'
                      'var d = document.createElement("div"); d.style.display = "none";\n'
                      'd.textContent = "Best value in the store"; document.body.appendChild(d);\n')
    for edit, words in ((hidden, "edit guard"),
                        (STORE / "edits" / "rename-classes.edit.js", "does not change anything the page reader sees")):
        cfg = C.CompareConfig(store=str(STORE), edits=(str(edit),), out_dir=str(tmp_path / edit.stem), max_usd=1.0,
                              pairs=4, model="fake-model", dev=True)
        llm = FakeLLM(script)
        be = C.LiveBackend(cfg, llm=llm, endpoint=lambda: ["fake-model"],
                           freeze=lambda dev: {"state": "dev", "why": "test"}, allow_dirty=True)
        out = asyncio.run(C.run_compare(cfg, be, log=lambda s: None))
        assert out.status == "refused" and words in out.message, out.message
        assert llm.calls == [] and not (Path(cfg.out_dir) / "baseline.jsonl").exists()
