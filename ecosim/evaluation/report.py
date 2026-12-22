"""The rung-0 go/no-go report (micro-phase 4.5). Spec, fixed wording and the decision table: docs/report.md.

Reads what the scorers wrote and nothing else: Test 1's ``report.json`` (``opera_replay.score_replay``), Test 2's
``report.json`` (``test2.write_report``: scorer verdicts, ``go_no_go``, provenance, the run log), the checker's
report(s) (``checker.agreement_report``) and the spend ledger. It computes no statistic. It applies the pre-registered
rules to the scorers' own verdicts, and it refuses (``ReportRefused``, nothing written) when the inputs contradict
each other.

    build_report(...)     -> dict   the JSON twin: verdicts, deviations, cost, the selected decision-table row
    render_markdown(rep)  -> str    the page
    write_report(rep, out_md)       results/rung0-report.md and .json

Every sentence about what a result shows is a constant in this file, written before any result existed. No OPeRA
user or session id, page content or product name is read into the report: fields are copied by name (a whitelist),
never passed through.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from ecosim.evaluation.scorer import KNOWN_LIMITS, MOCK_LABEL
from ecosim.infrastructure.spend import ALLOCATIONS, Meter

REPO = Path(__file__).resolve().parents[2]

MET, NOT_MET, NOT_RUN = "MET", "NOT MET", "NOT RUN"
GO, NO_GO, INCOMPLETE = "GO", "NO-GO", "INCOMPLETE"

# ------------------------------------------------------------------------------------------------ pre-registered
HARD_CAP_USD = 20.00            # section 0
ALLOCATION_NAMES = {"test1-dev": "Test 1: prompt development on tuning users",
                    "test1-runs": "Test 1: test runs (2 models + persona ablation)",
                    "test2": "Test 2: all crowds",
                    "reserve": "Reserve: smoke tests, cold starts, re-runs after infrastructure failures"}
TEST1_MODELS = 2                # section 3: a fixed list of two models
TEST1_TEST_USERS = 44           # A1
TEST1_ALPHA, TEST1_MARGIN, TEST1_LEVEL = 0.05, 0.03, 0.975      # section 3 rules 1 and 3, A3
BASELINE_SESSIONS = 500         # section 4: one baseline crowd
AMENDMENTS_EXPECTED = 6         # A1-A6 exist today; fewer parsed means the file or the parser is wrong

# ------------------------------------------------------------------------------------------------ fixed wording
# Verbatim from docs/PREREGISTRATION.md (a test checks each against the file). Written before any result.
LABEL_OPERA = "OPeRA, 51 Amazon shoppers, research data; step-level prediction under true history"
LABEL_MOCK = MOCK_LABEL
SECTION_6 = (
    'Every number derived from OPeRA: **"OPeRA, 51 Amazon shoppers, research data; step-level prediction under true '
    'history"**. No model trained on OPeRA ships.',
    'Mock-store numbers: **"mock store, simulated shoppers, no human data"**.',
)
A1_USERS = ("the files contain **54** unique users (the card says 51). The split stays random with seed `20261222`: "
            "**10 tuning users and the remaining 44 test users**.")
SECTION_1_Q1 = ("This is **step-level next-action prediction under true history**. It is not evidence that "
                "free-running simulated sessions are realistic.")
SECTION_1_NEITHER = "Neither test shows the simulator predicts **real** A/B outcomes. That needs Phase 7 (§8)."
SECTION_4_HUMAN = "The human makes the go/no-go call with the report."
SECTION_4D = ("**Test 2 does not validate that personas matter.** Only Test 1's persona check (§3 rule 5) speaks to "
              "that.")
SECTION_5 = ("About 10% of sessions are re-run on the checker model (gate G5). Agreement is reported on step type and "
             "session outcome. Descriptive only. **It can't override the go/no-go.**")
SECTION_7 = KNOWN_LIMITS
SECTION_8 = ("That the simulator predicts **real** A/B outcomes on real stores. That needs real visitors and real A/B "
             "tests (Phase 7), with their own pre-registration.")
# Verbatim from docs/plan.md, "What not to claim, at any phase".
PLAN_NOT_TO_CLAIM = (
    "Mock-store results show the simulator is **sensible**, not that it is **realistic**.",
    "OPeRA results show how well we imitate **51 Amazon shoppers**, not Whop or any other store's buyers.",
    "Nothing before 7.3 shows the simulator predicts **real A/B outcomes**.",
)
# This report's own fixed sentences (docs/report.md).
NOT_REAL_CUSTOMERS = (
    "Neither Test 1 nor Test 2 shows that this tool predicts real customers' preferences. Test 1 scores single "
    "next-step predictions against recorded sessions of Amazon shoppers. Test 2 has no human data at all. Neither "
    "compares a simulated A/B verdict with a real one.")
SHOWS = {
    "test1": ("Test 1 shows", "How often the model names the type of a recorded shopper's next action when it is "
              "given that shopper's survey persona, their true earlier actions and the true page, compared with "
              "trivial baselines, and which candidate model does that at the lowest measured cost."),
    "test1_not": ("Test 1 does not show", "That sessions the simulator runs on its own look like real sessions, that "
                  "the result holds outside Amazon or outside these shoppers, or anything about A/B outcomes."),
    "test2": ("Test 2 shows", "Whether the simulated crowd on one mock store agrees with itself when nothing changes, "
              "moves in the expected direction when a defect is planted, and stays put under edits that keep the "
              "meaning."),
    "test2_not": ("Test 2 does not show", "That the crowd behaves like real shoppers, that the sizes of its effects "
                  "are right, or that its verdict on any real edit would match real visitors. No human data is used."),
    "checker": ("The checker shows", "How often a stronger model picks the same action, or reaches the same ending, "
                "as the crowd model on a sample of the logged sessions."),
    "checker_not": ("The checker does not show", "That either model is right. Two models can share a bias. It changes "
                    "no verdict in this report."),
}
OVERALL_TEXT = {
    GO: "GO: every pre-registered criterion is met (Test 2 go criteria 1 to 5; Test 1 rules 1 and 4). This is the "
        "criteria's result, not the decision.",
    NO_GO: "NO-GO: at least one pre-registered criterion is not met.",
    INCOMPLETE: "INCOMPLETE: this report cannot give a go. A missing, incomplete, development-labelled or re-drawn "
                "stage is never a go, whatever the criteria that did run say.",
}
A1_NOTE = ("Section 6 and section 7 are reproduced as written (51 shoppers, 41 test users). Amendment A1 corrected "
           "the counts after the download:")
RULE_5_NOTE = ("Rule 5 is reported, not gated on: when it is NOT MET the pre-registration says to report that "
               "personas didn't help on OPeRA, not to stop.")

# ------------------------------------------------------------------------------------------------ decision table
# docs/report.md holds the same rows (a test checks). First matching row wins; the generator only selects.
DECISION_TABLE = (
    ("N0", "The overall line is INCOMPLETE",
     "Finish or re-run exactly what \"Why incomplete\" lists, then generate this report again. A re-drawn stage "
     "needs its cause fixed and recorded first. No go/no-go decision, no Phase 6 and no Phase 7 from this report."),
    ("S0", "Test 1 rule 1 is NOT MET (no usable model) and Test 2 was not run",
     "Stop and report (pre-registration section 3 rule 1). Test 2 does not run on a model that is not usable. No "
     "Phase 7. Phase 6 (LoRA) may be considered: it needs the human's decision, gate G4 and a new amendment first "
     "(docs/training.md section 4)."),
    ("S1", "Test 1 rule 1 is NOT MET and at least one Test 2 go criterion is NOT MET; or Test 2 criteria are NOT MET "
           "in more than one group (plumbing: 1 or 2; behaviour: 3 or 4; endings: 5)",
     "Stop and reconsider the design (reader, model, or whether a text-based shopper is the right tool) before "
     "spending on real people. No Phase 7."),
    ("S2", "Test 1 rule 1 is NOT MET and Test 2 meets all five go criteria",
     "Rung 3a only (retrospective A/B prediction, no paid traffic), with small k. Phase 6 (LoRA) may be considered: "
     "it needs the human's decision, gate G4 and a new amendment first. No Rung 3b."),
    ("F1", "Test 2 criterion 1 (4a null symmetry) or 2 (mechanical check) is NOT MET",
     "Fix the simulator first (infrastructure: the plumbing or the model backend is unreliable), then re-run Phase 4 "
     "under a new amendment. No A/B result is interpreted. No Phase 7."),
    ("F2", "Test 2 criterion 3 (behavioural defects) or 4 (invariance) is NOT MET",
     "Fix the simulator first (prompt, reader, persona mix), write a new pre-registration, re-run Test 2. No Phase 7."),
    ("F3", "Test 2 criterion 5 (step-cap warning) is NOT MET and nothing else is",
     "Fix first, or explain the warning to the human: criterion 5 allows that, and the explanation is recorded as a "
     "decision before going on. Until then no Phase 7: Rung 2 would fail by construction."),
    ("G1", "The overall line is GO",
     "The human makes the go/no-go call. On go: start Phase 7 with the smallest first step (Rung 2 on one real page, "
     "aggregates only, under its own pre-registration) and look for Rung 3a pairs in parallel. Phase 6 is not called "
     "for by this result."),
)
ADDENDA = {
    "other_eligible": "Pre-registration section 3 rule 4: the picked model failed Test 2's go criteria and Test 1 "
                      "left another eligible model, so the next cheapest eligible model goes through Test 2. Section "
                      "0 budgeted Test 2 once, so that needs the human and an amendment before it runs.",
    "persona_not_kept": "Pre-registration section 3 rule 5: report that personas didn't help on OPeRA.",
    "over_cap": "Spending is over a pre-registered cap (see Cost). Report it to the human before any further run.",
}


class ReportRefused(ValueError):
    """The inputs contradict each other or the pre-registration; no report is written."""


# ------------------------------------------------------------------------------------------------ small helpers

def _pct(x: Any, nd: int = 1) -> str:
    return "n/a" if not isinstance(x, (int, float)) or x != x else f"{100 * x:.{nd}f}%"


def _pts(x: Any) -> str:
    return "n/a" if not isinstance(x, (int, float)) or x != x else f"{100 * x:+.1f} points"


def _ci(ci: Any) -> str:
    if not ci or len(ci) != 2 or any(not isinstance(v, (int, float)) or v != v for v in ci):
        return "interval n/a"
    return f"[{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]"


def _p(x: Any) -> str:
    return "n/a" if not isinstance(x, (int, float)) or x != x else f"{x:.4f}"


def _usd(x: Any, nd: int = 4) -> str:
    return "n/a" if not isinstance(x, (int, float)) or x != x else f"${x:.{nd}f}"


def _num(x: Any) -> Optional[float]:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and x == x else None


def _hex(s: Any) -> str:
    s = str(s or "").strip().lower()
    return s if re.fullmatch(r"[0-9a-f]{7,40}", s) else ""


def same_commit(a: Any, b: Any) -> bool:
    """Two git hashes name the same commit if one is a prefix of the other (7 to 40 hex digits each)."""
    a, b = _hex(a), _hex(b)
    return bool(a and b) and (a.startswith(b) or b.startswith(a))


def load_json(path) -> Optional[dict]:
    """The file's JSON object, or None when the path is not given or does not exist (that input is 'not run')."""
    if not path or not Path(path).is_file():
        return None
    obj = json.loads(Path(path).read_text())
    if not isinstance(obj, dict):
        raise ReportRefused(f"{Path(path).name} is not a JSON object")
    return obj


def _sha256(path) -> Optional[str]:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if path and Path(path).is_file() else None


def _shown_path(path) -> Optional[str]:
    """A path as printed: relative to the repo when inside it, else the file name (no home directory in a report)."""
    if not path:
        return None
    p = Path(path).resolve()
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return p.name


def _git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
                              cwd=REPO).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _line(id_: str, name: str, state: str, number: str, *, gating: bool, by_stop: bool = False,
          incomplete: bool = False, label: str = "") -> dict:
    return {"id": id_, "name": name, "state": state, "number": number, "gating": gating,
            "not_run_by_preregistered_stop": by_stop, "incomplete": incomplete, "label": label}


# ------------------------------------------------------------------------------------------------ amendments

_AMENDMENT = re.compile(r"^### (A\d+) \((\d{4}-\d{2}-\d{2})\): (.+?)\s*$", re.M)


def parse_amendments(prereg_text: str) -> list[dict]:
    """Every amendment heading in section 9, one line each: {"id", "date", "title"}. Refuses a gap in the numbering
    or fewer than the six that exist today, so an amendment cannot go missing from the report."""
    out = [{"id": m.group(1), "date": m.group(2), "title": m.group(3)} for m in _AMENDMENT.finditer(prereg_text)]
    ids = [a["id"] for a in out]
    if ids != [f"A{i}" for i in range(1, len(ids) + 1)] or len(ids) < AMENDMENTS_EXPECTED:
        raise ReportRefused(f"the pre-registration's amendment headings parse as {ids or 'none'}; expected A1 to "
                            f"A{AMENDMENTS_EXPECTED} or more, in order")
    return out


# ------------------------------------------------------------------------------------------------ the ledger

def read_ledger(path) -> Optional[dict]:
    """Spend per allocation from the ledger file, read-only (no lock file, nothing written). None when there is no
    ledger. The sums are ``spend.Meter``'s own rule (``Meter._totals``): spent = charges, reserved = open holds."""
    if not path or not Path(path).is_file():
        return None
    rows = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue                    # a torn last line, as Meter._rows treats it
    tot = Meter._totals(rows)
    out = {"allocations": {}, "unknown_allocations": {}, "rows": len(rows)}
    for a, cap in ALLOCATIONS.items():
        t = tot.get(a, {"spent": 0.0, "reserved": 0.0})
        out["allocations"][a] = {"name": ALLOCATION_NAMES.get(a, a), "cap": cap, "spent": t["spent"],
                                 "reserved": t["reserved"], "remaining": cap - t["spent"] - t["reserved"],
                                 "over": t["spent"] > cap + 1e-9}
    for a, t in tot.items():
        if a not in ALLOCATIONS:
            out["unknown_allocations"][str(a)] = {"spent": t["spent"], "reserved": t["reserved"]}
    spent = sum(t["spent"] for t in tot.values())
    out.update(total_spent=spent, total_reserved=sum(t["reserved"] for t in tot.values()), hard_cap=HARD_CAP_USD,
               over_hard_cap=spent > HARD_CAP_USD + 1e-9)
    return out


# ------------------------------------------------------------------------------------------------ Test 1

def _test1(t1: Optional[dict], sidecars: dict, expected_users: int) -> dict:
    """Test 1's decision rules as lines, from ``score_replay``'s output. Rules 1 and 4 gate; 2 and 3 are the steps
    that lead to the pick; 5 is reported (RULE_5_NOTE)."""
    names = ("Rule 1 usable: a model beats both B1 and B3 on macro recall (Holm, alpha 0.05)",
             "Rule 2 best: the usable model with the highest macro recall",
             "Rule 3 eligible: non-inferior to best (one-sided lower bound of model minus best above -3 points)",
             "Rule 4 pick: the cheapest eligible model by measured $/step",
             "Rule 5 persona check: the picked model beats B4 (the same model with no persona)")
    gating = (True, False, False, True, False)
    out: dict[str, Any] = {"present": t1 is not None, "lines": [], "incomplete": [], "flags": [], "pick": None,
                           "prompt_commit": None, "models": [], "usable": [], "eligible": [], "best": None,
                           "persona_kept": None, "cost": {}}
    if t1 is None:
        out["lines"] = [_line(f"T1.{i + 1}", n, NOT_RUN, "no Test 1 report", gating=g, incomplete=True,
                              label=LABEL_OPERA) for i, (n, g) in enumerate(zip(names, gating))]
        out["incomplete"].append("Test 1 has no report (results/test1/report.json)")
        return out
    if not str(t1.get("label", "")).startswith("OPeRA,"):
        raise ReportRefused("the Test 1 input does not carry the OPeRA label: it is not a Test 1 score file")
    d = t1.get("decision") or {}
    P = t1.get("predictors") or {}
    models = [str(m) for m in t1.get("models") or []]
    out["models"] = models
    for k, want in (("alpha", TEST1_ALPHA), ("margin", TEST1_MARGIN), ("level", TEST1_LEVEL)):
        if k in d and abs(float(d[k]) - want) > 1e-12:
            raise ReportRefused(f"Test 1 was scored with {k} = {d[k]}; the pre-registered value is {want}")
    commits = [c for c in (t1.get("prompt_commits") or []) if c]
    if len(commits) > 1:
        raise ReportRefused(f"Test 1's models ran under {len(commits)} different prompt commits")
    out["prompt_commit"] = commits[0] if commits else None
    inc = out["incomplete"]
    if not commits:
        inc.append("Test 1's report names no prompt commit")
    if "dev" not in t1:
        inc.append("Test 1's report has no `dev` field, so it cannot be told from a development run")
    elif t1["dev"]:
        inc.append("Test 1's report is labelled a development run (dev)")
    if len(models) != TEST1_MODELS:
        inc.append(f"Test 1 scored {len(models)} model(s); the pre-registered comparison has {TEST1_MODELS}")
    if t1.get("n_users") != expected_users:
        inc.append(f"Test 1 scored {t1.get('n_users')} users; the pre-registered test set is {expected_users} (A1)")
    if t1.get("dropped_unaligned"):
        inc.append(f"Test 1 dropped {t1['dropped_unaligned']} steps a predictor lacked: a run is not complete (A6)")
    for m in models:
        sc = sidecars.get(m) or {}
        if sc.get("dev"):
            inc.append(f"Test 1's run of {m} is labelled a development run in its sidecar")
        if sc.get("stopped"):
            inc.append(f"Test 1's run of {m} was stopped before the end, by its sidecar")

    def mr(m):
        p = P.get(m) or {}
        return f"{m} macro recall {_pct(p.get('macro_recall'))} {_ci(p.get('macro_recall_ci95'))}"

    # reported per model (A6), and the cost columns
    for m in models:
        p, sc = P.get(m) or {}, sidecars.get(m) or {}
        out["cost"][m] = {"gpu_usd_per_step": _num(p.get("gpu_usd_per_step")),
                          "gpu_usd_per_step_all_in": _num(p.get("gpu_usd_per_step_all_in")),
                          "token_usd_per_step": _num(p.get("usd_per_step")),
                          "seconds_per_step": _num(p.get("seconds_per_step")),
                          "mean_in_flight": _num(p.get("mean_in_flight"))}
        runs = sc.get("runs")
        restarts = (len(runs) - 1) if isinstance(runs, list) and runs else None
        out["flags"].append(
            f"{m}: invalid output {_pct(p.get('invalid_rate'))}, transport failed "
            f"{_pct(p.get('transport_failed_rate'))}, re-sent after a transport error "
            f"{_pct(p.get('transport_retried_rate'))}, pages cut by the token cap {_pct(p.get('truncated_share'))}, "
            + (f"restarts {restarts}" if restarts is not None else "restarts not available (no run sidecar given)"))
    merged = [c for c, m in (t1.get("mapping") or {}).items() if m != c]
    if merged:
        out["flags"].append("classes merged into `other` (fewer than 20 true steps): " + ", ".join(merged))
    out["n_users"], out["n_steps"] = t1.get("n_users"), t1.get("n_steps")

    L = out["lines"]
    stop = False
    tests = d.get("usable_tests")
    usable = [str(m) for m in d.get("usable") or []]
    out["usable"] = usable
    if tests is None:
        L.append(_line("T1.1", names[0], NOT_RUN, str(d.get("result") or "the decision rule was not applied"),
                       gating=True, incomplete=True, label=LABEL_OPERA))
        inc.append("Test 1's decision rule was not applied")
    else:
        parts = []
        for m in models:
            vs = "; ".join(f"vs {t['vs']} {_pts(t.get('estimate'))}, p = {_p(t.get('p'))}, Holm "
                           f"{'rejects' if t.get('holm_reject') else 'does not reject'}"
                           for t in tests if t.get("model") == m)
            parts.append(f"{mr(m)}; {vs}; {'usable' if m in usable else 'not usable'}")
        L.append(_line("T1.1", names[0], MET if usable else NOT_MET, ". ".join(parts), gating=True, label=LABEL_OPERA))
        stop = not usable
    why_stop = "the rule stops at rule 1: no model is usable"
    best = d.get("best")
    out["best"] = best
    if tests is None or stop:
        for i in (1, 2, 3, 4):
            L.append(_line(f"T1.{i + 1}", names[i], NOT_RUN, why_stop if stop else "rule 1 was not applied",
                           gating=gating[i], by_stop=stop, incomplete=not stop, label=LABEL_OPERA))
        return out
    L.append(_line("T1.2", names[1], MET if best else NOT_RUN, mr(best) if best else "no best model reported",
                   gating=False, incomplete=not best, label=LABEL_OPERA))
    ni = d.get("noninferiority") or {}
    eligible = [str(m) for m in d.get("eligible") or []]
    out["eligible"] = eligible
    parts = [f"{m}: " + ("best, always eligible" if m == best else
                         f"lower bound of (model - best) {_pts(v.get('lower_bound'))}, estimate "
                         f"{_pts(v.get('estimate'))}, {'eligible' if v.get('noninferior') else 'not eligible'}")
             for m, v in ni.items()]
    L.append(_line("T1.3", names[2], MET if eligible else NOT_RUN, "; ".join(parts) or "not reported",
                   gating=False, incomplete=not eligible, label=LABEL_OPERA))
    pick = d.get("pick")
    out["pick"] = pick
    costs = d.get("usd_per_step") or {}
    cost_s = ", ".join(f"{m} {_usd(costs.get(m), 5)} per step" for m in eligible)
    if pick:
        L.append(_line("T1.4", names[3], MET, f"pick {pick}; measured GPU cost: {cost_s}", gating=True,
                       label=LABEL_OPERA))
    else:
        why = "; ".join(f"{m}: {p}" for m, p in (d.get("cost_problems") or {}).items()) or "no pick reported"
        L.append(_line("T1.4", names[3], NOT_RUN, f"rule 4 was not applied: {why}", gating=True, incomplete=True,
                       label=LABEL_OPERA))
        inc.append(f"Test 1 rule 4 was not applied ({why})")
    pc = d.get("persona_check")
    if pick and isinstance(pc, dict) and "keep_persona" in pc:
        kept = bool(pc["keep_persona"])
        out["persona_kept"] = kept
        L.append(_line("T1.5", names[4], MET if kept else NOT_MET,
                       f"{pick} minus B4 on macro recall: {_pts(pc.get('estimate'))}, permutation p = {_p(pc.get('p'))} "
                       f"(alpha 0.05): {'the persona is kept' if kept else 'personas did not help on OPeRA'}",
                       gating=False, label=LABEL_OPERA))
    else:
        why = d.get("persona_check_refused") or ("no pick" if not pick else "B4 (the pick with no persona) has not "
                                                 "been run and scored")
        L.append(_line("T1.5", names[4], NOT_RUN, f"not applied: {why}", gating=False, incomplete=True,
                       label=LABEL_OPERA))
        if pick:
            inc.append(f"Test 1 rule 5 (persona check) was not applied ({why})")
    return out


# ------------------------------------------------------------------------------------------------ Test 2

def _comp(d: Optional[dict]) -> str:
    """'missing', 'incomplete' (too few pairs, or unusable under A4: never interpreted) or 'ok'."""
    if not d:
        return "missing"
    if d.get("incomplete") or (d.get("pairing") or {}).get("unusable") \
            or d.get("classification") in ("incomplete", "unusable"):
        return "incomplete"
    return "ok"


def _effect(d: dict) -> str:
    e = d.get("effect") or {}
    return f"B minus A {_pts(e.get('diff'))} {_ci(e.get('ci'))}"


def _test2(t2: Optional[dict]) -> dict:
    """Test 2's five go criteria as lines, from ``go_no_go``'s own verdicts, plus everything that makes the run
    incomplete (the status, incomplete or missing stages, re-drawn stages, development labels)."""
    names = {1: "Go criterion 1: 4a passes (null symmetry, with the determinism check complete)",
             2: "Go criterion 2: the mechanical check passes",
             3: "Go criterion 3: at least 2 of 3 behavioural defects pass, and hide-price is one of them",
             4: "Go criterion 4: at least 2 of 3 invariance edits pass, and none fails",
             5: "Go criterion 5: the step-cap warning does not trigger, or it is explained to the human"}
    out: dict[str, Any] = {"present": t2 is not None, "lines": [], "incomplete": [], "flags": [], "model": None,
                           "prompt_commit": None, "commit": None, "invocations": [], "redrawn": [], "dev_runs": [],
                           "stopped_4a": False, "cost": {}}
    inc = out["incomplete"]
    if t2 is None:
        out["lines"] = [_line(f"T2.{k}", n, NOT_RUN, "no Test 2 report", gating=True, incomplete=True,
                              label=LABEL_MOCK) for k, n in names.items()]
        inc.append("Test 2 has no report (results/test2/report.json)")
        return out
    if t2.get("label") != MOCK_LABEL:
        raise ReportRefused("the Test 2 input does not carry the mock-store label: it is not a Test 2 report")
    prov = t2.get("provenance") or {}
    out.update(model=prov.get("model"), prompt_commit=prov.get("prompt_commit"), commit=prov.get("commit"))
    sc = t2.get("scorer")
    if prov.get("records_match_config") is False:
        raise ReportRefused("Test 2's session records name a different model or prompt commit than the run was "
                            "configured with")
    if sc:
        ms, pcs = sc.get("models") or [], sc.get("prompt_commits") or []
        if len(ms) > 1 or len(pcs) > 1:
            raise ReportRefused(f"Test 2's sessions used {len(ms)} models and {len(pcs)} prompt commits; every "
                                "comparison must share one of each")
        if ms and ms[0] != str(prov.get("model")):
            raise ReportRefused("Test 2's session records name a different model than its provenance")
        if pcs and not same_commit(pcs[0], prov.get("prompt_commit")):
            raise ReportRefused("Test 2's session records name a different prompt commit than its provenance")
    R = (sc or {}).get("results") or {}
    go = R.get("go") or {}
    crit = {c.get("number"): c for c in go.get("criteria") or []}
    dev_stages = [str(s) for s in (t2.get("dev_stages") or prov.get("dev_stages") or [])]
    is_dev = bool(t2.get("dev") or prov.get("dev") or dev_stages)
    # a dev report's overall line is forced to "not met" by its writer, whatever the criteria say: not a contradiction
    if sc and (sorted(crit) != [1, 2, 3, 4, 5] or (not is_dev and bool(go.get("all_pass"))
                                                   != all(c.get("passed") for c in crit.values()))):
        raise ReportRefused("Test 2's go/no-go block does not hold exactly criteria 1 to 5, or its overall line "
                            "contradicts them")
    aa, det, me, en = R.get("aa"), R.get("determinism"), R.get("mechanical"), R.get("endings")
    df, iv = (R.get("defects") or {}).get("results"), (R.get("invariance") or {}).get("results")
    comps = {1: [_comp(aa), _comp(det)], 2: [_comp(me)],
             3: [_comp(r) for r in df.values()] if df else ["missing"],
             4: [_comp(r) for r in iv.values()] if iv else ["missing"],
             5: ["ok" if en and en.get("sessions") else "missing"]}
    numbers = {1: "", 2: "", 3: "", 4: "", 5: ""}
    if aa:
        numbers[1] = (f"first-step rate, re-run minus baseline: {_effect(aa)[10:]}; exact binomial p = "
                      f"{_p(aa.get('p_value'))} (pass needs 0.05 or more); {aa.get('n')} of {aa.get('requested')} "
                      f"pairs scored (at least {aa.get('required')} needed); {aa.get('n01')} moved only on the "
                      f"re-run, {aa.get('n10')} only on the baseline; scorer: {aa.get('verdict')}")
        if det:
            numbers[1] += (f". Determinism: {_pct(det.get('sequence_rate'))} of {det.get('n')} same-seed pairs "
                           f"differ in their action sequence; scorer: {det.get('verdict')}")
    if me:
        numbers[2] = (f"add-to-cart rate, {_effect(me)}; one-sided exact McNemar p = {_p(me.get('p_value'))} at "
                      f"alpha 0.05; n = {me.get('n')} pairs")
    if df:
        numbers[3] = ". ".join(
            f"{e}: first-step rate, {_effect(r)}; one-sided p = {_p(r.get('p_value'))}, Holm level "
            f"{'not tested' if r.get('threshold') is None else format(r['threshold'], '.4f')}; n = {r.get('n')}; "
            f"{'pass' if r.get('passed') else 'no pass'}" for e, r in df.items())
    if iv:
        numbers[4] = ". ".join(
            f"{e}: first-step rate, {_effect(r)}; margin +/-5 points; two-sided p = {_p(r.get('p_two_sided'))}; "
            f"n = {r.get('n')}; {r.get('classification')}" for e, r in iv.items())
    if en and en.get("sessions"):
        cap = ((en.get("shares") or {}).get("step_cap") or {})
        numbers[5] = (f"{_pct(en.get('step_cap_share'))} of {en.get('sessions')} baseline sessions hit the step cap "
                      f"{_ci(cap.get('ci'))} (limit: more than 20%)")
    states = {}
    for k in (1, 2, 3, 4, 5):
        c = crit.get(k)
        if c is None or "missing" in comps[k]:
            if c and c.get("passed"):
                raise ReportRefused(f"Test 2's go criterion {k} is marked passed but its result is missing")
            states[k] = (NOT_RUN, "not run")
        elif "incomplete" in comps[k]:
            states[k] = (NOT_RUN, "incomplete or unusable, so not interpreted")
        else:
            states[k] = (MET if c.get("passed") else NOT_MET, "")
    status = t2.get("status")
    stopped = status == "stopped_4a" and states[1][0] == NOT_MET
    out["stopped_4a"] = stopped
    for k in (1, 2, 3, 4, 5):
        st, why = states[k]
        by_stop = stopped and k in (2, 3, 4) and st == NOT_RUN
        num = "; ".join(x for x in (numbers[k], why, f"scorer: {crit[k].get('reason')}" if k in crit else "") if x)
        if by_stop:
            num = "not run: 4a did not pass, so Phase 4 stopped there (pre-registration section 4a)"
        out["lines"].append(_line(f"T2.{k}", names[k], st, num or "not run", gating=True, by_stop=by_stop,
                                  incomplete=st == NOT_RUN and not by_stop, label=LABEL_MOCK))
        if st == NOT_RUN and not by_stop:
            inc.append(f"Test 2 go criterion {k} is {why or 'not run'}")
    if status != "complete" and not stopped:
        inc.append(f"Test 2's run status is `{status}`, not `complete`")
    for st, v in (t2.get("incomplete_stages") or {}).items():
        inc.append(f"Test 2 stage `{st}` is incomplete ({(v or {}).get('why') or 'no reason recorded'})")
    out["redrawn"] = [{"stage": x.get("stage"), "time": x.get("time"), "records_before": x.get("records_before"),
                       "records_after": x.get("records_after")} for x in t2.get("redrawn_stages") or []]
    for x in out["redrawn"]:
        inc.append(f"Test 2 stage `{x['stage']}` was deleted and drawn again ({x['time']})")
    # development labels (test2.py: a run without a frozen prompt): on the report, on a stage marker, on an invocation
    stages = t2.get("stages") or {}
    marked = [st for st, v in list(stages.items()) + list((t2.get("incomplete_stages") or {}).items())
              if isinstance(v, dict) and v.get("dev")]
    for st in sorted(set(dev_stages) | set(marked)):
        out["dev_runs"].append(f"stage `{st}` ran in a development run (no frozen prompt)")
    if is_dev and not out["dev_runs"]:
        out["dev_runs"].append("the report is labelled dev")
    ends = {e.get("invocation"): e for e in t2.get("invocations") or [] if e.get("event") == "end"}
    commits = set()
    for e in t2.get("invocations") or []:
        if e.get("event") != "start":
            continue
        a = e.get("args") or {}
        end = ends.get(e.get("invocation")) or {}
        dev = bool(e.get("dev") or a.get("dev"))
        commits.add(str(e.get("commit"))[:10])
        out["invocations"].append({
            "invocation": e.get("invocation"), "time": e.get("time"), "stages": a.get("only"),
            "model": a.get("model"), "prompt_commit": a.get("prompt_commit"), "concurrency": a.get("concurrency"),
            "n_baseline": a.get("n_baseline"), "commit": str(e.get("commit"))[:10],
            "dirty_code": bool(e.get("dirty_code")), "dev": dev,
            "status": end.get("status") or "no end logged (killed or crashed)"})
        if dev:
            out["dev_runs"].append(f"invocation {e.get('invocation')} is labelled dev")
        if a.get("n_baseline") not in (None, BASELINE_SESSIONS):
            out["flags"].append(f"invocation {e.get('invocation')} ran with a baseline of {a.get('n_baseline')} "
                                f"personas; the pre-registered crowd is {BASELINE_SESSIONS} (a scope cut needs an "
                                "amendment)")
        if isinstance(a.get("concurrency"), int) and a["concurrency"] < 16:
            out["flags"].append(f"invocation {e.get('invocation')} ran with concurrency {a['concurrency']}, below "
                                "the 16 calls in flight A2 requires")
        if e.get("dirty_code"):
            out["flags"].append(f"invocation {e.get('invocation')} ran with uncommitted code changes")
    for x in out["dev_runs"]:
        inc.append(f"Test 2: {x}")
    if not out["invocations"]:
        out["flags"].append("Test 2's run log lists no invocation")
    if len(commits) > 1:
        out["flags"].append(f"Test 2's invocations ran under {len(commits)} different code commits: "
                            + ", ".join(sorted(commits)))
    if prov.get("dirty"):
        out["flags"].append("Test 2's report was written from a tree with uncommitted code changes")
    if prov.get("goals_sha256") != prov.get("goals_sha256_in_baseline_meta"):
        out["flags"].append("the goals file's hash differs from the one stored with the baseline")
    for x in (sc or {}).get("not_run") or []:
        if not stopped:
            out["flags"].append(f"scorer, not run: {x}")
    for fam, rs in (("defect", df or {}), ("invariance edit", iv or {})):
        for e, r in rs.items():
            pr = r.get("pairing") or {}
            bits = [w for w, on in (("underpowered (the pair cap bound the sample size)", r.get("underpowered")),
                                    ("pipeline check (zero discordant pairs)", r.get("pipeline_check")),
                                    ("low exposure (mostly unchanged sessions)", r.get("low_exposure")),
                                    ("unusable (more than 5% of sessions errored)", pr.get("unusable")),
                                    ("incomplete", r.get("incomplete")),
                                    ("the rate moved the wrong way", "WRONG way" in str(r.get("verdict"))),
                                    (f"{pr.get('excluded_error_pairs')} pairs dropped for errors",
                                     pr.get("excluded_error_pairs")),
                                    (f"{(pr.get('unpaired_a') or 0) + (pr.get('unpaired_b') or 0)} unpaired sessions",
                                     (pr.get("unpaired_a") or 0) + (pr.get("unpaired_b") or 0))) if on]
            if bits:
                out["flags"].append(f"scorer, {fam} {e}: " + "; ".join(bits))
    if en and en.get("warning"):
        out["flags"].append("scorer: the step-cap warning is raised")
    # cost inputs
    base = stages.get("baseline") or {}
    fa = ((sc or {}).get("funnels") or {}).get("A") or {}
    per_pair = {}
    for st, v in stages.items():
        if st.startswith("edit:") and isinstance(v, dict) and _num(v.get("gpu_usd")) is not None and v.get("sessions"):
            per_pair[st[5:]] = v["gpu_usd"] / v["sessions"]
    out["cost"] = {"usd_per_session": _num(base.get("usd_per_session")), "mean_steps": _num(fa.get("mean_steps")),
                   "baseline_sessions": base.get("sessions"), "edit_usd_per_pair": per_pair,
                   "stage_gpu_usd": {st: _num(v.get("gpu_usd")) for st, v in stages.items() if isinstance(v, dict)}}
    return out


# ------------------------------------------------------------------------------------------------ checker

def _checker(reports: list[dict]) -> dict:
    out: dict[str, Any] = {"present": bool(reports), "runs": [], "incomplete": [], "flags": []}
    if not reports:
        out["incomplete"].append("the checker tier has no report (pre-registration section 5: about 10% of sessions "
                                 "are re-run on the checker model)")
        return out
    for r in reports:
        sm, c = r.get("sample") or {}, r.get("cost") or {}
        st, oc = (r.get("steps") or {}).get("all"), (r.get("outcomes") or {}).get("all")
        run = {"checker_model": r.get("checker_model"), "crowd_model": r.get("crowd_model"),
               "mode": sm.get("mode"), "fraction": sm.get("frac"), "population": sm.get("population"),
               "sampled": sm.get("sampled"), "stopped": r.get("stopped"), "failed_sessions": len(r.get("failed") or []),
               "usd": _num(c.get("usd")), "usd_per_step": _num(c.get("usd_per_step")),
               "checked_steps": c.get("checked_steps"), "steps": None, "outcomes": None}
        if st:
            run["steps"] = {"sessions": st.get("sessions"), "steps": st.get("steps"),
                            "type_agreement": _num((st.get("type_agreement") or {}).get("rate")),
                            "type_agreement_ci": (st.get("type_agreement") or {}).get("ci95"),
                            "exact_agreement": _num((st.get("exact_agreement") or {}).get("rate")),
                            "exact_agreement_ci": (st.get("exact_agreement") or {}).get("ci95"),
                            "replay_mismatches": len(st.get("replay_mismatches") or [])}
        if oc:
            run["outcomes"] = {"sessions": oc.get("sessions"),
                               **{k: _num((oc.get(k) or {}).get("rate")) for k in ("end", "first_step", "add_to_cart",
                                                                                   "all_three")},
                               **{k + "_ci": (oc.get(k) or {}).get("ci95") for k in ("end", "first_step",
                                                                                     "add_to_cart", "all_three")}}
        out["runs"].append(run)
        if r.get("stopped"):
            out["incomplete"].append(f"the checker run ({sm.get('mode') or 'mode n/a'}) was stopped by "
                                     f"{r['stopped']}")
        if run["failed_sessions"]:
            out["flags"].append(f"checker: {run['failed_sessions']} sampled sessions raised and were not checked")
        if run["steps"] and run["steps"]["replay_mismatches"]:
            out["flags"].append(f"checker: {run['steps']['replay_mismatches']} sessions left the logged path on replay")
    return out


# ------------------------------------------------------------------------------------------------ consistency

def _check_consistency(t1: dict, t2: dict, sidecars: dict, frozen: Optional[dict]) -> list[str]:
    """The refusal conditions that need two inputs. Returns notes for what could not be checked."""
    notes = []
    c1, c2 = t1.get("prompt_commit"), t2.get("prompt_commit")
    if frozen is not None:
        fc = frozen.get("commit")
        if not _hex(fc):
            raise ReportRefused("docs/frozen_prompt.json names no commit")
        for which, c in (("Test 1", c1), ("Test 2", c2)):
            if c and not same_commit(c, fc):
                raise ReportRefused(f"{which} ran under prompt commit {str(c)[:10]}, not the frozen prompt "
                                    f"{str(fc)[:10]} (docs/frozen_prompt.json)")
    if not (t1["present"] and t2["present"]):
        notes.append("Test 1 and Test 2 were not both present, so their model and prompt commit were not compared")
        return notes
    pick = t1.get("pick")
    if c1 and c2 and not same_commit(c1, c2):
        raise ReportRefused(f"Test 1's models ran under prompt commit {str(c1)[:10]} and Test 2's sessions under "
                            f"{str(c2)[:10]}: the two tests did not use the same prompt")
    if not pick:
        notes.append("Test 1 made no pick, so Test 2's model could not be compared with it"
                     + ("; Test 2 was run although Test 1's rule stopped at rule 1" if not t1.get("usable")
                        and t1["lines"] and t1["lines"][0]["state"] == NOT_MET else ""))
        return notes
    model = str(t2.get("model"))
    served = [str(s) for s in ((sidecars.get(pick) or {}).get("served_models") or [])]
    if model != pick and model not in served:
        raise ReportRefused(
            f"Test 2 ran on model {model!r}, which is not Test 1's pick {pick!r}"
            + (f" (the pick's run sidecar lists served model(s) {served})" if served else
               " (the two names differ and no run sidecar for the pick was given to show they are the same served "
               "model: pass the directory holding <pick>-full.meta.json)"))
    return notes


# ------------------------------------------------------------------------------------------------ the verdict

def select_row(overall: str, t1: dict, t2: dict) -> str:
    """The decision-table row (docs/report.md). Pure: reads the overall line and the criteria states."""
    if overall == INCOMPLETE:
        return "N0"
    if overall == GO:
        return "G1"
    s2 = {int(l["id"][3:]): l["state"] for l in t2["lines"]}
    rule1 = t1["lines"][0]["state"] if t1["lines"] else NOT_RUN
    plumbing = NOT_MET in (s2.get(1), s2.get(2))
    behaviour = NOT_MET in (s2.get(3), s2.get(4))
    endings = s2.get(5) == NOT_MET
    if rule1 == NOT_MET:
        if not t2["present"]:
            return "S0"
        return "S1" if (plumbing or behaviour or endings) else "S2"
    if plumbing + behaviour + endings >= 2:
        return "S1"
    return "F1" if plumbing else "F2" if behaviour else "F3"


def _cost(t1: dict, t2: dict, ck: dict, ledger: Optional[dict]) -> dict:
    c2 = t2.get("cost") or {}
    per_step = None
    if c2.get("usd_per_session") and c2.get("mean_steps"):
        per_step = c2["usd_per_session"] / c2["mean_steps"]
    proj = None
    pp = [v for v in (c2.get("edit_usd_per_pair") or {}).values() if v is not None]
    if c2.get("usd_per_session") is not None and pp:
        a = BASELINE_SESSIONS * c2["usd_per_session"]
        proj = {"pairs": BASELINE_SESSIONS, "a_side_usd": a, "b_side_usd_low": BASELINE_SESSIONS * min(pp),
                "b_side_usd_high": BASELINE_SESSIONS * max(pp), "total_low": a + BASELINE_SESSIONS * min(pp),
                "total_high": a + BASELINE_SESSIONS * max(pp), "edits_measured": len(pp)}
    return {"ledger": ledger, "test1_per_step": t1.get("cost") or {},
            "test2": {"model": t2.get("model"), "usd_per_session": c2.get("usd_per_session"),
                      "mean_steps": c2.get("mean_steps"), "usd_per_step": per_step,
                      "stage_gpu_usd": c2.get("stage_gpu_usd") or {}},
            "checker": [{"checker_model": r["checker_model"], "mode": r["mode"], "usd": r["usd"],
                         "usd_per_step": r["usd_per_step"], "checked_steps": r["checked_steps"]} for r in ck["runs"]],
            "one_ab_comparison": proj}


def build_report(*, test1_path=None, test2_path=None, checker_paths=(), ledger_path=None, prereg_path=None,
                 frozen_prompt_path=None, test1_sidecar_dir=None, expected_test_users: int = TEST1_TEST_USERS,
                 commit: Optional[str] = None, now: Optional[str] = None) -> dict:
    """Read the inputs and return the report as a dict (the JSON twin). Raises ``ReportRefused`` on inconsistent
    inputs. Any of the three result sets may be missing: the overall line is then INCOMPLETE.

    ``test1_sidecar_dir``: where Test 1's local-only run sidecars are (``<model>-full.meta.json``); default, the
    directory of ``test1_path``. They supply the served model id (to match Test 2's model against the pick's label),
    the restart count and the dev / stopped flags. ``expected_test_users`` is A1's 44 (tests pass their own)."""
    prereg_path = Path(prereg_path) if prereg_path else REPO / "docs" / "PREREGISTRATION.md"
    amendments = parse_amendments(prereg_path.read_text())
    raw1, raw2 = load_json(test1_path), load_json(test2_path)
    raw_ck = [r for r in (load_json(p) for p in checker_paths or ()) if r is not None]
    frozen = load_json(frozen_prompt_path)
    sidecars: dict[str, dict] = {}
    sdir = Path(test1_sidecar_dir) if test1_sidecar_dir else (Path(test1_path).parent if test1_path else None)
    if raw1 is not None and sdir is not None:
        for m in raw1.get("models") or []:
            sc = load_json(sdir / f"{m}-full.meta.json")
            if sc is not None:
                sidecars[str(m)] = sc
    t1, t2, ck = _test1(raw1, sidecars, expected_test_users), _test2(raw2), _checker(raw_ck)
    notes = _check_consistency(t1, t2, sidecars, frozen)
    for r in ck["runs"]:
        if t2["present"] and r["crowd_model"] and r["crowd_model"] != t2["model"]:
            ck["flags"].append(f"checker: its crowd model label ({r['crowd_model']}) is not Test 2's model")
    ledger = read_ledger(ledger_path)
    incomplete = t1["incomplete"] + t2["incomplete"] + ck["incomplete"]
    if ledger is None:
        incomplete.append("no spend ledger was found, so cost cannot be reported against the caps")
    rule1_stop = t1["present"] and t1["lines"][0]["state"] == NOT_MET
    if rule1_stop and not t2["present"]:
        # the pre-registered stop: no usable model, so Test 2 (and its checker) do not run
        incomplete = [x for x in incomplete if x not in t2["incomplete"] and x not in ck["incomplete"]]
        for l in t2["lines"]:
            l.update(incomplete=False, not_run_by_preregistered_stop=True,
                     number="not run: Test 1 found no usable model (pre-registration section 3 rule 1)")
    if t2["stopped_4a"]:
        incomplete = [x for x in incomplete if x not in ck["incomplete"] or ck["present"]]
    gating = [l for l in t1["lines"] + t2["lines"] if l["gating"]]
    not_met = [l["id"] for l in gating if l["state"] == NOT_MET]
    if incomplete:
        overall = INCOMPLETE
    elif all(l["state"] == MET for l in gating):
        overall = GO
    else:
        overall = NO_GO
    row = select_row(overall, t1, t2)
    addenda = []
    if overall == NO_GO and t1.get("pick") and len(t1.get("eligible") or []) > 1 \
            and any(l["state"] == NOT_MET for l in t2["lines"]):
        addenda.append("other_eligible")
    if t1.get("persona_kept") is False:
        addenda.append("persona_not_kept")
    if ledger and (ledger["over_hard_cap"] or any(a["over"] for a in ledger["allocations"].values())):
        addenda.append("over_cap")
    table = {r[0]: r for r in DECISION_TABLE}
    return {
        "title": "Rung-0 report: go/no-go on the pre-registered tests",
        "generated": now or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generator_commit": commit or _git_head(),
        "overall": overall, "overall_text": OVERALL_TEXT[overall], "criteria_not_met": not_met,
        "incomplete_reasons": incomplete, "consistency_notes": notes,
        "labels": {"opera": LABEL_OPERA, "mock": LABEL_MOCK},
        "test1": {k: t1.get(k) for k in ("present", "lines", "models", "usable", "best", "eligible", "pick",
                                         "prompt_commit", "persona_kept", "n_users", "n_steps")},
        "test2": {k: t2.get(k) for k in ("present", "lines", "model", "prompt_commit", "commit", "stopped_4a")},
        "checker": {"present": ck["present"], "runs": ck["runs"]},
        "deviations": {"amendments": amendments, "test2_invocations": t2["invocations"],
                       "test2_redrawn_stages": t2["redrawn"], "dev_runs": t2["dev_runs"]
                       + [x for x in t1["incomplete"] if "development run" in x],
                       "flags": {"test1": t1["flags"], "test2": t2["flags"], "checker": ck["flags"]}},
        "cost": _cost(t1, t2, ck, ledger),
        "next": {"row": row, "when": table[row][1], "then": table[row][2],
                 "addenda": [{"id": a, "text": ADDENDA[a]} for a in addenda]},
        "inputs": {"preregistration": {"path": _shown_path(prereg_path), "sha256": _sha256(prereg_path)},
                   "test1": {"path": _shown_path(test1_path), "sha256": _sha256(test1_path)},
                   "test2": {"path": _shown_path(test2_path), "sha256": _sha256(test2_path)},
                   "checker": [{"path": _shown_path(p), "sha256": _sha256(p)} for p in checker_paths or ()
                               if Path(p).is_file()],
                   "ledger": {"path": _shown_path(ledger_path) if ledger else None},
                   "frozen_prompt": ({"commit": frozen.get("commit"), "content_hash": frozen.get("content_hash")}
                                     if frozen else None),
                   "test1_sidecars": sorted(sidecars)},
    }


# ------------------------------------------------------------------------------------------------ markdown

def _table(lines: list[dict]) -> list[str]:
    L = ["| | Criterion | Verdict | Number, interval and the scorer's words |", "|---|---|---|---|"]
    for l in lines:
        gate = "" if l["gating"] else " (reported, not gating)"
        L.append(f"| {l['id']} | {l['name']}{gate} | **{l['state']}** | {str(l['number']).replace('|', '/')} |")
    return L


def render_markdown(rep: dict) -> str:
    t1, t2, ck, dev, cost, nxt = rep["test1"], rep["test2"], rep["checker"], rep["deviations"], rep["cost"], rep["next"]
    lab1, lab2 = f"*{LABEL_OPERA}*", f"*{LABEL_MOCK}*"
    L = [f"# {rep['title']}", "",
         f"Generated {rep['generated']} by `ecosim_report.py` at commit `{rep['generator_commit']}`. The wording of "
         "this page was fixed before any result existed (docs/report.md). It reads the scorers' outputs and computes "
         "no statistic of its own.", "",
         "## 1. Verdict", "", f"**Overall: {rep['overall']}**", "", rep["overall_text"] + " " + SECTION_4_HUMAN, ""]
    if rep["criteria_not_met"]:
        L += ["Criteria NOT MET: " + ", ".join(rep["criteria_not_met"]) + ".", ""]
    if rep["incomplete_reasons"]:
        L += ["### Why incomplete", ""] + [f"- {x}" for x in rep["incomplete_reasons"]] + [""]
    L += ["### Test 1 decision rules (pre-registration section 3, A3 to A6)", "", lab1, "",
          f"Models: {', '.join(t1['models']) or 'n/a'}. Prompt commit: `{t1['prompt_commit'] or 'n/a'}`. "
          f"Users scored: {t1.get('n_users') if t1.get('n_users') is not None else 'n/a'}; steps: "
          f"{t1.get('n_steps') if t1.get('n_steps') is not None else 'n/a'}. Intervals on macro recall: 95% nominal; "
          "about 91% coverage in simulation (A3).", ""]
    L += _table(t1["lines"]) + ["", RULE_5_NOTE, "",
          "### Test 2 go criteria (pre-registration section 4, A3, A4, A6)", "", lab2, "",
          f"Model: `{t2['model'] or 'n/a'}`. Prompt commit: `{t2['prompt_commit'] or 'n/a'}`. Run under commit "
          f"`{t2['commit'] or 'n/a'}`. Intervals on differences: 95% nominal (paired bootstrap, percentile); coverage "
          "not checked by simulation. The step-cap interval is a 95% Wilson interval, nominal.", ""]
    L += _table(t2["lines"]) + ["", "### Checker tier (pre-registration section 5)", "", SECTION_5, ""]
    if not ck["runs"]:
        L += ["NOT RUN: no checker report.", ""]
    for r in ck["runs"]:
        L.append(f"- Checker `{r['checker_model']}` against crowd `{r['crowd_model'] or 'n/a'}`, mode "
                 f"{r['mode'] or 'n/a'}: {r['sampled']} of {r['population']} sessions sampled"
                 + (f"; STOPPED by {r['stopped']}" if r["stopped"] else "") + ".")
        if r["steps"]:
            s = r["steps"]
            L.append(f"  - Step agreement over {s['steps']} steps in {s['sessions']} sessions: action type "
                     f"{_pct(s['type_agreement'])} {_ci(s['type_agreement_ci'])}, exact action "
                     f"{_pct(s['exact_agreement'])} {_ci(s['exact_agreement_ci'])} (95% session-cluster bootstrap). "
                     f"{lab2}")
        if r["outcomes"]:
            o = r["outcomes"]
            L.append(f"  - Outcome agreement over {o['sessions']} sessions: ending {_pct(o['end'])} {_ci(o['end_ci'])}, "
                     f"first step {_pct(o['first_step'])} {_ci(o['first_step_ci'])}, add to cart "
                     f"{_pct(o['add_to_cart'])} {_ci(o['add_to_cart_ci'])} (95% Wilson). {lab2}")
    L += ["", "## 2. What each result does and doesn't show", "",
          "### The mandatory labels (pre-registration section 6, verbatim)", ""]
    L += [f"- {x}" for x in SECTION_6] + ["", f"{A1_NOTE} \"{A1_USERS}\"", ""]
    for a, b in (("test1", "test1_not"), ("test2", "test2_not"), ("checker", "checker_not")):
        L += [f"- **{SHOWS[a][0]}:** {SHOWS[a][1]}", f"- **{SHOWS[b][0]}:** {SHOWS[b][1]}"]
    L += ["", f"Pre-registration section 1, on Test 1: \"{SECTION_1_Q1}\"", "",
          f"Pre-registration section 4d: \"{SECTION_4D}\"", "",
          "### Known limits (pre-registration section 7, verbatim)", ""]
    L += [f"- {x}" for x in SECTION_7]
    L += ["", "### What these results cannot show (pre-registration section 8, verbatim)", "", SECTION_8, "",
          f"Pre-registration section 1: \"{SECTION_1_NEITHER}\"", "", f"**{NOT_REAL_CUSTOMERS}**", "",
          "### What not to claim (docs/plan.md, verbatim)", ""]
    L += [f"- {x}" for x in PLAN_NOT_TO_CLAIM]
    L += ["", "## 3. Deviations", "", "### Amendments to the pre-registration (every one, from its section 9)", ""]
    L += [f"- **{a['id']}** ({a['date']}): {a['title']}" for a in dev["amendments"]]
    L += ["", "### Test 2 invocations (from its run log; every run of the runner)", ""]
    if dev["test2_invocations"]:
        L += ["| # | Time (UTC) | Stages | Model | Prompt commit | Baseline personas | Concurrency | Code commit | "
              "Code dirty | Dev | Result |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for i in dev["test2_invocations"]:
            L.append(f"| {i['invocation']} | {i['time']} | {i['stages']} | {i['model']} | {i['prompt_commit']} | "
                     f"{i['n_baseline']} | {i['concurrency']} | `{i['commit']}` | {'yes' if i['dirty_code'] else 'no'} "
                     f"| {'YES' if i['dev'] else 'no'} | {i['status']} |")
    else:
        L.append("None logged.")
    L += ["", "### Development runs", ""]
    L += [f"- {x}" for x in dev["dev_runs"]] or ["None labelled in the inputs."]
    L += ["", "### Re-drawn stages", ""]
    L += [f"- `{x['stage']}`: {x['records_before']} records before, {x['records_after']} after, at {x['time']}."
          for x in dev["test2_redrawn_stages"]] or ["None."]
    L += ["", "### Flagged by the scorers and the run records", ""]
    flags = [("Test 1", lab1, dev["flags"]["test1"]), ("Test 2", lab2, dev["flags"]["test2"]),
             ("Checker", lab2, dev["flags"]["checker"])]
    for who, lab, fs in flags:
        L += [f"**{who}** ({lab}):", ""] + ([f"- {x}" for x in fs] or ["- nothing flagged"]) + [""]
    if rep["consistency_notes"]:
        L += ["**Consistency checks that could not be made:**", ""] + [f"- {x}" for x in rep["consistency_notes"]] + [""]
    L += ["## 4. Cost", "", "### Spend against the pre-registered allocations (section 0), from the spend ledger", ""]
    led = cost["ledger"]
    if led is None:
        L += ["No spend ledger was found. Cost against the caps is NOT REPORTED.", ""]
    else:
        L += ["| Allocation | Cap | Spent | Held (open reservations) | Left | Over the cap |", "|---|---|---|---|---|---|"]
        for a in led["allocations"].values():
            L.append(f"| {a['name']} | {_usd(a['cap'], 2)} | {_usd(a['spent'])} | {_usd(a['reserved'])} | "
                     f"{_usd(a['remaining'])} | {'**YES**' if a['over'] else 'no'} |")
        for n, a in led["unknown_allocations"].items():
            L.append(f"| `{n}` (not a pre-registered allocation) | none | {_usd(a['spent'])} | {_usd(a['reserved'])} "
                     "| n/a | **not pre-registered** |")
        L += [f"| **All inference, Phases 4 and 5** | **{_usd(led['hard_cap'], 2)}** | **{_usd(led['total_spent'])}** | "
              f"{_usd(led['total_reserved'])} | {_usd(led['hard_cap'] - led['total_spent'])} | "
              f"{'**YES**' if led['over_hard_cap'] else 'no'} |", "",
              "The ledger charges GPU time (wall-clock seconds while a runner holds the server), cold starts and idle "
              "time included.", ""]
    L += ["### Cost per step, per model", "", f"Test 1 ({lab1}):", ""]
    if cost["test1_per_step"]:
        L += ["| Model | GPU $/step (rule 4: inference window) | GPU $/step all-in | Token-price $/step | s/step | "
              "Mean calls in flight |", "|---|---|---|---|---|---|"]
        for m, c in cost["test1_per_step"].items():
            fl = "n/a" if c["mean_in_flight"] is None else f"{c['mean_in_flight']:.1f}"
            sec = "n/a" if c["seconds_per_step"] is None else f"{c['seconds_per_step']:.2f}"
            L.append(f"| {m} | {_usd(c['gpu_usd_per_step'], 5)} | {_usd(c['gpu_usd_per_step_all_in'], 5)} | "
                     f"{_usd(c['token_usd_per_step'], 5)} | {sec} | {fl} |")
    else:
        L.append("Not available.")
    c2 = cost["test2"]
    steps = "n/a" if c2["mean_steps"] is None else f"{c2['mean_steps']:.1f}"
    L += ["", f"Test 2 ({lab2}):", "",
          f"- Model `{c2['model'] or 'n/a'}`: {_usd(c2['usd_per_session'], 5)} per fresh session (the ledger's GPU "
          f"dollars for the baseline stage divided by its sessions), {steps} steps per session on average, so "
          f"{_usd(c2['usd_per_step'], 5)} per step."]
    for r in cost["checker"]:
        L.append(f"- Checker `{r['checker_model']}` ({r['mode'] or 'mode n/a'}): {_usd(r['usd'])} over "
                 f"{r['checked_steps']} checked steps, {_usd(r['usd_per_step'], 5)} per step.")
    L += ["", f"### Projected cost of one A/B comparison ({lab2})", ""]
    pj = cost["one_ab_comparison"]
    if pj is None:
        L.append("Not available: it needs Test 2's measured cost per baseline session and per edited re-run.")
    else:
        L.append(f"{_usd(pj['total_low'], 2)} to {_usd(pj['total_high'], 2)} for {pj['pairs']} pairs on this mock "
                 f"store and this model: {_usd(pj['a_side_usd'], 2)} for {pj['pairs']} fresh sessions on version A, "
                 f"plus {_usd(pj['b_side_usd_low'], 2)} to {_usd(pj['b_side_usd_high'], 2)} for the edited re-runs "
                 f"(the cheapest and the dearest of the {pj['edits_measured']} edits measured, per session run for "
                 "the edit). A projection from this run's measured GPU dollars, not a measurement of a new "
                 "comparison; a reused baseline makes the A side free.")
    L += ["", "## 5. What happens next", "",
          f"Row **{nxt['row']}** of the fixed decision table (docs/report.md) applies.", "",
          f"- **When:** {nxt['when']}.", f"- **Then:** {nxt['then']}"]
    L += [f"- **Also:** {a['text']}" for a in nxt["addenda"]]
    L += ["", "The table was written before any result. This page selects a row; it recommends nothing else.", "",
          "## Inputs", ""]
    inp = rep["inputs"]
    for k in ("preregistration", "test1", "test2"):
        v = inp[k]
        L.append(f"- {k}: `{v['path'] or 'not given'}`" + (f" (sha256 `{v['sha256'][:16]}`)" if v["sha256"] else
                                                          " (missing)"))
    for v in inp["checker"]:
        L.append(f"- checker: `{v['path']}` (sha256 `{v['sha256'][:16]}`)")
    L.append(f"- spend ledger: `{inp['ledger']['path'] or 'missing'}` (local, not committed)")
    fz = inp["frozen_prompt"]
    L.append("- frozen prompt record: " + (f"commit `{fz['commit']}`, content hash `{str(fz['content_hash'])[:16]}`"
                                           if fz else "none (docs/frozen_prompt.json does not exist)"))
    L += ["", "---", f"{LABEL_OPERA}. {LABEL_MOCK}.", ""]
    return "\n".join(L)


def write_report(rep: dict, out_md) -> tuple[str, str]:
    out_md = Path(out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_markdown(rep))
    jp = out_md.with_suffix(".json")
    jp.write_text(json.dumps(rep, indent=2, allow_nan=False, default=str) + "\n")
    return str(out_md), str(jp)
