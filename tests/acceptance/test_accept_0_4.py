"""Acceptance tests for micro-phase 0.4 (pre-registration). Reads docs/PREREGISTRATION.md, the spend meter's
ALLOCATIONS and the git history (read-only, GIT_* stripped). The human's approval is not testable here.

Note: docs/plan.md 0.4 lists the v1 numbers (equivalence margin +-3 pts, ~41 test users); the document supersedes them
(v2: +-5 pts; amendment A1: 44 test users). These tests pin what the document says today.
"""
from __future__ import annotations

import os
import re
import subprocess
from datetime import date
from pathlib import Path

import pytest

from ecosim.infrastructure.spend import ALLOCATIONS

ROOT = Path(__file__).resolve().parents[2]
DOC_PATH = ROOT / "docs" / "PREREGISTRATION.md"
DOC_REL = "docs/PREREGISTRATION.md"


@pytest.fixture(scope="module")
def doc() -> str:
    return DOC_PATH.read_text()


def section(doc: str, start: str, end: str | None = None) -> str:
    i = doc.index(start)
    j = doc.index(end, i + len(start)) if end else len(doc)
    return doc[i:j]


def git(*args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    r = subprocess.run(["git", *args], cwd=ROOT, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip(f"git unavailable or failed: {r.stderr.strip()[:120]}")
    return r.stdout


# ---------------------------------------------------------------- deliverable: Test 1 definitions

def test_test1_primary_and_secondary_metrics_defined(doc):
    """0.4 deliverable (Test 1): action-type accuracy averaged per type is primary; exact match, leave/buy recall,
    invalid-output rate are defined."""
    t1 = section(doc, "## 3. Test 1", "## 4. Test 2")
    assert re.search(r"\*\*Primary\*\*\s*\|\s*\*\*Macro recall\*\*", t1)
    assert "Over the 9 types" in t1
    for needle in ("Exact match", "Invalid-output rate", "Leave and purchase precision, recall, F1"):
        assert needle in t1, needle
    assert "Invalid model output always counts as wrong" in t1


def test_test1_baselines_defined(doc):
    """0.4 deliverable (Test 1): baselines B0..B4 are defined."""
    t1 = section(doc, "## 3. Test 1", "## 4. Test 2")
    for b in ("B0", "B1", "B2", "B3", "B4"):
        assert re.search(rf"- {b}:", t1), b


def test_test1_cluster_bootstrap_over_users(doc):
    """0.4 deliverable (Test 1): CIs by bootstrapping users, with a stated resample count."""
    t1 = section(doc, "## 3. Test 1", "## 4. Test 2")
    assert "cluster bootstrap over test users" in t1
    assert "10,000 resamples" in t1


def test_user_split_is_10_tuning_44_test_with_fixed_seed(doc):
    """0.4 deliverable (split): ~10 tuning users and the test users; A1 fixes 54 users = 10 tuning + 44 test, seed
    20261222, and is consistent with the body."""
    t1 = section(doc, "## 3. Test 1", "## 4. Test 2")
    assert "seed `20261222`" in t1
    assert "**10 tuning users**" in t1
    a1 = section(doc, "### A1", "### A2")
    assert "**54** unique users" in a1
    assert "**10 tuning users and the remaining 44 test users**" in a1
    assert 10 + 44 == 54
    assert "20 × 44 = 880" in a1


# ---------------------------------------------------------------- deliverable: Test 2 definitions

def test_aa_falsealarm_threshold_is_five_percent(doc):
    """0.4 deliverable (Test 2): A/A false-alarm control at alpha 0.05 (plan: <=5%): the null-symmetry check passes at
    p >= 0.05 and the McNemar false-positive rate must be <= alpha under a simulated null."""
    t2 = section(doc, "## 4. Test 2", "## 5. Checker")
    assert "p ≥ 0.05" in t2
    assert "false-positive rate must be ≤ alpha under a simulated null" in t2
    assert "false-alarm rate is checked by simulation (3.4)" in t2
    assert "If 4a fails, Phase 4 stops" in t2


def test_equivalence_margin_is_stated_and_v1_margin_retired(doc):
    """0.4 deliverable (Test 2): equivalence margin fixed. The plan's +-3 pts was retired in v2 for +-5 pts; the doc
    must carry exactly one live margin and explain the retirement."""
    t2 = section(doc, "## 4. Test 2", "## 5. Checker")
    live = re.findall(r"\*\*Equivalence margin: ±(\d+) percentage points\.\*\*", t2)
    assert live == ["5"]
    assert "TOST at alpha 0.05 per edit" in t2
    assert "At v1's ±3 points the test could never pass" in doc


def test_sensitivity_and_invariance_pass_rules(doc):
    """0.4 deliverable (Test 2): sensitivity (defect) and invariance pass rules, MDE, caps and go criteria exist."""
    t2 = section(doc, "## 4. Test 2", "## 5. Checker")
    assert "**Minimum detectable effect:** 10 percentage points" in t2
    assert "Holm across the 3 behavioural defects" in t2
    assert "**cap 250**" in t2 and "**cap 300**" in t2
    assert "80% power" in t2
    assert "**2 of 3**" in t2 and '"hide the price" must be one of them' in t2
    assert "Inconclusive counts against criterion 4" in t2
    for label in ("pass:", "fail:", "inconclusive:"):
        assert label in t2


def test_stopping_rule_is_fixed_and_scoped(doc):
    """0.4 deliverable (Stopping): a sequential stopping rule is fixed: screening only, validated by simulation, with a
    blinded sample-size re-estimation for the confirmatory runs."""
    t2 = section(doc, "## 4. Test 2", "## 5. Checker")
    assert "No early stopping on effects in Test 2" in t2
    assert "sequential-stopping rule (3.4)" in t2 and "screening" in t2
    assert "total\nnumber of discordant pairs" in t2 or "total number of discordant pairs" in t2.replace("\n", " ")
    assert "not their direction" in t2.replace("\n", " ")


# ---------------------------------------------------------------- deliverable: decision rule

def test_decision_rule_cheapest_within_noninferiority_margin_that_passes_test2(doc):
    """0.4 deliverable (Decision rule): cheapest model within the best model's CI (non-inferior by 3 pts) that also
    passes Test 2."""
    rule = section(doc, "**Decision rule (5.6):**", "## 4. Test 2")
    rule = re.sub(r"\s+", " ", rule)
    assert "**non-inferior** to best" in rule
    assert "above **−3 percentage points**" in rule
    assert "cheapest eligible model, by measured $/step" in rule
    assert "fails Test 2's go criteria, the next cheapest eligible model" in rule
    assert "must beat both B1 and B3" in rule
    assert "Holm" in rule


# ---------------------------------------------------------------- budget matches the spend meter

def _budget_rows(doc: str) -> list[tuple[str, float]]:
    tbl = section(doc, "| Allocation | Cap |", "**Worst case")
    return [(m.group(1).strip(), float(m.group(2))) for m in re.finditer(r"^\|\s*([^|]+?)\s*\|\s*\$([\d.]+)\s*\|$", tbl, re.M)]


def test_budget_table_matches_meter_allocations_per_allocation_and_sum(doc):
    """0.4 done-when (contract to 2.1/3.1): the $20 budget in the doc equals ALLOCATIONS in code, per allocation and in
    total."""
    rows = _budget_rows(doc)
    assert len(rows) == 4
    by_prefix = {
        "Test 1: prompt development": "test1-dev",
        "Test 1: test runs": "test1-runs",
        "Test 2": "test2",
        "Reserve": "reserve",
    }
    seen = {}
    for label, cap in rows:
        key = next(v for p, v in by_prefix.items() if label.startswith(p))
        seen[key] = cap
    assert seen == pytest.approx(ALLOCATIONS)
    assert sum(cap for _, cap in rows) == pytest.approx(20.0)
    assert sum(ALLOCATIONS.values()) == pytest.approx(20.0)
    assert "**Hard cap: $20" in doc


def test_worst_case_projections_fit_their_allocations(doc):
    """0.4 deliverable (budget): the stated worst-case Test 1 and Test 2 costs fit under their caps."""
    t1 = float(re.search(r"\*\*Test 1:\*\* about \$(\d+\.\d+)", doc).group(1))
    t2 = float(re.search(r"\*\*Test 2:\*\* about \$(\d+\.\d+)", doc).group(1))
    assert t1 <= ALLOCATIONS["test1-runs"]
    assert t2 <= ALLOCATIONS["test2"]


# ---------------------------------------------------------------- done-when: date and commit before any result

def _amendment_dates(doc: str) -> list[date]:
    return [date.fromisoformat(m) for m in re.findall(r"^### A\d+ \((\d{4}-\d{2}-\d{2})\)", doc, re.M)]


def test_amendments_are_dated(doc):
    """0.4 done-when: amendments (section 9) carry ISO dates, are in chronological order, none predates the document's
    first commit, and the section states they are committed before the run they affect; at least one exists."""
    ds = _amendment_dates(doc)
    assert ds, "no dated amendments found"
    assert ds == sorted(ds), "amendments are not in chronological order"
    first = git("log", "--diff-filter=A", "--format=%cs", "--", DOC_REL).strip().splitlines()
    if first:
        assert min(ds) >= date.fromisoformat(first[-1]), "an amendment is dated before the document existed"
    assert "committed before the run they affect" in doc.replace("\n", " ")


def test_prereg_first_commit_is_older_than_every_committed_result():
    """0.4 done-when: the document's date and commit come before any result: its first commit is an ancestor of, and
    not newer than, the first commit of every file under results/ (the scaffold .gitkeep is not a result)."""
    if git("rev-parse", "--is-shallow-repository").strip() == "true":
        pytest.skip("shallow clone: history is incomplete")
    files = [f for f in git("ls-files", "results").splitlines() if not f.endswith(".gitkeep")]
    if not files:
        pytest.skip("no committed result files yet; nothing to order against")
    first = git("log", "--diff-filter=A", "--format=%H %ct", "--", DOC_REL).strip().splitlines()
    assert first, "PREREGISTRATION.md has no commit"
    prereg_sha, prereg_ts = first[-1].split()
    for f in files:
        added = git("log", "--diff-filter=A", "--format=%H %ct", "--", f).strip().splitlines()
        assert added, f"{f} is tracked but has no add commit"
        sha, ts = added[-1].split()
        assert int(prereg_ts) <= int(ts), f"{f} was committed before the pre-registration"
        anc = subprocess.run(["git", "merge-base", "--is-ancestor", prereg_sha, sha], cwd=ROOT,
                             env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")})
        assert anc.returncode == 0, f"prereg commit is not an ancestor of {f}'s commit"


def test_prereg_commit_message_references_phase_0_4():
    """0.4 done-when: the committing change is identifiable (message names 0.4)."""
    msgs = git("log", "--diff-filter=A", "--format=%s", "--", DOC_REL).strip().splitlines()
    assert msgs and "(0.4)" in msgs[-1]
