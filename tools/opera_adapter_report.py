"""Measure the 5.3 OPeRA adapter over every session and write results/5.3-opera-pages.md (aggregates only).

    python tools/opera_adapter_report.py [--sessions N]

CPU only, no model calls. OPeRA is research data: the report holds counts and quantiles, never content.
"""
import collections
import statistics
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ecosim.profile import opera_adapter as A, opera_loader as L  # noqa: E402
from ecosim.world.page_reader import read_html  # noqa: E402

COLS = ["action_type", "click_type", "semantic_id", "target", "url", "simplified_html"]
BIGGER = (6000, 8000, 12000, 16000, 32000, 10**9)


def work(sid):
    d = L.OperaData(L.default_data_dir())
    toks, omit, res, trunc, n = [], [], [], 0, 0
    t0 = time.time()
    for r in d.steps(sid, columns=COLS):
        o = A.observation(r)
        n += 1
        toks.append(o.token_estimate)
        trunc += o.truncated
        if o.truncated:
            omit.append(o.omitted_chars)
        if r["action_type"] in ("click", "input"):
            st, _ = A.diagnose(r, o)
            fit = None
            if st == "cut":
                for cap in BIGGER:
                    if A.diagnose(r, read_html(r["simplified_html"], url=r["url"], cap_tokens=cap))[0] == "resolved":
                        fit = cap
                        break
            res.append((r["action_type"], r["click_type"] or "(input)", st, fit))
    return toks, trunc, omit, res, n, time.time() - t0


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "n/a"


def main():
    lim = int(sys.argv[sys.argv.index("--sessions") + 1]) if "--sessions" in sys.argv else None
    ids = [s["session_id"] for s in L.OperaData(L.default_data_dir()).sessions()][:lim]
    t = time.time()
    with Pool(8) as p:
        out = p.map(work, ids, chunksize=4)
    wall = time.time() - t
    toks = [x for o in out for x in o[0]]
    n = len(toks)
    trunc = sum(o[1] for o in out)
    omit = [x for o in out for x in o[2]]
    res = [x for o in out for x in o[3]]
    cpu = sum(o[5] for o in out)
    q = statistics.quantiles(toks, n=100)
    commit = subprocess.run(["git", "log", "-1", "--format=%h", "--", "ecosim/world/page_reader.py"], cwd=ROOT,
                            capture_output=True, text=True).stdout.strip()
    tot = collections.Counter(r[2] for r in res)
    order = ["resolved", "cut", "duplicate", "ambiguous", "not_a_control", "absent"]
    L_ = ["# 5.3 OPeRA pages to page-reader observations", "",
          "OPeRA, 54 Amazon shoppers, research data. Aggregates only: no URLs, no product names, no page content.", "",
          f"Measured on page reader commit `{commit}` (last commit touching `ecosim/world/page_reader.py`), cap 4,000 tokens"
          f" (pre-registration A1), {len(ids)} sessions, {n} steps, {len(res)} click/input steps.", "",
          "## 1. Observation size (`token_estimate`)", "",
          "| min | p25 | median | p75 | p95 | max |", "|---|---|---|---|---|---|",
          f"| {min(toks)} | {q[24]:.0f} | {q[49]:.0f} | {q[74]:.0f} | {q[94]:.0f} | {max(toks)} |", "",
          f"Truncated at the cap: {pct(trunc, n)} of steps. Median `omitted_chars` among truncated steps: "
          f"{statistics.median(omit):.0f}. Steps over 4,000 tokens anyway (never-removed content): "
          f"{pct(sum(t_ > 4000 for t_ in toks), n)}.", "",
          "## 2. Target resolution (click and input steps)", "",
          "resolved = one element, listed in the rendered text. cut = matched, but the cap removed its line. "
          "duplicate = several indistinguishable controls match (same role, name, href). ambiguous = several different "
          "controls match. not_a_control = the page holds the recorded element only as a wrapper with no link, button or "
          "input inside (the reader lists nothing to choose). absent = nothing matches.", "",
          "| click_type | steps | " + " | ".join(order) + " |", "|---|---|" + "---|" * len(order)]
    by = collections.defaultdict(collections.Counter)
    for _a, ct, st, _f in res:
        by[ct][st] += 1
    rows = [("ALL", tot)] + sorted(by.items())
    for k, v in rows:
        s = sum(v.values())
        L_.append(f"| {k} | {s} | " + " | ".join(f"{pct(v[o], s)}" for o in order) + " |")
    ba = collections.Counter((r[0], r[2]) for r in res)
    for act in ("click", "input"):
        s = sum(v for (a, _), v in ba.items() if a == act)
        L_.append(f"| (action) {act} | {s} | " + " | ".join(pct(ba[(act, o)], s) for o in order) + " |")
    L_ += ["", "## 3. What truncation removes", "",
           f"Of {tot['cut']} cut targets ({pct(tot['cut'], len(res))} of click/input steps), the element exists in the "
           "uncapped read in every case. Smallest cap (tokens) at which the target's line appears:", "",
           "| cap | targets recovered (cumulative) |", "|---|---|"]
    fits = collections.Counter(r[3] for r in res if r[2] == "cut")
    cum = 0
    for cap in BIGGER:
        cum += fits[cap]
        L_.append(f"| {'uncapped' if cap == 10**9 else cap} | {pct(cum, tot['cut'])} |")
    L_ += ["", "## 4. Throughput", "",
           f"{n / wall:.0f} steps/s wall-clock with 8 worker processes ({n / cpu:.0f} steps/s per core, includes the "
           f"target diagnosis and cap-sweep reads), {n} steps in {wall:.0f} s.", ""]
    Path(ROOT, "results/5.3-opera-pages.md").write_text("\n".join(L_))
    print("\n".join(L_))


if __name__ == "__main__":
    main()
