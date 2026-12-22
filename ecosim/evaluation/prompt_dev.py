"""Prompt development for Test 1, on the tuning users only (micro-phase 5.6 preparation). Protocol: docs/prompt-dev.md.

OPeRA is research-only data. Nothing here prints or writes page content, URLs, names or ids: aggregates only.
No model is called from this module.

    variant_messages(obs, persona, opera_history, *, variant, prompt_variant)   the replay prompt of one candidate
    dry_run(entries, ...)        build every candidate's prompt for the sample; lengths, cap share, shared prefixes
    noise(entries, fit)          how noisy macro recall is at this sample size, from the baselines' per-step results
    compare(control, variant)    the paired difference in macro recall between two result files, with its standard error
    select(runs)                 the selection rule of docs/prompt-dev.md, applied to result rows

    python -m ecosim.evaluation.prompt_dev dry-run [--json OUT]
    python -m ecosim.evaluation.prompt_dev noise
    python -m ecosim.evaluation.prompt_dev decide --run MODEL:PROMPT_VARIANT=ROWS.jsonl ... [--smoke ...]

``decide`` reads result rows (``key``, ``true``, ``pred``, ``invalid``) as ``opera_replay`` writes them. It refuses rows
that are not exactly the tuning sample, so a test-user file can never be scored here.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Sequence

from ecosim.cognition.prompts import PROMPT_VARIANTS, build_messages
from ecosim.evaluation import baselines as _bl

# ---- the selection rule's constants (docs/prompt-dev.md, fixed before any model call)
MIN_CLASS_STEPS = 20        # a class with fewer true tuning steps is left out of the selection metric
THRESHOLD = 0.08            # a candidate must beat the control by at least this much macro recall ...
SE_MULTIPLE = 2.0           # ... and by at least this many paired standard errors
MAX_LOSS_OTHER_MODEL = 0.04  # on any other model with a full pair, it may not lose more than this
MAX_INVALID_INCREASE = 0.03  # its invalid-output rate may exceed the control's by at most this
TIE_BAND = 0.04             # eligible candidates this close to the best count as tied: the simpler one wins
SIMPLICITY = ("control", "scroll_runs", "action_guide", "static_page", "replay")  # simplest first
SMOKE_MAX_EXTRA_INVALID = 2  # where a model only has smoke runs: the candidate's invalid count vs the control's

LABEL = "OPeRA tuning users (10 of 54), research data; prompt development, not a Test 1 result"


# =============================================================================================== prompts


def fill_scroll_px(prompt_items: Sequence, opera_items: Sequence) -> list:
    """Copy each recorded scroll's signed distance (pixels, positive = down) onto its prompt history item.
    ``opera_items`` are ``opera_actions.HistoryItem``s, one per prompt item, in the same order."""
    out = []
    for p, h in zip(prompt_items, opera_items, strict=True):
        if h.kind == "scroll" and "pixels" in (h.detail or {}):
            px = int(h.detail["pixels"])
            p = dataclasses.replace(p, scroll_px=-px if h.detail.get("direction") == "up" else px)
        out.append(p)
    return out


def variant_messages(obs, persona, opera_history, *, variant: str = "full", prompt_variant: str = "control") -> list:
    """The replay prompt for one candidate: the page, the persona and the recorded past steps, nothing else.
    ``opera_history`` is ``opera_actions.history_items(session, index)``: rows before the step being predicted."""
    from ecosim.evaluation.opera_replay import _prompt_history  # here: opera_replay may import this module
    items = fill_scroll_px(_prompt_history(opera_history), opera_history)
    return build_messages(obs, persona, items, None, variant=variant, prompt_variant=prompt_variant)


# =============================================================================================== dry run


def est_tokens(text: str) -> int:
    """The page reader's estimate: four characters per token, rounded up."""
    return math.ceil(len(text) / 4)


def _common_prefix(a: str, b: str) -> int:
    n = min(len(a), len(b))
    if a[:n] == b[:n]:
        return n
    lo, hi = 0, n
    while lo < hi:  # the longest equal prefix, by bisection
        mid = (lo + hi + 1) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _dry_session(args) -> list[dict]:
    sid, entries, survey, data_dir = args
    from ecosim.evaluation import opera_replay as R
    from ecosim.profile.opera_actions import history_items, mapped_steps
    mapped = {s.index: s for s in mapped_steps(sid, data_dir=data_dir)}
    persona = R._persona(survey, entries[0]["user_id"])
    out = []
    for e in entries:
        obs = R._adapter.observation(mapped[e["index"]].row)
        hist = history_items(sid, e["index"], data_dir=data_dir)
        msgs = {pv: variant_messages(obs, persona, hist, prompt_variant=pv) for pv in PROMPT_VARIANTS}
        out.append({"key": e["key"], "truncated": bool(obs.truncated), "page": msgs["control"][1]["content"],
                    "system": {pv: m[0]["content"] for pv, m in msgs.items()},
                    "tail": {pv: m[2]["content"] for pv, m in msgs.items()}})
    return out


def _pct(vals: Sequence[float], q: float) -> float:
    s = sorted(vals)
    return s[min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))] if s else 0.0


def dry_run(entries: Sequence[dict], *, data_dir=None, workers: int = 4) -> dict:
    """Build every candidate's prompt for ``entries`` (no model call) and return aggregate numbers only.

    Per candidate: mean, median and 95th-percentile prompt length in estimated tokens; the share of steps whose page
    the 8,000-token cap cut; the prefix shared with the previous step in run order (what the server's prefix cache
    can reuse from one call to the next) and with the control prompt of the same step (what it could reuse if a
    candidate were sent straight after the control)."""
    from ecosim.evaluation import opera_replay as R
    surveys = R._survey_map(data_dir)
    by: dict[str, list[dict]] = {}
    for e in entries:
        by.setdefault(e["session_id"], []).append(e)
    jobs = [(sid, es, surveys.get(es[0]["user_id"]), data_dir) for sid, es in by.items()]
    if workers > 0:
        import multiprocessing
        with multiprocessing.get_context("spawn").Pool(min(workers, 4)) as pool:
            done = pool.map(_dry_session, jobs, chunksize=1)
    else:
        done = [_dry_session(j) for j in jobs]
    steps = [s for sess in done for s in sess]  # run order: session by session, as the replay sends them
    res: dict = {"label": LABEL, "steps": len(steps), "sessions": len(by),
                 "truncated_share": sum(s["truncated"] for s in steps) / max(len(steps), 1), "variants": {}}

    def text(s, pv):
        return s["system"][pv] + "\n" + s["page"] + "\n" + s["tail"][pv]

    for pv in PROMPT_VARIANTS:
        tok = [est_tokens(s["system"][pv]) + est_tokens("Current page:\n") + est_tokens(s["page"][14:])
               + est_tokens(s["tail"][pv]) for s in steps]
        prev = [_common_prefix(text(a, pv), text(b, pv)) / 4 for a, b in zip(steps, steps[1:])]
        ctl = [_common_prefix(text(s, "control"), text(s, pv)) / 4 for s in steps]
        res["variants"][pv] = {
            "system_tokens": est_tokens(steps[0]["system"][pv]) if steps else 0,
            "tail_tokens_mean": statistics.fmean(est_tokens(s["tail"][pv]) for s in steps) if steps else 0.0,
            "prompt_tokens_mean": statistics.fmean(tok) if tok else 0.0,
            "prompt_tokens_median": statistics.median(tok) if tok else 0.0,
            "prompt_tokens_p95": _pct(tok, 0.95), "prompt_tokens_max": max(tok, default=0),
            "prompt_tokens_total": sum(tok),
            "shared_with_previous_step_mean": statistics.fmean(prev) if prev else 0.0,
            "shared_with_previous_step_share": (sum(prev) / sum(tok[1:])) if len(tok) > 1 else 0.0,
            "page_shared_with_previous_step": (sum(a["page"] == b["page"] for a, b in zip(steps, steps[1:]))
                                               / max(len(steps) - 1, 1)),
            "shared_with_control_same_step_share": sum(ctl) / max(sum(tok), 1),
            "history_lines_mean": statistics.fmean(_history_lines(s["tail"][pv]) for s in steps) if steps else 0.0,
            "tail_differs_from_control": sum(s["tail"][pv] != s["tail"]["control"] for s in steps),
        }
    return res


def _history_lines(tail: str) -> int:
    block = next((b for b in tail.split("\n\n") if b.startswith("So far:")), "")
    return sum(1 for ln in block.splitlines()[1:] if not ln.startswith("("))


def render_dry_run(r: dict) -> str:
    L = [f"**{r['label']}.** {r['steps']} steps in {r['sessions']} sessions; estimated tokens are characters / 4.",
         f"Pages cut by the 8,000-token cap: {r['truncated_share']:.1%} of steps (the same for every candidate: the cap "
         "applies to the page, which no candidate changes).", "",
         "| Candidate | System | Tail (mean) | Prompt mean | median | p95 | max | Shared with the previous step | "
         "Same page as the previous step | Shared with the control, same step | History lines (mean) | "
         "Steps whose tail differs from the control |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for pv, v in r["variants"].items():
        L.append(f"| `{pv}` | {v['system_tokens']} | {v['tail_tokens_mean']:.0f} | {v['prompt_tokens_mean']:.0f} | "
                 f"{v['prompt_tokens_median']:.0f} | {v['prompt_tokens_p95']:.0f} | {v['prompt_tokens_max']} | "
                 f"{v['shared_with_previous_step_mean']:.0f} tokens ({v['shared_with_previous_step_share']:.1%}) | "
                 f"{v['page_shared_with_previous_step']:.1%} | {v['shared_with_control_same_step_share']:.1%} | "
                 f"{v['history_lines_mean']:.2f} | {v['tail_differs_from_control']} |")
    return "\n".join(L)


# =============================================================================================== scoring


def selection_classes(rows: Sequence[dict]) -> list[str]:
    """The classes the selection metric averages over: those with at least ``MIN_CLASS_STEPS`` true steps."""
    n = Counter(r["true"] for r in rows)
    return [c for c in _bl.CLASSES if n[c] >= MIN_CLASS_STEPS]


def macro_recall(rows: Sequence[dict], classes: Sequence[str]) -> float:
    hit, tot = Counter(), Counter()
    for r in rows:
        tot[r["true"]] += 1
        hit[r["true"]] += r.get("pred") == r["true"]
    return sum(hit[c] / tot[c] for c in classes if tot[c]) / len(classes)


def paired(control: Sequence[dict], variant: Sequence[dict], classes: Sequence[str] | None = None) -> dict:
    """Macro recall of both, the difference (variant - control) and its paired standard error, step by step.

    SE = sqrt(sum over classes of var(d) / n) / K, where d is +1 / 0 / -1 for a step only the variant / both or
    neither / only the control got right. Both files must hold exactly the same steps, once each."""
    a, b = {r["key"]: r for r in control}, {r["key"]: r for r in variant}
    if len(a) != len(control) or len(b) != len(variant):
        raise ValueError("a result file holds a step twice")
    if set(a) != set(b):
        raise ValueError(f"the two runs are not on the same steps ({len(set(a) ^ set(b))} differ)")
    if any(a[k]["true"] != b[k]["true"] for k in a):
        raise ValueError("the two runs disagree about a step's true type")
    classes = list(classes) if classes is not None else selection_classes(control)
    d: dict[str, list[int]] = defaultdict(list)
    for k, r in a.items():
        d[r["true"]].append(int(b[k].get("pred") == r["true"]) - int(r.get("pred") == r["true"]))
    var = sum(statistics.pvariance(d[c]) / len(d[c]) for c in classes if len(d[c]) > 1)
    inv = lambda rows: sum(bool(r.get("invalid")) for r in rows) / max(len(rows), 1)
    return {"classes": classes, "steps": len(a), "control": macro_recall(control, classes),
            "variant": macro_recall(variant, classes), "diff": macro_recall(variant, classes) - macro_recall(control, classes),
            "se": math.sqrt(var) / len(classes),
            "discordant": sum(x != 0 for c in classes for x in d[c]) / max(sum(len(d[c]) for c in classes), 1),
            "by_class": {c: {"n": len(d[c]), "control": sum(r.get("pred") == c for r in control if r["true"] == c) / max(len(d[c]), 1),
                             "variant": sum(r.get("pred") == c for r in variant if r["true"] == c) / max(len(d[c]), 1)}
                         for c in classes},
            "invalid_control": inv(control), "invalid_variant": inv(variant)}


def select(runs: dict[str, dict[str, list[dict]]], smoke: dict[str, dict[str, list[dict]]] | None = None,
           *, sample_keys: set | None = None) -> dict:
    """The selection rule (docs/prompt-dev.md section 3). ``runs``: model -> prompt variant -> full-pass rows.
    ``smoke``: the same shape for models that only ran a few steps. Returns the choice and every comparison.

    A candidate is eligible when, on at least one model with a full control pass, it beats the control by
    ``max(THRESHOLD, SE_MULTIPLE x SE)``; on no model with a full pair does it lose more than
    ``MAX_LOSS_OTHER_MODEL``; its invalid rate is at most the control's + ``MAX_INVALID_INCREASE`` on every such model;
    and on smoke-only models it has at most ``SMOKE_MAX_EXTRA_INVALID`` more invalid replies than the control.
    The choice is the eligible candidate with the largest gain (averaged over the models with a full pair);
    candidates within ``TIE_BAND`` of it are tied and the simplest wins. With none eligible, the control stays."""
    comparisons: list[dict] = []
    cand: dict[str, dict] = {}
    for model, by in runs.items():
        if "control" not in by:
            continue
        if sample_keys is not None and {r["key"] for r in by["control"]} != set(sample_keys):
            raise ValueError(f"{model}: the control run is not exactly the tuning sample")
        for pv, rows in by.items():
            if pv == "control":
                continue
            if pv not in PROMPT_VARIANTS:
                raise ValueError(f"unknown prompt variant {pv!r}")
            p = paired(by["control"], rows)
            p.update(model=model, prompt_variant=pv,
                     wins=p["diff"] >= max(THRESHOLD, SE_MULTIPLE * p["se"]),
                     loses=p["diff"] < -MAX_LOSS_OTHER_MODEL,
                     invalid_ok=p["invalid_variant"] <= p["invalid_control"] + MAX_INVALID_INCREASE)
            comparisons.append(p)
            c = cand.setdefault(pv, {"wins": False, "blocked": [], "diffs": []})
            c["wins"] = c["wins"] or p["wins"]
            c["diffs"].append(p["diff"])
            if p["loses"]:
                c["blocked"].append(f"loses {-p['diff']:.1%} on {model}")
            if not p["invalid_ok"]:
                c["blocked"].append(f"invalid rate {p['invalid_variant']:.1%} vs {p['invalid_control']:.1%} on {model}")
    for model, by in (smoke or {}).items():
        if "control" not in by:
            continue
        base = sum(bool(r.get("invalid")) for r in by["control"])
        for pv, rows in by.items():
            if pv != "control" and pv in cand:
                extra = sum(bool(r.get("invalid")) for r in rows) - base
                if extra > SMOKE_MAX_EXTRA_INVALID:
                    cand[pv]["blocked"].append(f"{extra} more invalid replies than the control in the {model} smoke run")
    eligible = {pv: statistics.fmean(c["diffs"]) for pv, c in cand.items() if c["wins"] and not c["blocked"]}
    choice, reason = "control", "no candidate is eligible: the control stays"
    if eligible:
        top = max(eligible.values())
        tied = [pv for pv, g in eligible.items() if g >= top - TIE_BAND]
        choice = min(tied, key=SIMPLICITY.index)
        reason = (f"eligible: {', '.join(f'{pv} ({g:+.1%})' for pv, g in eligible.items())}; "
                  + (f"{len(tied)} within {TIE_BAND:.0%} of the best, the simplest wins" if len(tied) > 1 else "largest gain"))
    return {"label": LABEL, "choice": choice, "reason": reason, "comparisons": comparisons,
            "candidates": {pv: {"eligible": pv in eligible, "mean_gain": statistics.fmean(c["diffs"]),
                                "blocked": c["blocked"]} for pv, c in cand.items()},
            "rule": {"threshold": THRESHOLD, "se_multiple": SE_MULTIPLE, "max_loss_other_model": MAX_LOSS_OTHER_MODEL,
                     "max_invalid_increase": MAX_INVALID_INCREASE, "tie_band": TIE_BAND, "simplicity": list(SIMPLICITY),
                     "min_class_steps": MIN_CLASS_STEPS}}


def render_select(s: dict) -> str:
    L = [f"**{s['label']}.**", "",
         "| Model | Candidate | Classes | Control | Candidate | Difference | Paired SE | Needed | Steps that changed | "
         "Invalid (control / candidate) | Beats the control |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in s["comparisons"]:
        L.append(f"| {p['model']} | `{p['prompt_variant']}` | {len(p['classes'])} | {p['control']:.1%} | {p['variant']:.1%} | "
                 f"{p['diff']:+.1%} | {p['se']:.1%} | {max(THRESHOLD, SE_MULTIPLE * p['se']):.1%} | {p['discordant']:.1%} | "
                 f"{p['invalid_control']:.1%} / {p['invalid_variant']:.1%} | {'yes' if p['wins'] else 'no'} |")
    L += ["", "| Model | Candidate | " + " | ".join(f"{c} (control / candidate)" for c in (s["comparisons"][0]["classes"] if s["comparisons"] else [])) + " |",
          "|---|---|" + "---|" * (len(s["comparisons"][0]["classes"]) if s["comparisons"] else 0)]
    for p in s["comparisons"]:
        L.append(f"| {p['model']} | `{p['prompt_variant']}` | " + " | ".join(
            f"{v['control']:.1%} / {v['variant']:.1%} (n={v['n']})" for v in p["by_class"].values()) + " |")
    L += [""] + [f"- `{pv}`: {'eligible' if c['eligible'] else 'not eligible'}, mean gain {c['mean_gain']:+.1%}"
                 + (f"; blocked: {'; '.join(c['blocked'])}" if c["blocked"] else "")
                 for pv, c in s["candidates"].items()]
    L += ["", f"**Choice: `{s['choice']}`** ({s['reason']})."]
    return "\n".join(L)


# =============================================================================================== noise


def noise(entries: Sequence[dict], fit, *, seed: int = 20261222, n_boot: int = 2000) -> dict:
    """How noisy the selection metric is on ``entries``, from the baselines' per-step predictions (no model).

    For each pair of baselines: the paired standard error of their macro-recall difference (the formula ``paired``
    uses, and a bootstrap over steps and over users as a check). Also the formula's value when a given share of
    steps changes between two prompts with no net gain, which is what a comparison of two prompts looks like."""
    rows = _bl.baseline_rows(entries, fit, seed=seed)
    n = Counter(e["true"] for e in entries)
    out: dict = {"label": LABEL, "steps": len(entries), "users": len({e["user_id"] for e in entries}),
                 "class_counts": {c: n[c] for c in _bl.CLASSES}, "metrics": {}}
    users = sorted({e["user_id"] for e in entries})
    by_user = defaultdict(list)
    for i, e in enumerate(entries):
        by_user[e["user_id"]].append(i)
    for name, classes in (("six classes", list(_bl.CLASSES)),
                          (f"classes with >= {MIN_CLASS_STEPS} steps", [c for c in _bl.CLASSES if n[c] >= MIN_CLASS_STEPS])):
        m: dict = {"classes": classes, "baselines": {b: macro_recall(r, classes) for b, r in rows.items()}, "pairs": {},
                   "one_step_moves": {c: 1 / (n[c] * len(classes)) for c in classes if n[c]},
                   "by_discordance": {q: math.sqrt(sum(q / n[c] for c in classes if n[c])) / len(classes)
                                      for q in (0.1, 0.2, 0.3, 0.5)}}
        for a, b in (("B2", "B1"), ("B0", "B1"), ("B0", "B2")):
            p = paired(rows[b], rows[a], classes)
            rng = random.Random(f"{seed}|{a}|{b}")
            idx = list(range(len(entries)))
            ds, du = [], []
            for _ in range(n_boot):
                pick = [rng.choice(idx) for _ in idx]
                ds.append(macro_recall([rows[a][i] for i in pick], classes) - macro_recall([rows[b][i] for i in pick], classes))
                pick = [i for u in (rng.choice(users) for _ in users) for i in by_user[u]]
                du.append(macro_recall([rows[a][i] for i in pick], classes) - macro_recall([rows[b][i] for i in pick], classes))
            m["pairs"][f"{a} - {b}"] = {"diff": p["diff"], "se_formula": p["se"], "se_boot_steps": statistics.pstdev(ds),
                                        "se_boot_users": statistics.pstdev(du), "discordant": p["discordant"]}
        out["metrics"][name] = m
    return out


def render_noise(r: dict) -> str:
    L = [f"**{r['label']}.** {r['steps']} steps, {r['users']} users. True steps per class: "
         + ", ".join(f"{c} {k}" for c, k in r["class_counts"].items()) + ".", ""]
    for name, m in r["metrics"].items():
        L += [f"Macro recall over {name} ({len(m['classes'])}): "
              + ", ".join(f"{b} {v:.1%}" for b, v in m["baselines"].items()) + ".",
              "One step changing moves the metric by: " + ", ".join(f"{c} {v:.1%}" for c, v in m["one_step_moves"].items()) + ".", "",
              "| Pair | Difference | Paired SE (formula) | Bootstrap over steps | Bootstrap over users | Steps that differ |",
              "|---|---|---|---|---|---|"]
        L += [f"| {k} | {p['diff']:+.1%} | {p['se_formula']:.1%} | {p['se_boot_steps']:.1%} | {p['se_boot_users']:.1%} | "
              f"{p['discordant']:.0%} |" for k, p in m["pairs"].items()]
        L += ["", "Paired SE if a share of steps changes between two prompts with no net gain: "
              + ", ".join(f"{q:.0%} change: {v:.1%}" for q, v in m["by_discordance"].items()) + ".", ""]
    return "\n".join(L)


# =============================================================================================== CLI


def _tuning_entries(data_dir=None) -> tuple[list[dict], dict]:
    from ecosim.evaluation import opera_replay as R
    s = R.load_sample(data_dir)
    return s["tuning"], s


def _read_rows(path: str) -> list[dict]:
    return [json.loads(ln) for ln in Path(path).read_text().splitlines() if ln.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dry-run", help="build every candidate's prompt for the tuning sample; no model call")
    d.add_argument("--workers", type=int, default=4, choices=range(0, 5))
    d.add_argument("--limit", type=int, default=None, help="only the first N steps (a quick check)")
    d.add_argument("--json", default=None, help="also write the numbers here (aggregates only)")
    sub.add_parser("noise", help="the selection metric's standard error on the tuning sample, from the baselines")
    c = sub.add_parser("decide", help="apply the selection rule to finished tuning-user runs")
    c.add_argument("--run", action="append", default=[], metavar="MODEL:VARIANT=ROWS", help="a full pass (339 steps)")
    c.add_argument("--smoke", action="append", default=[], metavar="MODEL:VARIANT=ROWS", help="a smoke run (a few steps)")
    c.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "dry-run":
        entries, _ = _tuning_entries()
        r = dry_run(entries[: a.limit] if a.limit else entries, workers=a.workers)
        print(render_dry_run(r))
        if a.json:
            Path(a.json).write_text(json.dumps(r, indent=1))
        return 0
    if a.cmd == "noise":
        entries, s = _tuning_entries()
        print(render_noise(noise(entries, _bl.BaselineFit.from_dict(s["baseline_fit"]))))
        return 0
    entries, _ = _tuning_entries()
    keys = {e["key"] for e in entries}

    def parse(specs):
        out: dict[str, dict[str, list[dict]]] = {}
        for spec in specs:
            left, path = spec.split("=", 1)
            model, pv = left.split(":", 1)
            out.setdefault(model, {})[pv] = _read_rows(path)
        return out

    runs, smoke = parse(a.run), parse(a.smoke)
    for by in list(runs.values()) + list(smoke.values()):
        for pv, rows in by.items():
            if not {r["key"] for r in rows} <= keys:
                print(f"refusing: a {pv} file holds steps outside the tuning sample")
                return 2
    for model, by in runs.items():
        for pv, rows in by.items():
            if {r["key"] for r in rows} != keys:
                print(f"refusing: {model} {pv} is not a complete pass ({len(rows)} of {len(keys)} steps); "
                      "pass it with --smoke, or finish the run")
                return 2
    s = select(runs, smoke, sample_keys=keys)
    print(render_select(s))
    if a.json:
        Path(a.json).write_text(json.dumps(s, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
