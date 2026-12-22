#!/usr/bin/env python3
"""Test 1 (OPeRA step prediction) from the command line (micro-phase 5.4). Runbook: docs/test1.md.

    python ecosim_replay.py sample                                   # build data/opera/test1_sample.json (about 85 s, CPU)
    python ecosim_replay.py run --model qwen3-8b --variant full --sample tuning --limit 50 \\
        --allocation test1-dev                                       # a tiny dev run on tuning users
    python ecosim_replay.py run --model qwen3-8b --variant full --sample test --allocation test1-runs \\
        --prompt-commit <hash>                                       # the real run (the hash is in section 9 first)
    python ecosim_replay.py score --sample tuning --models qwen3-8b  # tables, baselines, decision rule

The model is served by an OpenAI-compatible endpoint: ECOSIM_LLM_BASE_URL, ECOSIM_LLM_MODEL, ECOSIM_LLM_API_KEY.
``--model`` is only the label used in file names (``results/test1/<label>-<variant>.jsonl``). The key is never
printed. OPeRA is research data: result rows hold ids, types and numbers only.
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

from ecosim.evaluation import baselines as bl
from ecosim.evaluation import opera_replay as R
from ecosim.infrastructure.llm_client import Client, Config, LLMConfigError
from ecosim.infrastructure.spend import Meter
from ecosim.profile import opera_loader as loader

ROOT = Path(__file__).resolve().parent


def _git_short() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True,
                              cwd=ROOT).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def _results_dir(sample: str) -> Path:
    return ROOT / "results" / ("test1" if sample == "test" else "test1-dev")


def cmd_sample(a) -> int:
    s = R.build_sample(loader.split())
    print(json.dumps(s["counts"], indent=1))
    print(f"hash {s['hash']}\nwrote {loader.default_data_dir() / 'test1_sample.json'}")
    return 0


def cmd_run(a) -> int:
    s = R.load_sample()
    entries = s[a.sample]
    if a.limit is not None:
        pick = set(random.Random(0).sample(range(len(entries)), min(a.limit, len(entries))))
        entries = [e for i, e in enumerate(entries) if i in pick]
    commit = a.prompt_commit
    if not commit and a.sample == "tuning":
        commit = _git_short()
    if not commit:
        print("refusing to run: pass --prompt-commit (the frozen prompt's git hash, recorded in PREREGISTRATION section 9 first)")
        return 2
    try:
        llm = Client(Config.from_env())
    except LLMConfigError as e:
        print(f"refusing to run: {e}")
        return 2
    out = Path(a.out) if a.out else R.default_out_path(a.model, a.variant, _results_dir(a.sample))
    meter = Meter()
    summary = R.run_replay(entries, llm=llm, model=a.model, variant=a.variant, out_path=out,
                           concurrency=a.concurrency, meter=meter, allocation=a.allocation, prompt_commit=commit,
                           allow_low_concurrency=a.limit is not None and a.limit < 16, gpu_type=a.gpu_type,
                           gpu_usd_per_second=(a.gpu_usd_per_hour if a.gpu_usd_per_hour is not None
                                               else meter.prices.gpu_usd_per_hour) / 3600.0,
                           sample_hash=s["hash"])
    t = meter.totals()[a.allocation]
    print(json.dumps({k: v for k, v in summary.items() if k != "failures"}))
    for f in summary["failures"][:5]:
        print("failure:", f)
    print(f"allocation {a.allocation}: spent ${t['spent']:.4f} of ${t['cap']:.2f}, remaining ${t['remaining']:.4f}")
    print(f"wrote {out}")
    if summary["stopped"]:
        print(f"STOPPED: {summary['stopped']}; {summary['remaining']} steps remain. Report it; do not raise the cap.")
        return 3
    return 0 if summary["remaining"] == 0 else 1


def cmd_score(a) -> int:
    s = R.load_sample()
    entries = s[a.sample]
    keys = {e["key"] for e in entries}
    rd = _results_dir(a.sample)
    models, meta = {}, {}
    for m in a.models:
        mp = R.default_out_path(m, "full", rd).with_suffix(".meta.json")
        if mp.exists():
            meta[m] = json.loads(mp.read_text())
        rows = [r for r in R.load_rows(R.default_out_path(m, "full", rd)) if r["key"] in keys]
        if not rows:
            print(f"no rows for {m}")
            return 2
        models[m] = rows
    base = bl.baseline_rows(entries, bl.BaselineFit.from_dict(s["baseline_fit"]), seed=s["seed"])
    b4 = a.b4_model or (a.models[0] if len(a.models) == 1 else None)
    if b4:
        rows = [r for r in R.load_rows(R.default_out_path(b4, "no_persona", rd)) if r["key"] in keys]
        if rows:
            base["B4"] = rows
    sc = R.score_replay(models, base, n_boot=a.n_boot, n_perm=a.n_perm,
                        merge_counts=s["counts"][a.sample]["pool_by_type"] or None, meta_by_model=meta)
    md = R.render_markdown(sc, title=f"Test 1 report ({a.sample} users)")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(md)
        Path(a.out).with_suffix(".json").write_text(json.dumps(sc, indent=1, default=str))
        print(f"wrote {a.out}")
    else:
        print(md)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sample", help="build the pre-registered sample").set_defaults(fn=cmd_sample)
    r = sub.add_parser("run", help="replay a sample through a model (resumes if the output file exists)")
    r.add_argument("--model", required=True, help="label for file names, e.g. qwen3-8b")
    r.add_argument("--variant", choices=["full", "no_persona"], default="full")
    r.add_argument("--sample", choices=["test", "tuning"], required=True)
    r.add_argument("--limit", type=int, default=None, help="a tiny dev run: N steps drawn at random (seed 0)")
    r.add_argument("--allocation", required=True, choices=["test1-dev", "test1-runs", "reserve"])
    r.add_argument("--concurrency", type=int, default=32)
    r.add_argument("--prompt-commit", default=None, help="git hash of the frozen prompt (required for --sample test)")
    r.add_argument("--gpu-type", default="H100", help="recorded in the run sidecar")
    r.add_argument("--gpu-usd-per-hour", type=float, default=None,
                   help="GPU price for rule 4's measured cost (default: the meter's, ECOSIM_GPU_USD_PER_HOUR)")
    r.add_argument("--out", default=None)
    r.set_defaults(fn=cmd_run)
    c = sub.add_parser("score", help="tables, baselines and the decision rule from the result files")
    c.add_argument("--sample", choices=["test", "tuning"], default="test")
    c.add_argument("--models", nargs="*", default=[], help="labels whose <label>-full.jsonl to score")
    c.add_argument("--b4-model", default=None, help="label whose <label>-no_persona.jsonl is B4 (default: the only model)")
    c.add_argument("--n-boot", type=int, default=10000)
    c.add_argument("--n-perm", type=int, default=10000)
    c.add_argument("--out", default=None)
    c.set_defaults(fn=cmd_score)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
