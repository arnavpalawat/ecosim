#!/usr/bin/env python3
"""Test 1 (OPeRA step prediction) from the command line (micro-phase 5.4). Runbook: docs/test1.md.

    python ecosim_replay.py sample                                   # build data/opera/test1_sample.json (about 85 s, CPU)
    python ecosim_replay.py run --model qwen3-8b --variant full --sample tuning --limit 50 \\
        --allocation test1-dev --dev                                 # a tiny dev run on tuning users (labelled dev)
    python ecosim_replay.py run --model qwen3-8b --variant full --sample test --allocation test1-runs \\
        --prompt-commit <hash>                                       # the real run: <hash> is HEAD, prompt files clean
    python ecosim_replay.py score --sample tuning --models qwen3-8b  # tables, baselines, decision rule

The model is served by an OpenAI-compatible endpoint: ECOSIM_LLM_BASE_URL, ECOSIM_LLM_MODEL, ECOSIM_LLM_API_KEY.
``--model`` is only the label used in file names (``results/test1/<label>-<variant>.jsonl``). The key is never
printed. OPeRA is research data: result rows hold ids, types and numbers only.
"""
from __future__ import annotations

import argparse
import json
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


def _git_full() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
                              cwd=ROOT).stdout.strip() or None
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _results_dir(sample: str, override: str | None = None) -> Path:
    """Where the per-step rows and sidecars live. ``--results-dir`` moves them (a rehearsal with fake models must not
    write into the repo's ``results/``); ``run`` and ``score`` must then be given the same directory."""
    return Path(override) if override else ROOT / "results" / ("test1" if sample == "test" else "test1-dev")


def cmd_sample(a) -> int:
    s = R.build_sample(loader.split())
    print(json.dumps(s["counts"], indent=1))
    print(f"hash {s['hash']}\nwrote {loader.default_data_dir() / 'test1_sample.json'}")
    return 0


def _commit_for(a) -> str | None:
    """The prompt commit of this invocation: the one given, or HEAD for a dev run."""
    return a.prompt_commit or (_git_short() if a.dev else None)


def cmd_prepare(a) -> int:
    """Build the prepared prompts and write them under the data directory: no model, no GPU. Run it before the
    server is deployed or woken, so `run` starts its requests within seconds."""
    s = R.load_sample()
    entries = R.limit_sample(s[a.sample], a.limit)
    commit = _commit_for(a)
    if not commit:
        print("refusing: pass --prompt-commit, or --dev to use HEAD")
        return 2
    if not a.dev:
        try:
            R.verify_frozen_prompt(commit, ROOT)
        except ValueError as e:
            print(f"refusing: {e}")
            return 2
    names = a.prompt_variant or [R.PROMPT_VARIANT]
    for v in a.variant:
        _, failed, info = R.ensure_prepared(entries, variant=v, prompt_variants=names, sample_hash=s["hash"],
                                            prompt_commit=commit, workers=a.prep_workers, rebuild=a.rebuild,
                                            repo_root=ROOT)
        print(json.dumps({"variant": v, "steps": len(entries), "built": info["prompts_built"],
                          "already_there": info["prompts_from_cache"], "seconds": round(info["prep_seconds"], 1),
                          "sessions_failed": len(failed), "peak_rss_mb_worker": info["peak_rss_mb_worker"]}))
        if failed:
            print("not written: some sessions could not be prepared")
            return 1
    print(f"prepared prompts are under {loader.default_data_dir() / 'prepared'} (local OPeRA-derived data: never commit)")
    return 0


def _thinking_check() -> bool:
    """scripts/verify_thinking_off.py against the server in the environment: True on PASS."""
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "verify_thinking_off.py")], capture_output=True, text=True)
    print((r.stdout or "").strip()[-600:])
    return r.returncode == 0


def cmd_run(a) -> int:
    s = R.load_sample()
    entries = R.limit_sample(s[a.sample], a.limit)
    names = a.prompt_variant or [R.PROMPT_VARIANT]
    if a.limit is not None and not a.dev:
        print("refusing to run: --limit makes a subset, which is a dev run (add --dev)")
        return 2
    if a.dev and a.sample == "test":
        print("refusing to run: --dev is for tuning users; test users run only under a frozen prompt commit")
        return 2
    if not a.dev and (names != [R.PROMPT_VARIANT] or a.smoke):
        print(f"refusing to run: outside --dev only the frozen prompt variant ({R.PROMPT_VARIANT}) runs, with no "
              "--smoke; a --prompt-variant override is prompt development (tuning users, --dev)")
        return 2
    if a.out and len(names) > 1:
        print("refusing to run: --out names one file; give one --prompt-variant or drop --out")
        return 2
    commit = _commit_for(a)
    if not commit:
        print("refusing to run: pass --prompt-commit (the frozen prompt's git hash, recorded in PREREGISTRATION section 9 "
              "first), or --dev for a development run on tuning users")
        return 2
    if not a.dev:
        try:
            R.verify_frozen_prompt(commit, ROOT)
        except ValueError as e:
            print(f"refusing to run: {e}")
            return 2
    try:
        cfg = Config.from_env()
        llm = Client(cfg)
        warm_llm = Client(cfg, timeout=300.0, deadline_s=600.0) if a.warm else None  # a cold start can take minutes
    except LLMConfigError as e:
        print(f"refusing to run: {e}")
        return 2
    rd = _results_dir(a.sample, a.results_dir)
    meter = Meter()
    try:
        res = R.run_passes(entries, llm=llm, model=a.model, variant=a.variant, prompt_variants=names, results_root=rd,
                           out_path=a.out, concurrency=a.concurrency, meter=meter, allocation=a.allocation,
                           prompt_commit=commit, allow_low_concurrency=a.limit is not None and a.limit < 16,
                           gpu_type=a.gpu_type, dev=a.dev, repo_root=ROOT, prep_workers=a.prep_workers,
                           subset_limit=a.limit, rebuild=a.rebuild_prompts, warm_llm=warm_llm,
                           gate_keep_usd=a.gate_keep_usd, smoke=a.smoke,
                           thinking_check=_thinking_check if a.verify_thinking_off else None,
                           gpu_usd_per_second=(a.gpu_usd_per_hour / 3600.0 if a.gpu_usd_per_hour is not None
                                               else meter.prices.gpu_usd_per_second()),
                           sample_hash=s["hash"], code_commit=_git_full(), sample_name=a.sample, log=print)
    except (ValueError, R.StaleCache) as e:
        print(f"refusing to run: {e}")
        return 2
    code = 0
    for kind, summaries in (("smoke", res["smoke"]), ("pass", res["passes"])):
        for summary in summaries:
            print(kind, json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in summary.items()
                                    if k != "failures"}))
            if summary["retry_transport"] or summary["never_attempted"]:
                print(f"this run tried {summary['never_attempted']} steps never attempted and {summary['retry_transport']} "
                      "steps whose earlier call failed in transport")
            if summary["transport_failed"]:
                print(f"{summary['transport_failed']} steps failed in transport again; their rows count as wrong. "
                      "Run again to retry them.")
            if summary.get("uncounted_sleep_seconds"):
                print(f"WARNING: this machine slept {summary['uncounted_sleep_seconds']:.0f}s during the inference window. "
                      "The GPU was billed for it but the budget clock did not count it: rule 4 will not use this run's "
                      "cost. Run under `caffeinate -i`.")
            for f in summary["failures"][:5]:
                print("failure:", f)
            if kind == "pass":
                print(f"wrote {summary['out_path']}")
                if summary["remaining"]:
                    code = 1
    if res["skipped"]:
        print(f"NOT RUN: {', '.join(res['skipped'])}")
    t = meter.totals()[a.allocation]
    print(f"allocation {a.allocation}: spent ${t['spent']:.4f} of ${t['cap']:.2f}, remaining ${t['remaining']:.4f}")
    if res["stopped"]:
        left = sum(p["remaining"] for p in res["passes"][-1:])
        print(f"STOPPED: {res['stopped']}; {left} steps remain. Report it; do not raise the cap.")
        return 3
    return code


def cmd_score(a) -> int:
    s = R.load_sample()
    entries = s[a.sample]
    rd = _results_dir(a.sample, a.results_dir)
    models, meta = {}, {}
    for m in a.models:
        path = R.default_out_path(m, "full", rd, a.prompt_variant)
        mp = path.with_suffix(".meta.json")
        if mp.exists():
            meta[m] = json.loads(mp.read_text())
        rows = R.load_rows(path)
        if not rows:
            print(f"no rows for {m}")
            return 2
        models[m] = rows
    limits = {m.get("subset_limit") for m in meta.values()}
    if len(limits) > 1:
        print(f"refusing to score: the models were run on different subsets ({len(limits)} different limits)")
        return 2
    entries = R.limit_sample(entries, limits.pop() if limits else None)
    base = bl.baseline_rows(entries, bl.BaselineFit.from_dict(s["baseline_fit"]), seed=s["seed"])
    b4_label = a.b4_model or (a.models[0] if len(a.models) == 1 else None)
    b4 = None
    if b4_label:
        path = R.default_out_path(b4_label, "no_persona", rd, a.prompt_variant)
        rows = R.load_rows(path)
        if rows:
            base["B4"] = rows
            mp = path.with_suffix(".meta.json")
            b4 = {"model": b4_label, "meta": json.loads(mp.read_text()) if mp.exists() else None}
    try:
        sc = R.score_replay(models, base, n_boot=a.n_boot, n_perm=a.n_perm, meta_by_model=meta, sample=entries,
                            sample_hash=s["hash"], allow_dev=a.sample == "tuning", b4=b4,
                            survey_users=R.survey_user_ids(), sample_name=a.sample, code_commit=_git_full())
    except R.IncompleteRun as e:
        print(e)
        return 2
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
    r.add_argument("--dev", action="store_true",
                   help="development run on tuning users: skips the HEAD / clean-prompt check, is labelled dev in the "
                        "sidecar and cannot be scored as Test 1")
    r.add_argument("--prep-workers", type=int, default=4, choices=range(0, 5),
                   help="processes that build the prompts before the timed inference window (0-4, default 4)")
    r.add_argument("--out", default=None)
    r.add_argument("--results-dir", default=None, help="directory for the rows and sidecar (default: results/test1 or "
                                                       "results/test1-dev in the repo)")
    r.add_argument("--prompt-variant", nargs="+", default=None, choices=list(R.PROMPT_VARIANTS), metavar="NAME",
                   help=f"prompt variant(s), one pass each in this order (default and the only one outside --dev: the "
                        f"frozen {R.PROMPT_VARIANT}); prompts for all of them are built once, before any request")
    r.add_argument("--warm", action="store_true",
                   help="send one small request first and wait for it (pays the cold start outside the inference window)")
    r.add_argument("--gate-keep-usd", type=float, default=None,
                   help="before each pass after the first: skip the rest unless spent + 1.3 x (the last pass's "
                        "inference dollars + this amount) fits the allocation")
    r.add_argument("--smoke", type=int, default=None, metavar="N",
                   help="dev: first run the first two prompt variants on N steps each, into <results>/smoke/")
    r.add_argument("--verify-thinking-off", action="store_true",
                   help="run scripts/verify_thinking_off.py after the warm-up and stop on FAIL")
    r.add_argument("--rebuild-prompts", action="store_true", help="ignore prepared-prompt files and build again")
    r.set_defaults(fn=cmd_run)
    q = sub.add_parser("prepare", help="build the prepared prompts on disk: no model, no GPU (do it before deploying)")
    q.add_argument("--sample", choices=["test", "tuning"], required=True)
    q.add_argument("--variant", nargs="+", choices=["full", "no_persona"], default=["full"])
    q.add_argument("--prompt-variant", nargs="+", default=None, choices=list(R.PROMPT_VARIANTS), metavar="NAME")
    q.add_argument("--limit", type=int, default=None)
    q.add_argument("--prompt-commit", default=None)
    q.add_argument("--dev", action="store_true", help="use HEAD as the commit and skip the frozen-prompt check")
    q.add_argument("--prep-workers", type=int, default=4, choices=range(0, 5))
    q.add_argument("--rebuild", action="store_true", help="build again even if the files are there (or stale)")
    q.set_defaults(fn=cmd_prepare)
    c = sub.add_parser("score", help="tables, baselines and the decision rule from the result files")
    c.add_argument("--sample", choices=["test", "tuning"], default="test")
    c.add_argument("--models", nargs="*", default=[], help="labels whose <label>-full.jsonl to score")
    c.add_argument("--b4-model", default=None, help="label whose <label>-no_persona.jsonl is B4 (default: the only model)")
    c.add_argument("--n-boot", type=int, default=10000)
    c.add_argument("--n-perm", type=int, default=10000)
    c.add_argument("--out", default=None)
    c.add_argument("--results-dir", default=None, help="where `run` wrote the rows (default: as for `run`)")
    c.add_argument("--prompt-variant", default=R.PROMPT_VARIANT, choices=list(R.PROMPT_VARIANTS),
                   help="which prompt variant's files to score (one; a score never mixes them)")
    c.set_defaults(fn=cmd_score)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
