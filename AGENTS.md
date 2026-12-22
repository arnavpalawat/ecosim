# Instructions for every coding agent in this repo

These instructions are for Claude Code, Codex, and any other agent that edits `ecosim`. `CLAUDE.md` only imports this
file, so this file is the one to edit.

## What this is

`ecosim` is an LLM-driven, agent-based simulation of shoppers on real e-commerce store pages. Simulated people
(persona + mental state + an LLM that picks the next action) shop a page in a headless browser. A crowd of them runs on
page version A and version B, and the scorer says which version does better and where people drop off.

**The plan is `docs/plan.md`.** Every piece of work is a numbered micro-phase there, with its dependencies, its
done-when tests and its context plan. Don't start a micro-phase whose dependencies aren't done.

## Start of every session

1. Run `python3 tools/ctx.py brief`. Claude Code runs it automatically at session start. It shows the project
   summary, the module map, decisions, active file claims, and recent handoffs.
2. Find your micro-phase in `docs/plan.md` and read its **Context** line.

## Working alongside other agents

Several agents may edit this repo at the same time, each in its own git worktree. Shared context lives in
`.context/` in the main checkout. It is **local and never committed**. `ctx` finds it from any worktree.

- **Claim before editing:** `python3 tools/ctx.py claim --as <agent-id> <paths...>`. If a path is claimed by another
  agent, don't edit it; pick other work or ask the human.
- **Agent id:** Claude Code is told its id at session start (`claude-<8 chars>`). Other agents use
  `<tool>-<branch>`, e.g. `codex-phase-1-browser`. Or set `CTX_AGENT`.
- **Record decisions** that later work depends on: `python3 tools/ctx.py decide --as <id> "<title>"` (body on stdin).
- **Finish with a handoff:** `python3 tools/ctx.py handoff --as <id>` (body on stdin): what changed, branch, commit,
  the contract later phases can rely on, open tensions, next step. Then `python3 tools/ctx.py release --as <id>`.
- Update `.context/topology.md` when you add a module or change a contract.

## Hard rules

- **Don't copy ShopMind code** (its repo has no licence). Rebuild from the paper's design and write everything fresh.
- **OPeRA is research-only:** benchmarks only, never ship a model trained on it, label every OPeRA number, and ask the
  human before downloading it.
- **No writes to live stores.** Mock stores and local copies only.
- **No secrets** in code, commits, logs or handoffs. Keys come from environment variables. Don't read `.env*` files.
- **Page edits must be visible to humans:** no hidden text aimed at agents, no invented facts.
- **Stay in scope:** if a change needs files outside your micro-phase, say so and ask before crossing over.

## Git

- Work on a branch per micro-phase lane (`phase-N/<id>-<slug>`) in its own worktree.
- **Commit every small working feature**, not one commit per micro-phase. Several commits per micro-phase is
  normal. Use imperative messages that say what and why, and end each with the micro-phase id, e.g. `(1.2)`.
- **Merge queue** (the human asked for faster orchestration on 2026-12-22; this replaces "push every commit to
  `origin/main`"). With many lanes, every lane running the whole suite before every push saturated the machine, and
  pushes kept losing races.
  - **Lanes never push to `main`.** Before each commit, run **only the test files for the code you touched**
    (`python3 -m pytest -q -p no:asyncio <those files>`), including their slow tests. Then push to your own branch:
    `git push --force-with-lease origin HEAD:<your-branch>`. Rebase onto `origin/main` when you start, and again
    before your final push.
  - **The lead integrates.** When a lane hands off, the lead merges its branch into an integration branch together
    with other finished lanes, runs the **quick suite** once (`python3 -m pytest -q -p no:asyncio -m "not slow"`),
    and pushes `main`. If your lane breaks the integration run, the lead sends it back to you.
  - **Full suite at every stopping point** (the end of a wave, and always before any model run), run by the lead
    on `main`, with the numbers reported to the human.
  - Mark browser-heavy tests `@pytest.mark.slow` (or `pytestmark = pytest.mark.slow`).
  - Don't run the whole suite in a lane, and don't start heavy CPU jobs (full-dataset conversions, many-process
    runs) without the lead's go-ahead. Never run more than one pytest process at a time in a lane.
- Never commit half-done work to make a push. Never force-push `main`.
- Don't open PRs unless the human asks.
- Stop and report to the human at the end of each phase and at every gate (G1–G5 in the plan).

## Layout

| Path | What |
|---|---|
| `ecosim/` | The Python package (simulator code) |
| `tests/` | pytest tests (`python3 -m pytest`) |
| `tools/ctx.py` | Context-sharing CLI (spec: `docs/ctx.md`) |
| `docs/` | Plan, specs, pre-registration (committed) |
| `results/` | Run outputs and reports (committed) |
| `.context/` | Local shared agent context (not committed) |
