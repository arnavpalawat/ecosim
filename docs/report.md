# The rung-0 go/no-go report (micro-phase 4.5)

Code: `ecosim/evaluation/report.py`; command line: `ecosim_report.py`; tests: `tests/evaluation/test_report.py`.
This file is the spec, the fixed wording and the decision table. **All of it was written before either paid test
ran**, so no sentence in the report can be shaped by a result. Rules: `docs/PREREGISTRATION.md`.

## The command

```
python3 ecosim_report.py
```

With no arguments it reads `results/test1/report.json`, `results/test2/report.json`, every
`results/test2/checker-*.json`, the main checkout's spend ledger, `docs/PREREGISTRATION.md` and (if it exists)
`docs/frozen_prompt.json`, and writes `results/rung0-report.md` and `results/rung0-report.json`. Each path has a flag
(`--test1`, `--test1-sidecars`, `--test2`, `--checker`, `--ledger`, `--prereg`, `--frozen-prompt`, `--out`). No model
call, no browser. Exit 0 when a report was written (whatever its verdict), 2 when the inputs were refused (nothing is
written).

Test 1's `report.json` is written by `ecosim_replay.py score --sample test --models ... --b4-model <pick> --out
results/test1/report.md`. Test 1's run sidecars (`results/test1/<model>-full.meta.json`, local only) are read from the
same directory when present: they give the served model id, the restart count and the dev and stopped flags.

## What the generator does, and does not do

- It **reads the scorers' verdicts**. It computes no statistic, re-tests nothing and has no thresholds of its own.
  Arithmetic is limited to cost (dollars per session divided by steps per session; the one-comparison projection).
- It copies fields by name. Nothing is passed through, so user ids, session ids, persona ids, goal texts and command
  lines in the inputs cannot reach the report. Aggregates only.
- Every OPeRA-derived table and line carries the section 6 OPeRA label; every mock-store one the mock-store label.

## Section 1 of the report: the verdict

One line per pre-registered criterion, each **MET**, **NOT MET** or **NOT RUN**, with the number, its interval and the
scorer's own words.

| Line | Criterion | Gates the overall line | Read from |
|---|---|---|---|
| T1.1 | Test 1 rule 1: a model beats both B1 and B3 on macro recall (Holm) | yes | `decision.usable_tests`, `usable` |
| T1.2 | Rule 2: the best usable model | no (a step toward the pick) | `decision.best` |
| T1.3 | Rule 3: eligible models (non-inferior to best) | no (a step toward the pick) | `decision.noninferiority`, `eligible` |
| T1.4 | Rule 4: the pick, cheapest eligible by measured $/step | yes | `decision.pick`, `usd_per_step`, `cost_problems` |
| T1.5 | Rule 5: the persona check against B4 | **no** | `decision.persona_check` |
| T2.1 to T2.5 | Test 2 go criteria 1 to 5 | yes | `scorer.results.go.criteria`, and each result behind it |

Rule 5 is reported, not gated on: when it is NOT MET the pre-registration says to report that personas didn't help on OPeRA, not to stop. Rule 6 (free-running sessions on tuning users) is optional and descriptive; the report does not read
it.

**MET / NOT MET** is the scorer's own `passed` (or `usable`, `pick`, `keep_persona`). **NOT RUN** means the result is
missing, or a result behind the criterion is incomplete (too few pairs) or unusable (more than 5% of sessions errored,
A4), which the pre-registration says is never interpreted. That holds even where the scorer's count is already
decided (two defects pass and the third is incomplete: T2.3 is NOT RUN).

**The overall line:**

- **INCOMPLETE** if anything is missing, incomplete, development-labelled or re-drawn. The full list:
  no Test 1 report, no Test 2 report, no checker report, no spend ledger; Test 1 labelled `dev`, or with no `dev` field,
  or with a number of models other than two, or scored on a number of users other than 44 (A1), or with dropped steps,
  or with no prompt commit, or with rule 4 or rule 5 not applied, or a run sidecar that says dev or stopped; Test 2 with
  a status other than `complete`, an incomplete stage, a re-drawn stage, any `dev` label, or a go criterion that is NOT
  RUN; a checker run that was stopped.
- Two **pre-registered stops are not "incomplete"**, because the pre-registration itself says to stop: Test 1 finds no
  usable model (rules 2 to 5 and Test 2 are then NOT RUN by design); 4a does not pass (criteria 2 to 4 and the checker
  are then NOT RUN by design). Both give NO-GO.
- Otherwise **GO** if every gating line is MET, else **NO-GO**, naming the lines that are NOT MET.

The fixed sentences:

- GO: every pre-registered criterion is met (Test 2 go criteria 1 to 5; Test 1 rules 1 and 4). This is the criteria's result, not the decision.
- NO-GO: at least one pre-registered criterion is not met.
- INCOMPLETE: this report cannot give a go. A missing, incomplete, development-labelled or re-drawn stage is never a go, whatever the criteria that did run say.

Each is followed by the pre-registration's own sentence: "The human makes the go/no-go call with the report."

The checker tier is shown under the verdict with section 5's sentence. Its numbers change no line.

## Refusals (exit 2, nothing written)

1. Test 1's models ran under more than one prompt commit.
2. Test 2's session records name more than one model or prompt commit, or differ from the run's configured model or
   prompt commit.
3. Test 1's prompt commit and Test 2's prompt commit are not the same commit (one hash a prefix of the other).
4. Test 2's model is not Test 1's pick: neither the pick's label nor a served model id in the pick's run sidecar.
5. `docs/frozen_prompt.json` exists and its commit is not the prompt commit of Test 1 or of Test 2 (or names none).
6. Test 2's go/no-go block does not hold exactly criteria 1 to 5, contradicts its own overall line, or marks a
   criterion passed whose result is missing.
7. Test 1 was scored with an alpha, margin or level other than the pre-registered 0.05, 0.03 and 0.975.
8. An input does not carry its label (not a Test 1 or Test 2 output), or the pre-registration's amendment headings do
   not parse as A1 to A6 or more, in order.

Not refused, but flagged under Deviations: uncommitted code during a Test 2 invocation, invocations under different
code commits, a baseline other than 500 personas, concurrency below 16, a goals-file hash that differs from the
baseline's, a checker whose crowd-model label is not Test 2's model.

## Section 2: what each result does and doesn't show (fixed wording)

Reproduced verbatim from the pre-registration (a test compares each with the file): the two labels of section 6; the
six limits of section 7; section 8; section 1's sentences on Q1 and on real A/B outcomes; section 4d's sentence on
personas; section 5 on the checker. And from `docs/plan.md`, the three "What not to claim" lines. Sections 6 and 7
still say 51 shoppers and 41 test users; they are reproduced as written, with this note and A1's correction:
"Section 6 and section 7 are reproduced as written (51 shoppers, 41 test users). Amendment A1 corrected the counts after the download:"

This report's own sentences:

- **Test 1 shows:** How often the model names the type of a recorded shopper's next action when it is given that shopper's survey persona, their true earlier actions and the true page, compared with trivial baselines, and which candidate model does that at the lowest measured cost.
- **Test 1 does not show:** That sessions the simulator runs on its own look like real sessions, that the result holds outside Amazon or outside these shoppers, or anything about A/B outcomes.
- **Test 2 shows:** Whether the simulated crowd on one mock store agrees with itself when nothing changes, moves in the expected direction when a defect is planted, and stays put under edits that keep the meaning.
- **Test 2 does not show:** That the crowd behaves like real shoppers, that the sizes of its effects are right, or that its verdict on any real edit would match real visitors. No human data is used.
- **The checker shows:** How often a stronger model picks the same action, or reaches the same ending, as the crowd model on a sample of the logged sessions.
- **The checker does not show:** That either model is right. Two models can share a bias. It changes no verdict in this report.

And, in bold in every report:

> Neither Test 1 nor Test 2 shows that this tool predicts real customers' preferences. Test 1 scores single next-step predictions against recorded sessions of Amazon shoppers. Test 2 has no human data at all. Neither compares a simulated A/B verdict with a real one.

## Section 3: deviations

- Every amendment, one line each, parsed from the `### A<n> (<date>): <title>` headings of section 9.
- Every invocation of the Test 2 runner from its run log: time, stages, model, prompt commit, baseline size,
  concurrency, code commit, dirty flag, dev flag, result.
- Development runs and re-drawn stages (each also makes the overall line INCOMPLETE).
- What the scorers and run records flagged: per Test 1 model, the invalid-output, transport-failure and re-send
  shares (A6), pages cut by the token cap, and restarts; merged classes; per Test 2 edit, underpowered, pipeline check,
  low exposure, unusable, incomplete, wrong direction, dropped and unpaired pairs; the step-cap warning; the scorer's
  "not run" list; checker sessions that raised or left the logged path.

## Section 4: cost

- Spend, open reservations and what is left for each section 0 allocation and for the $20 cap, from the ledger (read
  only; the sums are the meter's own rule). Spend over a cap, or in an allocation that is not pre-registered, is
  marked.
- Cost per step per model: Test 1's measured GPU dollars per step (rule 4's figure, the all-in figure and the
  token-price figure); Test 2's ledger GPU dollars per baseline session divided by the mean steps per session; the
  checker's own figure.
- Projected cost of one A/B comparison of 500 pairs on this store and model: 500 fresh sessions at the measured cost
  per session, plus 500 edited re-runs at the cheapest and at the dearest measured cost per edited session. It is
  labelled a projection.

## Section 5: what happens next (the fixed decision table)

The generator selects one row and prints it. It writes no recommendation of its own. **The first matching row wins.**
"Phase 7", "Rung 2", "Rung 3a" and "Rung 3b" are defined in `docs/phase7.md` (its section 7 is the source of these
rows); Phase 6 in `docs/training.md`.

| Row | When | Then |
|---|---|---|
| N0 | The overall line is INCOMPLETE | Finish or re-run exactly what "Why incomplete" lists, then generate this report again. A re-drawn stage needs its cause fixed and recorded first. No go/no-go decision, no Phase 6 and no Phase 7 from this report. |
| S0 | Test 1 rule 1 is NOT MET (no usable model) and Test 2 was not run | Stop and report (pre-registration section 3 rule 1). Test 2 does not run on a model that is not usable. No Phase 7. Phase 6 (LoRA) may be considered: it needs the human's decision, gate G4 and a new amendment first (docs/training.md section 4). |
| S1 | Test 1 rule 1 is NOT MET and at least one Test 2 go criterion is NOT MET; or Test 2 criteria are NOT MET in more than one group (plumbing: 1 or 2; behaviour: 3 or 4; endings: 5) | Stop and reconsider the design (reader, model, or whether a text-based shopper is the right tool) before spending on real people. No Phase 7. |
| S2 | Test 1 rule 1 is NOT MET and Test 2 meets all five go criteria | Rung 3a only (retrospective A/B prediction, no paid traffic), with small k. Phase 6 (LoRA) may be considered: it needs the human's decision, gate G4 and a new amendment first. No Rung 3b. |
| F1 | Test 2 criterion 1 (4a null symmetry) or 2 (mechanical check) is NOT MET | Fix the simulator first (infrastructure: the plumbing or the model backend is unreliable), then re-run Phase 4 under a new amendment. No A/B result is interpreted. No Phase 7. |
| F2 | Test 2 criterion 3 (behavioural defects) or 4 (invariance) is NOT MET | Fix the simulator first (prompt, reader, persona mix), write a new pre-registration, re-run Test 2. No Phase 7. |
| F3 | Test 2 criterion 5 (step-cap warning) is NOT MET and nothing else is | Fix first, or explain the warning to the human: criterion 5 allows that, and the explanation is recorded as a decision before going on. Until then no Phase 7: Rung 2 would fail by construction. |
| G1 | The overall line is GO | The human makes the go/no-go call. On go: start Phase 7 with the smallest first step (Rung 2 on one real page, aggregates only, under its own pre-registration) and look for Rung 3a pairs in parallel. Phase 6 is not called for by this result. |

Lines added to the selected row when they apply:

- Test 2 gave NO-GO, Test 1 made a pick and left more than one eligible model: "Pre-registration section 3 rule 4: the picked model failed Test 2's go criteria and Test 1 left another eligible model, so the next cheapest eligible model goes through Test 2. Section 0 budgeted Test 2 once, so that needs the human and an amendment before it runs."
- Rule 5 is NOT MET: "Pre-registration section 3 rule 5: report that personas didn't help on OPeRA."
- The ledger shows spend over a cap: "Spending is over a pre-registered cap (see Cost). Report it to the human before any further run."

## Gaps in the inputs (what the report cannot say today, and whose file would have to change)

| The pre-registration asks for | Missing field | File (lane) |
|---|---|---|
| "every result records the commit hash it ran under" (section 6) | the code commit and the sample hash in Test 1's `report.json` | `ecosim/evaluation/opera_replay.py`, `score_replay` (Test 1 lane) |
| Test 1 scored on the 44 test users | which sample was scored (`test` or `tuning`); the report checks the user count (44) instead | same |
| "Test 2 runs once, on the picked model" (section 0) | the served model id of each Test 1 model; today only in the local run sidecar, so the report needs `--test1-sidecars` whenever the pick's label is not the served name | same |
| "Every restart is logged" (section 3) | the number of restarts per model; today only in the local sidecar | same |
| development runs are labelled | any `dev` label in Test 2's `report.json`, stage markers or run log (Test 1 has one); the report honours `provenance.dev`, a stage's `dev` and an invocation's `dev` if they appear | `ecosim/evaluation/test2.py` (Test 2 lane) |
| go criterion 5, "or it's explained to the human" | a recorded `warning_explained`; the runner never passes it to `go_no_go`, so with the warning raised criterion 5 can only read NOT MET | `ecosim/evaluation/test2.py`, `ecosim_test2.py` (Test 2 lane) |
| section 6's commit hash, for the checker | the code commit and prompt commit in the checker's report | `ecosim/evaluation/checker.py` (checker lane) |
| rule 4's second sentence (the next cheapest eligible model goes through Test 2) | a second Test 2 run's report; the generator reads one Test 2 and would refuse a model that is not the pick | needs an amendment and a change here |

## Choices made here that the lead should know

- **Rule 5 does not gate.** The pre-registration's consequence for a failed persona check is to report it.
- **A missing checker report or ledger makes the report INCOMPLETE**, although neither can change a verdict: both are
  part of what the pre-registration says is run and reported.
- **"If Test 1 can't run, Test 2 runs on Qwen3-30B-A3B" (section 0) is not handled**: G3 was given, so a missing
  Test 1 is INCOMPLETE.
