# Shopper memory: real behaviour runs (2026-12-22)

**Mock store, simulated shoppers, no human data: prompt development, not a pre-registered result.**

**Outcome: no run passed.** Three runs were made (the $1.00 limit allowed no more). The prompt change before run 2
halved the step-cap share (19 of 20 to 10 of 20) and produced the first `leave` endings (0 to 8), but half the shoppers
still cycle through sections they have seen. A loop guard tried in run 3 did not help and is reverted.

## Setup
- Store `tamsin-hollow`, baseline page (version A), goals from `stores/tamsin-hollow/goals.json`.
- `ecosim_simulate.py --store tamsin-hollow --n 20 --seed 1000 --concurrency 20 --allocation reserve`, temperature 0.7,
  step cap 20. All three runs use seed 1000 (same 20 personas), so runs differ only by the change made.
- Model `Qwen/Qwen3-30B-A3B-Instruct-2507-FP8`, vLLM 0.35.0, 1x H100 on Modal (app `ecosim-vllm`).
- Sanity run before run 1 (1 session, seed 7, `shopper-memory-sanity.jsonl`): the first prompt shows the section ids
  in the page text (`--- [s-0f6e03de] Shop by category [below]`), the first reply scrolled to that id, and every
  `scroll_to` target in the session was an id the page text showed. The session itself looped to the step cap.

## Every run
Criteria were fixed in advance. "Seen" is computed by replaying each session in a browser with the shopper's own
`SeenTracker` (all 60 sessions replayed with matching observation hashes).

| | Run 1 | Run 2 | Run 3 |
|---|---|---|---|
| Change made before it | none (build as merged) | prompt: on-screen text is already read; two code-built lines in the seen block | run 2 plus a loop guard on the step schema |
| `prompt_commit` | ffdcc63 | b4c0ae6 | fa09538 |
| 1. sessions ending in `step_cap` (< 20%) | 95% FAIL | 50% FAIL | 80% FAIL |
| 2a. `scroll_to` share of actions (< 60%) | 73.5% FAIL | 68.0% FAIL | 68.9% FAIL |
| 2b. most scrolls back to a seen section in one session (<= 2) | 18 FAIL | 17 FAIL | 6 FAIL |
| 3. different endings or outcomes (>= 3) | 4 pass | 5 pass | 5 pass |
| 4. different product pages opened (>= 4) | 5 pass | 4 pass | 5 pass |
| 5. steps retried or failed (< 5%) | 0.5% pass | 1.3% pass | 0.0% pass |
| 6. intention differs from previous step (>= 70%) | 40.1% FAIL | 56.1% FAIL | 42.0% FAIL |
| **Run** | **FAIL** | **FAIL** | **FAIL** |

Criterion 2b counts, per session, `scroll_to` steps whose target section (with a heading) had already been in view.
Sections without a heading (header, navigation, footer) are not tracked, so 2b understates run 3 (see below).

## What went wrong, and the changes

**Run 1 (no change).** The shopper writes an intention to read something that is already on screen, copies it the
next turn, and scrolls instead of deciding. Three patterns:
- Cycle through a product page (`s1000-p00016`, goal "a coffee mug"): Description, What's included, breadcrumb, Prices by
  option, four times round, with the intention "Compare the 12 oz Oat and 16 oz Oat options to assess value for
  money" unchanged for 15 steps.
- Ping-pong (`s1000-p00008`): Reviews, product section, Reviews, ... 18 times. With the reviews on screen the
  intention read "Read the reviews to find specific mentions of how the throw looks paired with other bedroom decor".
- `read` on an information page (`s1000-p00019`): on the Returns page, `read` 11 times, intention "Check the returns
  policy to make sure I can return the blanket". Nobody chose `leave` in 392 steps.

**Change before run 2** (`b4c0ae6`, `ecosim/cognition/prompts.py`): the "don't scroll back" rule now starts "What is
on screen (sections marked [in view]) has already been read: record what was found as beliefs and plan what comes
after", and adds "don't repeat an action that changed nothing"; the update rule says the new intention is "what they
do next, having read what is on screen". The seen block gains two code-built lines: `You have looked at every section
of this page.` and, after 3 or more `scroll_to`/`read` actions in a row, `Your last <n> actions only moved around this
page or re-read it; nothing else has happened.` Nothing about how often to buy or leave.

**Run 2.** 8 leave, 2 checkout, 10 step cap; `read` loops are gone (0 `read` actions). The 10 capped sessions still
cycle, e.g. `s1000-p00001`: Description, What's included, breadcrumb, Prices by option, five times round with one
intention for 15 steps, although its prompt said it had looked at every section and that its last n actions only
moved around the page.

**Change before run 3** (`fa09538`, `guard_schema` in `ecosim/policy/llm_policy.py`): the schema no longer offered
`scroll_to` to a text-only section already looked at, or to any section twice within one unbroken run of
scroll/read actions, or `read` straight after `read`.

**Run 3.** Worse on the step cap (16 of 20). The shopper moved its scrolling to what was still allowed: header,
navigation, breadcrumb, footer, then one `select_option`, which reset the guard, and round again (`s1000-p00013`:
Glaze Slate, Glaze Oat, scroll, scroll, scroll, repeated to step 19 with one intention). **The guard is reverted on
the branch tip (`9fea320`)**; the tip behaves as in run 2. With n = 20, temperature 0.7 and the non-reproducibility
below, the 10 vs 16 difference between runs 2 and 3 is not strong evidence that the guard made things worse, only
that it did not fix it.

## Two sessions from the final run (run 3), in plain words
**`s1000-p00017` (18-24, $50-75k, low patience, "just looking around"): left after 6 steps.** Scrolled the home page
to "Shop by category", opened Wall Art, opened the Harbor Lines Art Print, scrolled to its description, thought the
8 x 10 matte version at $24 was within a casual budget but wasn't sure it was worth it unseen, followed the returns
link, and left from the Returns page without adding anything.

**`s1000-p00002` (18-24, $150k+, patient, "two pillows to go with my grey couch"): reached checkout at step 15.**
Found Textiles & Tabletop, opened the Oatfield Linen Pillow, read the description, switched the size to 20 x 20 and
back to 18 x 18, then spent six steps scrolling between the breadcrumb, shipping and the product section with the
same "compare the two sizes" intention, then chose 20 x 20, added to cart and clicked Checkout. It bought one pillow,
not two, and never set the quantity.

## Measurements
| | Run 1 | Run 2 | Run 3 |
|---|---|---|---|
| Steps (calls) | 392 (393) | 309 (310) | 363 (363) |
| Steps per session: min / median / max | 12 / 20 / 20 | 6 / 18.5 / 20 | 6 / 20 / 20 |
| Endings | checkout 1, step_cap 19 | leave 8, checkout 2, step_cap 10 | leave 2, checkout 2, step_cap 16 |
| Sessions that added to cart | 1 | 4 | 1 |
| Actions | scroll 288, click 56, read 32, select 16 | scroll 210, click 75, select 16, leave 8 | scroll 250, click 76, select 28, read 7, leave 2 |
| Tokens per call: prompt / completion | 1,485 / 431 | 1,573 / 434 | 1,597 / 448 |
| Cached share of prompt tokens | 64.1% | 62.6% | 68.4% |
| Latency per call: p50 / p95 | 4.9 s / 5.9 s | 6.0 s / 16.6 s | 6.4 s / 9.3 s |
| GPU seconds charged (warm) | 106.9 | 162.7 | 152.4 |
| Dollars per step, GPU seconds x $0.001192 / steps | $0.00033 | $0.00063 | $0.00050 |

Run 2 started straight after a cold start and had a slow tail (p95 16.6 s). Run 3 shared the GPU with the 5-session
repeat (85 more steps); counting those, it is $0.00041 per step. All-in, cold starts and idle included:
$0.8916 / 1,169 steps = $0.00076 per step.

## Reproducibility
The first 5 sessions of run 3 were run again with the same seeds and code (`shopper-memory-repro.jsonl`):
**0 of 5 reproduced the same action sequence.** First differences at steps 3, 5, 7, 7 and 8; two of the five ended
differently (leave instead of step_cap). Caveat: to stay inside the budget the repeat ran at the same time as run 3
(25 calls in flight instead of 20), so batch composition differed; the 2.5 smoke test found the same thing at
temperature 0.

## Spend and ledger
- Limit $1.00 of GPU time, stop at $0.90. **Spent $0.8916** (748 GPU seconds x $0.001192), counted from each deploy
  to each stop: 318 s (deploy, 109 s cold start, sanity run, run 1) and 430 s (deploy, 69 s cold start, run 2, run 3
  with the repeat).
- Ledger (`reserve`): the runs' GPU clocks booked $0.5555; one `charge_gpu_seconds` row added the cold starts,
  warm-ups and idle time. Rows added by this task sum to $0.8916, difference $0.0000. Reserve is now $1.6245 of $2.50.
- App `ecosim-vllm` stopped; `modal app list` reads `stopped`, 0 tasks; no containers listed.

## Departures from the brief
- **3 runs, not 5, and no confirmation run:** no run passed, and the money ran out.
- **Two bring-ups, not one.** After run 1 the fix and its tests took over ten minutes; keeping the GPU warm would have
  cost about $0.07 a minute, so the app was stopped and redeployed (second cold start about $0.08).
- The reproducibility repeat ran alongside run 3 instead of after it.

## What I'd still worry about
1. **The shopper prefers `scroll_to` whenever it is offered.** Prompt wording moved it part of the way; restricting
   targets only moved the loop. It is not fixed.
2. **The state is copied, not updated.** The intention is identical to the previous step's in 44 to 60% of steps.
   Intentions are also cut off mid-sentence at the 140-character limit in many steps.
3. **Text out of view is gone.** A section marked `[above]` or `[below]` shows no text, and the only memory is four
   beliefs, so re-scrolling is the only way to re-read prices. Showing the text of sections already looked at would
   remove that reason to scroll; that is a page-reader change, outside this lane.
4. **Option flipping:** `select_option` Slate, Oat, Slate, Oat as a way to "compare"; shoppers also click the link
   of the page they are on (`Returns` on the Returns page, up to four times).
5. **Same path:** most sessions go home, category, first product; 4 to 5 of the 8 product pages are ever opened.
6. **Not reproducible** at the session level, so any A/B comparison has to treat sessions as random draws.
7. Criterion 2b does not count scrolls to sections without a heading, which is where run 3's loops went.
