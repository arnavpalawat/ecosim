# Test 1 report (test users)

**OPeRA, 54 Amazon shoppers, research data; step-level prediction under true history**

Label as in pre-registration section 6, with the user count as amended by A1 (54; section 6 says 51).

Licence: OPeRA (NEU-HAI/OPeRA): CC BY 4.0; research purposes only; not for training shipped models

Steps scored: 1497 (uniform sample plus rare set), 44 users; 0 steps dropped because a predictor lacked them. No previous state is given to the model (each step is predicted independently under the true history). One greedy prediction per step. Invalid output counts as wrong. Intervals: 95% nominal; about 91% coverage in simulation (A3).
Prompt commit(s): ad8245cdb0a0

## Primary: macro recall over six classes

*OPeRA, 54 Amazon shoppers, research data; step-level prediction under true history*

| Predictor | Macro recall | 95% CI | Uniform accuracy | 95% CI | Invalid output | Transport failed | Resent after a transport error | GPU $/step (rule 4: inference window) | GPU $/step all-in (billed: warm-up + inference) | token-price $/step | mean in flight | s/step |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen3-30b-a3b | 17.2% | 15.7% to 18.8% | 62.0% | 57.7% to 66.1% | 0.0% | 0.0% | 0.0% | $0.00065 | $0.00071 | $0.00125 | 31.9 | 17.40 |
| qwen3-8b | 17.3% | 16.6% to 20.1% | 77.6% | 74.1% to 80.8% | 0.3% | 0.0% | 2.1% | n/a | $0.00109 | $0.00125 | 30.3 | 23.00 |
| B0 | 18.1% | 15.2% to 21.0% | 17.5% | 14.9% to 20.3% | 0.0% | 0.0% | 0.0% | n/a | n/a | $0.00000 | n/a | 0.00 |
| B1 | 16.7% | 16.7% to 16.7% | 77.8% | 74.2% to 81.0% | 0.0% | 0.0% | 0.0% | n/a | n/a | $0.00000 | n/a | 0.00 |
| B2 | 24.9% | 22.5% to 27.8% | 75.0% | 70.9% to 78.9% | 0.0% | 0.0% | 0.0% | n/a | n/a | $0.00000 | n/a | 0.00 |
| B3 | 16.7% | 16.7% to 16.7% | 77.8% | 74.2% to 81.0% | 0.0% | 0.0% | 0.0% | n/a | n/a | $0.00000 | n/a | 0.00 |

Merged into `other` (fewer than 20 true steps, counted on the scored steps): none


## Per-class recall (uniform plus rare steps)

*OPeRA, 54 Amazon shoppers, research data; step-level prediction under true history*

| Predictor | scroll_to (n=657) | click_other (n=123) | search (n=25) | click_purchase (n=312) | leave (n=249) | back (n=131) |
|---|---|---|---|---|---|---|
| qwen3-30b-a3b | 75.0% | 25.2% | 0.0% | 2.9% | 0.0% | 0.0% |
| qwen3-8b | 99.7% | 0.0% | 4.0% | 0.3% | 0.0% | 0.0% |
| B0 | 16.1% | 18.7% | 28.0% | 17.3% | 15.3% | 13.0% |
| B1 | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| B2 | 87.2% | 47.2% | 12.0% | 0.0% | 0.0% | 3.1% |
| B3 | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

## Leave and purchase (precision on the uniform sample only; recall on uniform plus rare)

*OPeRA, 54 Amazon shoppers, research data; step-level prediction under true history*

n/a = the predictor never predicted that class on the uniform sample, so precision (and F1) is undefined.

| Predictor | leave P | leave R | leave F1 | purchase P | purchase R | purchase F1 |
|---|---|---|---|---|---|---|
| qwen3-30b-a3b | 0.0% | 0.0% | 0.0% | 0.0% | 2.9% | 0.0% |
| qwen3-8b | n/a | 0.0% | n/a | n/a | 0.3% | n/a |
| B0 | 4.0% | 15.3% | 6.3% | 3.5% | 17.3% | 5.9% |
| B1 | n/a | 0.0% | n/a | n/a | 0.0% | n/a |
| B2 | n/a | 0.0% | n/a | n/a | 0.0% | n/a |
| B3 | n/a | 0.0% | n/a | n/a | 0.0% | n/a |

Purchase recall ceiling: 11.9% of true purchase clicks have no element in the observation (A4), so no model can select them.

## Exact match (type and target), on the matchable subset only (A3)

*OPeRA, 54 Amazon shoppers, research data; step-level prediction under true history*

Not comparable with other papers' figures. Matchable = the recorded target resolves to a listed element.

| Predictor | Matchable share | Exact match | click_other (share / exact) | click_purchase | search |
|---|---|---|---|---|---|
| qwen3-30b-a3b | 76.3% (n=351 of 460) | 2.3% | 44.7% / 1.8% | 88.1% / 2.5% | 84.0% / 0.0% |
| qwen3-8b | 76.3% (n=351 of 460) | 0.0% | 44.7% / 0.0% | 88.1% / 0.0% | 84.0% / 0.0% |

Share of steps whose page was cut by the 8,000-token cap: qwen3-30b-a3b 73.4%, qwen3-8b 73.4%

Spread of per-user uniform accuracy (min / Q1 / median / Q3 / max): qwen3-30b-a3b 11.1% / 50.0% / 60.0% / 75.0% / 90.0%; qwen3-8b 33.3% / 70.0% / 75.0% / 85.0% / 100.0%; B0 0.0% / 10.0% / 15.0% / 21.7% / 40.0%; B1 33.3% / 70.0% / 76.8% / 85.0% / 100.0%; B2 22.2% / 65.0% / 75.0% / 85.0% / 95.0%; B3 33.3% / 70.0% / 76.8% / 85.0% / 100.0%

Run timing (rule 4's $/step uses the inference window only; the GPU budget clock runs from the first request, warm-up included, to the last reply; prompts are built before it starts): qwen3-30b-a3b prompts built in 1s (before the clock), inference window 817s, billed 894s; qwen3-8b prompts built in 3s (before the clock), inference window 1263s, billed 1375s

## Decision rule (section 3 with A3: 97.5% one-sided level, 3-point margin)

*OPeRA, 54 Amazon shoppers, research data; step-level prediction under true history*

| Model | vs | macro-recall difference | p (paired-swap permutation) | Holm reject |
|---|---|---|---|---|
| qwen3-30b-a3b | B1 | 0.5% | 0.2849 | False |
| qwen3-30b-a3b | B3 | 0.5% | 0.2849 | False |
| qwen3-8b | B1 | 0.7% | 0.2554 | False |
| qwen3-8b | B3 | 0.7% | 0.2554 | False |

Measured GPU $/step for rule 4 (inference-window seconds x GPU rate / steps): qwen3-30b-a3b $0.00065, qwen3-8b n/a

- 1 usable: beat B1 and B3 on macro recall, Holm over 4 tests at alpha 0.05: none

**Result: stop and report: no model is usable**

## Secondary (A1): users who have a survey

*OPeRA, 54 Amazon shoppers, research data; step-level prediction under true history*

39 users, 1377 steps; the other 5 users were given "persona not available". Secondary breakdown only: no decision uses it.

| Predictor | Macro recall | 95% CI | Uniform accuracy | 95% CI |
|---|---|---|---|---|
| qwen3-30b-a3b | 16.9% | 15.4% to 18.5% | 62.4% | 58.4% to 66.3% |
| qwen3-8b | 17.6% | 16.6% to 20.8% | 77.9% | 74.6% to 81.4% |
| B0 | 17.8% | 14.6% to 21.6% | 17.5% | 14.7% to 20.4% |
| B1 | 16.7% | 16.7% to 16.7% | 77.9% | 74.5% to 81.5% |
| B2 | 24.1% | 22.0% to 26.6% | 75.4% | 71.4% to 79.3% |
| B3 | 16.7% | 16.7% to 16.7% | 77.9% | 74.5% to 81.5% |
