# Session logs (micro-phase 2.4, frozen interface)

One JSON object per shopping session, one session per line (JSONL). These logs are the single record of what a
simulated shopper saw, thought and did. Readers: the scorer (3.3), baseline reuse (3.2), the checker (3.5), the
crowd viewer (`ecosim/visualization`, read-only) and later training-data builders (6.x).

**One writer:** `ecosim/simulation/episode_logger.py`. Nothing else writes real session logs. The viewer reads
these records as they are: its mock generator writes through `SessionLog` too (decision 0015, updated).

## 1. The record (`schema_version: "1.0"`)

```json
{
  "schema_version": "1.0",
  "session_id": "<crowd_id>/<persona_id>/<page_version>",
  "crowd_id": "crowd-…",            "store": "tamsin-hollow",
  "page_version": "A" | "B",        "edit": null | "<edit name>",
  "entry_path": "/index.html",      "seed": 1014,
  "model": "<model id>",            "prompt_commit": "<git short hash of the frozen prompt>",
  "variant": "full" | "no_persona",
  "persona": { …Persona.to_dict()… } | null,
  "forked_from": null | {"session_id": "…", "step": 5},
  "first_exposure_step": null | 5,
  "steps": [ …step… ],
  "outcome": { …outcome… },
  "usage": {"prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0, "calls": 0, "usd": 0.0},
  "started_at": "2026-12-22T18:00:00Z", "wall_seconds": 12.3
}
```

**A step:**
```json
{
  "step": 0,
  "url": "/products/dune-gradient-print.html",
  "page_hash": "pv-…",              "obs_hash": "sha256:…",
  "section": "s-…" | null,
  "state": { …MentalState.to_dict()… },
  "action": {"type": "click", "target": "e-…"},
  "target": {"id": "e-…", "role": "button", "text": "Add to cart"} | null,
  "metric_type": "click_purchase",
  "purchase_intent": true,          "purchase_kind": "add_to_cart" | "option" | "checkout" | null,
  "navigated": false,               "exposed": false,
  "usage": {"prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0},
  "latency_ms": 0,                  "attempts": 1,
  "error": null
}
```

Definitions:
- **`session_id` and `persona`** (clarified 2026-12-22): the id is `<crowd_id>/<persona_id>/<page_version>`, and
  `<persona_id>` is `none` only when `persona` is `null`, i.e. a single session run with no persona at all
  (`run_session(persona=None)`). **A crowd never does that.** With `variant: "no_persona"` the crowd runner still
  samples a persona per shopper and keeps it in the record; the variant only leaves the persona block out of the
  prompt. So N no-persona shoppers have N different ids, and pairing, resume and scoring work as for `full`. Two
  sessions with one id in a crowd file are refused: `orchestrator.by_session_id` raises `DuplicateSessionIds` when a
  crowd or a baseline reuse reads such a file, and the crowd runner does not write a session whose id is not the
  one it was started for.
- **`page_hash`** names the page **version** the step was taken on (from 1.6's `page_hash`). It doesn't change with
  scrolling. **`obs_hash`** is the hash of the exact observation text shown (1.3).
- **`section`**: the one section the shopper is "in" at this step. It's the in-view section with the most visible
  area, ignoring sections whose container tag (`Section.tag`) is `header`, `nav` or `footer` unless nothing else is in
  view (the tag is read from the page reader, not guessed from a missing heading); the innermost section when
  nested; ties broken by document order. `section_in_focus(obs) -> str | None` implements it. 3.3's "leave by section"
  uses the same field.
- **`target`**: the acted-on element's id, role and name, copied from the observation. `null` for `back`, `read` and
  `leave`. For `scroll_to` it's the section's id, with role `"section"` and the heading as text.
- **`metric_type`**: one of the 9 pre-registered types (`metric_type()` in `action_config`), or `null` on a failed step.
- **`purchase_kind`**: the `kind` of the matching `purchase_intent` entry in the store's facts for this page, or `null`.
  The executor's `StepInfo` gains this field (an additive change to 1.4).
- **`attempts`** (a step) and **`usage.calls`** (the session): count **HTTP calls** to the model server, including the
  client's own retry after invalid JSON, not session-loop attempts (`docs/session.md`). `usage.calls` is the sum of
  `attempts` over the steps this session ran (for a fork, from `forked_from.step` on).
- **`exposed`**: whether a changed element or section (1.6) was in view in this step's observation. Always `false`
  on version A.
- **`first_exposure_step`**: the first step with `exposed: true`, or `null`.
- **`forked_from`**: set when the session was resumed from a baseline session (3.2). The steps before `step` are
  copied from it.
- A step whose model output stayed invalid after retries is logged with `action: null`, `error: "<reason>"`, and the
  session ends (`outcome.end = "error"`).

**Outcome** (pre-registration §2):
```json
{"end": "leave" | "step_cap" | "checkout" | "error",
 "step": 7, "section": "s-…" | null,
 "first_step": true, "first_step_at": 3,
 "add_to_cart": true, "add_to_cart_at": 5,
 "reached_checkout": false}
```
- `first_step`: some step had `purchase_intent: true`. `add_to_cart`: some step had `purchase_kind: "add_to_cart"`.
- `end`: `leave` (the shopper chose `leave`), `step_cap` (the cap was reached), `checkout` (the shopper reached the
  store's checkout page, the end of the funnel), or `error`.
- `step` and `section` are where the session ended.

## 2. API (`ecosim/simulation/episode_logger.py`, standard library only)

```python
log = SessionLog.start(crowd_id=…, store=…, page_version=…, edit=…, entry_path=…, seed=…, model=…,
                       prompt_commit=…, variant=…, persona=…, forked_from=None)
log.add_step(obs=…, state=…, action=…, info=…, page_hash=…, exposed=…, usage=…, latency_ms=…, attempts=…)
log.add_failed_step(obs=…, page_hash=…, error=…, usage=…, latency_ms=…, attempts=…)
record = log.finish(end=…)                 # computes outcome, totals, first_exposure_step
validate_record(record) -> list[str]       # every problem found; [] when valid
SessionLog.from_record(record)             # round-trip
append_jsonl(path, record)                 # fcntl-locked append, one line, fsync; safe for parallel shoppers
read_jsonl(path) -> Iterator[dict]         # validates schema_version; skips nothing silently
section_in_focus(obs) -> str | None
```
- Records are plain dicts made of JSON types only. `finish` is the only place outcomes are computed.
- `append_jsonl` must be safe when 50 processes or tasks append at once: no interleaved or torn lines.
- Unknown `schema_version` → `read_jsonl` raises. It never guesses.
- No secrets and no raw page text in logs: observations are stored by hash only.

## 3. Done-when tests (`tests/simulation/test_episode_logger.py`)

- A record round-trips (`finish` → JSON → `from_record` → identical).
- `validate_record` catches each of: a missing field, a wrong type, an unknown `end`, `first_step_at` inconsistent
  with the steps, an unknown metric type, a non-contiguous `step` numbering, `exposed` true on version A.
- Outcome rules: each `end` value; `first_step` and `add_to_cart` and their step numbers; `first_exposure_step`.
- `section_in_focus` on real layout observations of the mock store (home at scroll 0 is the hero, **not** the header;
  the product page; after scrolling to reviews), and `null` in static mode.
- **Concurrency:** 8 processes each append 200 records to one file → 1,600 valid lines, none torn.
- **Viewer compatibility:** a finished record passes `ecosim.visualization.schema.check_session` unmapped (it is
  `validate_record`). If the viewer ever needs a field this spec lacks, change this spec; don't add a mapping.

Out of scope for 2.4: running sessions (2.5), scoring (3.3), the baseline cache (3.2).
