# Actions: vocabulary and executor (micro-phase 1.4, frozen interface)

What a simulated shopper can **do**, and how it's carried out on the real page. Later micro-phases depend on this
contract: 1.5 (replaying a session prefix), 2.3 (the prompt's output schema), 2.4 (session logs), 3.x (scoring) and
5.2 (mapping OPeRA's recorded actions onto this vocabulary). The type names are fixed by `docs/PREREGISTRATION.md` §2.

Modules: `ecosim/config/action_config.py` (the vocabulary: pure data and validation, standard library only) and
`ecosim/world/transitions.py` (the executor, on the 1.2 browser and the 1.3 reader).

## 1. The vocabulary (8 action types)

| Type | Fields | Legal when | Effect |
|---|---|---|---|
| `click` | `target`: element id | the element is in view, not disabled, role `link`, `button`, `checkbox` or `radio`; a link's `href` is on the store's own origin | clicks it |
| `select_option` | `target`: element id, `value`: option text | the element is an in-view `select`, not disabled; `value` is one of its `options` and differs from the current value | selects it |
| `set_quantity` | `target`: element id, `value`: int | the element is an in-view `number` input, not disabled; 1 ≤ value ≤ 99, differs from the current value, and within the input's own `min`/`max` | sets the number and fires input/change events |
| `search` | `target`: element id, `text`: 1–100 chars | the element is an in-view `textbox`, not disabled | types the text and submits (Enter) |
| `scroll_to` | `target`: section id | the section exists and, in layout mode, is **not** in view; in static mode every section is legal | scrolls so the section's top is at the top of the viewport (clamped to the page) |
| `back` | — | the page has history to go back to | browser back |
| `read` | — | always | nothing changes; the shopper spends a step reading what's on screen |
| `leave` | — | always | ends the session |

`Action` is a frozen dataclass: `type`, `target: str | None`, `value: str | int | None`, `text: str | None`, with
`to_dict()` / `from_dict()` (round-trip exact; unknown keys and wrong field combinations are rejected with
`ValueError`). Serialised form: `{"type": "select_option", "target": "e-55b69a48", "value": "12 x 16 in"}`. Fields
that don't apply to a type are omitted.

**Metric types** (pre-registration §2, 9 types): `metric_type(action, purchase_intent: bool) -> str` returns
`click_purchase` for a `click` on a purchase-intent control, `click_other` for any other click, and the action's own
type otherwise. Note that `select_option` and `set_quantity` on purchase-intent controls keep their own metric type.
The **session outcome** "first step" (pre-registration §2) is separate: it's any action whose `purchase_intent` is true.

## 2. Legal actions and the output schema

```python
legal_actions(obs: Observation, *, can_go_back: bool) -> LegalActions
action_schema(obs: Observation, *, can_go_back: bool) -> dict     # JSON Schema for schema-constrained decoding
validate(action: Action, obs: Observation, *, can_go_back: bool) -> None   # raises IllegalAction(reason)
```

- `LegalActions` lists, per type, the legal targets: element ids, and for `select_option` the legal values per
  element. It isn't an enumeration of every `search` text or quantity.
- `action_schema` returns a JSON Schema (`oneOf` over the legal types) whose `target` fields are `enum`s of the legal
  ids, and whose `select_option` values are enums per target. The LLM's output is then legal by construction, except
  for the quantity's page-specific `min`/`max`, which the executor checks.
- Legality is computed **from the observation alone**, so it works in static mode too (5.2 needs this for OPeRA).
  In static mode there's no viewport, so every element counts as in view and `scroll_to` is legal for **every**
  section (it means "move on to that part of the page"; changed 2026-12-22). `back` follows the caller's
  `can_go_back` in both modes.
- Only what the shopper can see is actionable: an element in a section that isn't in view isn't a legal target. The
  shopper has to `scroll_to` it first. (This is what makes "below the fold" matter.)

## 3. The executor

```python
async def execute(page: PageHandle, action: Action, obs: Observation, *, store: Store | None = None) -> StepResult
```

`StepResult`: `obs: Observation` (after the action), `done: bool` (True only for `leave`), `info: StepInfo`.
`StepInfo`: `action: Action`, `url_before`, `url_after`, `navigated: bool`, `purchase_intent: bool` (the target
matched one of the store's `purchase_intent` selectors **for that page**; False when `store` is None),
`target_role`, `target_name` (copied from the observation, for logs), `error: str | None`.

Rules:
- **Validate first.** An illegal action raises `IllegalAction`, and the page is left **exactly** as it was (same
  DOM, same scroll position, same URL). Nothing is clicked "to see what happens".
- **Finding the DOM node for an id:** the page is never mutated to carry ids (no `data-*` attributes, and no text
  aimed at agents: hard rule). The reader gains one function, `locate(page, id) -> ElementHandle | None`, which re-derives
  ids in the page with the same walk as `read` and returns the matching node. If the id no longer resolves (the page
  changed since `obs`), the executor raises `StaleObservation` and changes nothing.
- **After acting:** `await page.settle()`, then `read(page)`. A click that navigates waits for the new page to settle.
- `leave` doesn't touch the page. `read` re-reads it.
- **Determinism:** the same page state and the same action give the same resulting observation. No wall-clock
  sleeps; only `settle`.
- **Safety:** the executor never follows a link off the store's origin (such links aren't legal targets), never
  fills any field except through `search` and `set_quantity`, and never submits payment or address forms. The mock
  store has none, and a real-store copy's wouldn't be legal targets either: forms other than a single search box
  aren't reachable through this vocabulary.

## 4. Done-when tests (`tests/world/test_transitions.py`, `tests/config/test_action_config.py`)

On the mock store (`stores/tamsin-hollow`), through the real browser:
- every action type works: choose a size → the price changes in the next observation; set a quantity; add to cart →
  the cart count changes; `scroll_to` "Prices by option" → that section is in view; a link click navigates; `back`
  returns; `read` changes nothing; `leave` returns `done=True`;
- **illegal actions leave the page untouched** (compare `snapshot()`, scroll position and URL before and after): an
  unknown id; an element that isn't in view; a disabled button; an option that isn't offered; quantity 0 or 1,000; a
  `scroll_to` to a section already in view; `back` with no history; an off-origin link;
- `StaleObservation` when the observation is out of date;
- `purchase_intent` is True exactly for the facts file's selectors (add to cart, option selects, checkout buttons);
- `action_schema` accepts every legal action and rejects each illegal one above (checked with a small validator);
  `metric_type` covers all 9 types; `Action` round-trips;
- **determinism:** the same 6-action script run twice from a fresh page gives identical observations at every step;
- a full funnel as a script: home → collection → product → choose options → add to cart → cart → checkout stub.

## 5. Clarifications (settled 2026-12-22, before implementation)

- **"In view" for legality means listed in the observation:** an element is a legal target when its section is in
  view (so the element appears in `obs.text`), even if the element itself is just below the viewport edge. The
  executor scrolls it into place before acting. Elements of sections not in view are never legal.
- **History:** `execute` works out for itself whether `back` is possible. `can_go_back(page) -> bool` (async, in
  `transitions`) exposes the same check, so the caller can pass it to `legal_actions` and `action_schema`. `validate`
  inside `execute` uses the executor's own check.
- **One exception class:** `IllegalAction` and `StaleObservation` are defined in `ecosim/config/action_config.py`
  and re-exported by `ecosim/world/transitions.py` (the same classes).
- **Quantity limits:** the observation doesn't carry an input's `min`/`max`, so `validate` and `action_schema` accept
  1–99, and `execute` rejects a value outside the page's own limits with `IllegalAction`, changing nothing.
- **`StepInfo` for target-less actions** (`back`, `read`, `leave`): `target_role` and `target_name` are `None`.
  `navigated` is True for a `back` that changed the URL.
- **`StepInfo.purchase_kind`** (added for 2.4, additive): the `kind` of the facts `purchase_intent` entry (for the
  current page) whose selector the target matches (`add_to_cart`, `option`, `checkout`), else `None`. First matching
  entry wins. `purchase_intent` is exactly `purchase_kind is not None` (False when `store` is None).
- **A stale observation whose target still resolves** (same id, same role and name) is executed normally: ids are
  the contract. `StaleObservation` is raised only when the id no longer resolves.

- **Static-mode `scroll_to` (2026-12-22, decision 0018):** it was never legal in static mode, but Test 1 (OPeRA) is
  static and 78% of its recorded steps are scrolls, so the model could never predict the most common action. Now it
  is legal for every section in static mode; layout mode is unchanged (only sections not in view). `validate`,
  `legal_actions` and `action_schema` share the one predicate (`_scroll_ok`).

- **Blocked clicks fail fast (2026-12-22, Test 2 rehearsal finding 1):** before a `click`, the executor scrolls the
  target into view and hit-tests the centre of its box (the reader's test, `docs/reader.md` section 8). If the click
  would land on something else, it brings the target to the middle of the viewport (clear of a sticky bar) and looks
  again. If it is still covered, **nothing is clicked** and the step returns at once with
  `StepInfo.error = "blocked: the click would land on <tag>, which covers the target; nothing was clicked"`
  (`transitions.BLOCKED` is the prefix; only the tag name is reported, never an id or a class). Before this a covered
  click retried inside Playwright until the 5 s action timeout and was logged as a generic timeout. The reader no
  longer lists covered controls, so this is a backstop: a covered target read from an older observation no longer
  resolves and raises `StaleObservation` as usual. Other executor errors (`Timeout ...`) are unchanged.

Out of scope for 1.4: choosing actions (2.x), step caps and session outcomes (2.5), OPeRA mapping (5.2).
