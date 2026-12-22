# OPeRA recorded actions to our action vocabulary (micro-phase 5.2)

Proposal for the lead to freeze **before any model run** (pre-registration section 3: "the OPeRA mapping (5.2) ... frozen,
with coverage reported"). Code: `ecosim/profile/opera_actions.py`. Numbers: `results/5.2-opera-mapping.md`.
OPeRA is research data: this file holds rules and counts only, no OPeRA content.

## Decisions that need the lead's sign-off

1. **Purchase intent for Test 1 = OPeRA's `purchase` click type only (add to cart, buy now, checkout, subscribe).
   Product-option selection is NOT purchase intent here.** Pre-registration section 2 lists "selecting a product option
   or plan" as purchase intent. Applying that to OPeRA would add 706 option clicks (627 test-user steps) to the
   purchase class and to the **rare set**, taking Test 1 from about 1,436 to about 2,060 steps and over its $5
   allocation (A3 costed 1,436). The wording stays valid for the mock store (4.1 fixes that list separately). A
   one-line note in section 9 should say "for Test 1, purchase intent means OPeRA's `purchase` click type".
2. **Merge `select_option` and `set_quantity` into `click_other` for Test 1** (vocabulary `test1`: 6 classes plus the
   never-true `read`). Reason in section 4: the prediction side cannot type a swatch or a +/- button as either. The
   nine-type alternative (`full`) is implemented and its counts are in the results file if you prefer it.
3. **A search is one step, not three.** OPeRA records the box click, the typing and the submit as separate rows; our
   `search` does all three. A run of such rows is cut after each submit and counted as **one** `search` step on its first
   row; the other rows are absorbed (766 rows, 2.7% of all rows). The simple alternative (every row its own `search`)
   would give 1,559 search rows, and would ask the model to "search" again right after a history that already shows the
   search.
4. **Rule includes a button named `Submit`.** Amazon's Buy Now is an input with no value, which the reader names with the
   HTML default. 68 of 342 resolvable purchase clicks are this. Cost: 11 price-filter buttons share the name (false
   positives). Without it: precision 100%, recall 80%. With it: precision 97%, recall 100%. The rule only serves Test 1
   (Amazon pages); the mock store uses its own facts list.
5. **`read` never occurs in the data.** It stays a legal model action; a predicted `read` is typed `read`, which has no
   true step, so it is always wrong and is not a scored class.
6. **Gap against the 95% done-when.** 87.2% of recorded rows map (84.6% own step, 2.7% absorbed into a search step).
   The 12.8% gap is `tab_activate` 6.7%, `navigation` new 5.3%, reload 0.7%, forward 0.03%: no action of ours
   corresponds to them (they are consequences or tab switches), and the pre-registration already says they are
   excluded and counted. Not forced. 306 synthetic `leave` steps are added on top.
7. **Macro recall classes under `test1`:** the six classes with true steps (click_purchase, click_other, search,
   scroll_to, back, leave). All have far more than 20 true test steps, so the `other` merge triggers for none; `read`
   (0 true steps) would merge into `other`, which also has none, so it drops out of the macro average. Predictions of
   `read` count as wrong, never excluded.
8. **A synthetic `leave` step is seen on the last row's page** (its `simplified_html_new_page` if recorded). Its history
   is every mappable earlier action.

## 1. Mapping, ground-truth side

`click_type` and `navigation_type` are OPeRA's own labels; no element resolution is needed to type a row (A3).

| OPeRA row | `test1` type | `full` type | Reason |
|---|---|---|---|
| `scroll` | `scroll_to` | `scroll_to` | A scroll is a move to another part of the page. OPeRA gives pixels, not a section, so only the type is kept. |
| `input` (all resolve to the search box) | `search` | `search` | Every typed field in the data is the store search box. |
| `click`/`search` on the search button, `click`/`suggested_term` | `search` | `search` | They submit the query. Absorbed into the segment's first row (decision 3). |
| `click`/`search` on the box with no typing or submit in its segment | `click_other` | `click_other` | A bare focus click. 29 rows. |
| `click`/`purchase` | `click_purchase` | `click_purchase` | Add to cart, proceed to checkout, buy now, subscribe. |
| `click`/`product_option` | `click_other` | `select_option` | Dropdown triggers and swatches; the prediction side cannot tell them from other clicks (section 4). |
| `click`/`quantity` | `click_other` | `set_quantity` | of the 182 resolvable ones, 80 are cart Delete, the rest +/- buttons or a dropdown trigger; none sets a number. |
| `click`/`review`, `product_link`, `nav_bar`, `page_related`, `filter`, `cart_side_bar`, `cart_page_select`, `other` | `click_other` | `click_other` | Clicks on links and controls that are not purchase intent. |
| `navigation`/`back` | `back` | `back` | Browser back. |
| `navigation`/`new`, `reload`, `forward` | excluded | excluded | Page loads the previous action caused, or browser forward. No action of ours. Counted. |
| `tab_activate` | excluded | excluded | Switching browser tabs. No action of ours. Counted. |
| a click with an unknown `click_type`, any other action type | excluded | excluded | Never occurs in the data. |
| synthetic `leave` | `leave` | `leave` | Added after the last row of every session that does not end on a purchase click (A1, `opera_loader.session_outcome`). |

## 2. Search segments

A run of consecutive `input`, `click/search`, `click/suggested_term` rows is cut after each submit (a `search` click on the
button, told apart from the box by `semantic_id` / `type` attribute, or a suggested term). A segment with typing or a
submit is one `search` step on its first row. A segment of only box clicks is `click_other` rows.

## 3. Purchase-intent rule, prediction side (`is_purchase_intent`)

A **button or link** whose accessible name (whitespace collapsed, case-insensitive) contains one of: `add to cart` /
`basket` / `bag` / `trolley`, `buy now`, `buy it now`, `checkout`, `check out`, `place (your) order`, `set up now`,
`set up subscription`; or starts with `subscribe`; or is a **button** named exactly `Submit`. Nothing else: no store
facts, no href, no page context. A predicted `click` is typed by **one rule** (`opera_actions.click_type`):
`click_purchase` if its target satisfies this rule, else `search` if it is a search control (a text box whose name says
"search", or a button named exactly `Go` or `Search`), else `click_other`. The truth types OPeRA's `search` clicks (the box,
the Go button, a suggested term) as `search`, because a search is one step (A4); a model's click on the same box or button
must be typed the same way, or a right action scores wrong. Measured on the 10 tuning users (counts only, whole step pool,
777 click and typing steps): all 168 recorded `search` clicks that resolve to an element are a "Search ..." text box or
the `Go` button, and no other click type resolves to either; 131 of the 154 truth `search` steps begin on a resolvable
search control (88 typing rows, 43 box or `Go` clicks), 22 on a suggested term the reader does not list (only the `search`
action can hit them), and 1 has no page. Not symmetric, by design: 5 truth `click_other` steps are a lone box-focus click
(no typing, no submit), which the rule types `search`. For purchase the same check gives 67 of 76 purchase steps
resolved and typed `click_purchase`, 9 with no element (the ceiling), and 7 price-filter `Submit` buttons typed
`click_purchase` (false positives, as A4 says). Checked on every resolvable click target: `results/5.2-opera-mapping.md` section 3. The rule was fixed from
commerce vocabulary plus the `Submit` quirk found on tuning users; the table includes test users.

Known limits: 12% of true purchase clicks have no element in our observations (the page reader does not list them), so
they are outside the agreement table; a model can never pick them. "Buy it again" (reorder) is not purchase intent.

## 4. Why `select_option` and `set_quantity` merge into `click_other`

Of 706 `product_option` clicks, 58% resolve to no element (swatches the reader does not list), 38% resolve to a `select`
(Amazon's dropdown trigger, a click that opens the list, no value recorded) and 4% to a button. Of the 182 resolvable `quantity`
clicks, 80 are cart Delete, the rest +/- buttons, and 19 a `select`. A model that clicks a swatch or a "+"
button is doing the right thing, but typing it needs a swatch/+ recogniser the observation cannot support. Typing the
truth `select_option` while the prediction is `click_other` would score a correct choice as wrong. Merging both sides
removes the mismatch at the price of two classes. The `full` vocabulary keeps them for comparison.

## 5. History for the prompt (`history_items(session_id, upto_step)`)

Recorded actions before row `upto_step` (a `MappedStep.index`; the leave step's index is the row count), as our actions:

| Recorded | `Action` | role / name |
|---|---|---|
| click, target resolves (resolved, duplicate or cut) | `click(target=id)` | the element's role and name |
| click, no resolvable target | `click(target=None)` | placeholder role by click type (`button` for purchase, quantity, review, product_option; else `link`), name `""` |
| click with no name (either row above) | as above | the replay prompt says what it was: `click unnamed product option`, `click unnamed review or rating control`, ... (`opera_actions.unnamed_phrase`) |
| search segment | `search(text=typed text)` | `textbox`, the box's name if resolved |
| scroll | `scroll_to(target=None)` | `page`, `detail` = direction and pixels; the prompt line reads `scroll_to page "down 300px"` |
| back | `back` | none |

Tab switches and page loads are left out. A search whose text is not recorded (a suggested-term click with no typing)
has `text=None` (the prompt line shows no `= ""`); check `detail["text_known"]`.
