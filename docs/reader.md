# Page reader: spec (micro-phase 1.3, frozen interface)

The page reader turns a page into what a simulated shopper **sees**: an `Observation` with structured sections and
elements, plus one rendered text the LLM reads. Several later micro-phases depend on this exact contract:
1.4 (legal actions), 1.6 (changed elements and exposure), 2.3 (prompts), 5.3 (OPeRA conversion) and 6.1 (training
data). Changing it after it ships needs a recorded decision and the human's OK.

Module: `ecosim/world/page_reader.py`. Python 3.11. Live mode uses the 1.2 browser (`ecosim.world.browser`). Static
mode is **standard library only** (`html.parser`).

## 1. Two entry points, one output type

```python
async def read(page: PageHandle, *, cap_tokens: int = 4000) -> Observation      # live page: "layout" mode
def read_html(html: str, *, url: str = "", cap_tokens: int = 4000) -> Observation  # static HTML: "static" mode (OPeRA)
```

- **Layout mode** reads the rendered page: computed visibility, boxes and the current scroll position. It does this in
  **one** `page.evaluate` call that returns plain data; Python builds the observation. No per-element round-trips.
- **Static mode** parses an HTML string. It has no layout, so every layout field is `None` and there's no viewport.
  OPeRA observations (`simplified_html`) go through this mode (pre-registration A1).

## 2. Data types (frozen dataclasses, JSON-serialisable via `to_dict()`)

`Observation`
- `url: str` (path only, e.g. `/products/dune-gradient-print.html`)
- `title: str`
- `mode: "layout" | "static"`
- `sections: list[Section]` and `elements: list[Element]`, both in document order
- `viewport: Viewport | None` (`None` in static mode)
- `text: str`: the rendered observation (§5)
- `token_estimate: int` = `ceil(len(text) / 4)`. A documented heuristic, no tokenizer dependency.
- `truncated: bool`, `omitted_chars: int`
- `obs_hash: str` = `"sha256:" + hex(sha256(text))[:16]`

`Section`
- `id: str` (`s-` + 8 hex)
- `heading: str` (`""` if none), `level: int` (1–6, or 0 for no heading)
- `text: str`: visible prose, whitespace collapsed, excluding text inside interactive elements
- `element_ids: list[str]`
- layout only (else `None`): `y_top: int`, `y_bottom: int`, `in_view: bool`, `position: "in_view" | "above" | "below"`
  (height = `y_bottom − y_top`, in page pixels)
- `tag: str` (both modes; added 2026-12-22): the container's tag name (`header`, `nav`, `section`, `article`, `aside`,
  `footer`, `dialog`), or `""` for a loose heading-grouped section. Declared last, so positional construction of the
  older fields is unchanged. It was already part of the section id's hash, so ids don't change.

`Element`
- `id: str` (`e-` + 8 hex), `section_id: str`
- `role: "link" | "button" | "select" | "textbox" | "number" | "checkbox" | "radio"`
- `name: str`: the **visible-first** accessible name: (1) the element's visible text content (an input button's
  `value` counts), (2) an associated visible `<label>`, (3) only if both are empty, `aria-label`, then `alt`,
  `title`, `placeholder`. Whitespace collapsed. (aria-label and title are invisible to a human, so they must not
  carry text only the simulated shopper reads.)
- `value: str | None` (selected option text for a select; the current value for inputs; `"checked"` or `""` for
  checkbox/radio)
- `options: list[str] | None` (select option texts, in order)
- `href: str | None` (links: path + query only; external links keep the full URL)
- `disabled: bool`
- layout only (else `None`): `in_view: bool`, `size: "small" | "medium" | "large"`, `low_contrast: bool`, `y: int`,
  `box: tuple[int, int, int, int]` = (x, y, w, h) in page pixels (used by the crowd viewer, `ecosim/visualization`)

`Viewport` (layout only): `width`, `height`, `scroll_y`, `page_height`, `scrolled_pct: int` (0–100).

## 3. What counts as visible (hard rule: hidden text never reaches a shopper)

- **Layout mode:** an element or text node is excluded if any of these hold for it or an ancestor: computed
  `display:none`; `visibility:hidden|collapse`; `opacity:0`; zero width or height; `aria-hidden="true"`; `inert`;
  the "visually hidden" pattern (`clip`/`clip-path` to zero, or a box ≤ 1×1 px with `overflow:hidden`); positioned
  entirely off the page (right of the page width, or above 0).
  **Added after review (1.3 fixes):** a closed `<details>` shows only its first `<summary>` (also computed
  `content-visibility:hidden`); content below the page (`top >= max(scrollHeight, viewport height)`), and
  `position:fixed` content outside the viewport; content clipped away by an ancestor with `overflow:hidden|clip`
  (`overflow:auto|scroll` does not clip: a human can scroll it); `aria-hidden` in any case or spacing; `<option>`s
  that are `hidden` or `display:none`; **invisible ink** (computed `color` or `-webkit-text-fill-color` with alpha 0,
  or contrast < 1.1 against the effective background; not judged over background images, with a `text-shadow`, or for
  `background-clip:text`); and input/select/textarea/button boxes under 4 px in either dimension.
  **Shadow DOM and same-origin iframes are not read** (their content is dropped, which is the safe direction).
  **Covered controls (added 2026-12-22 after the Test 2 rehearsal; see section 8):** an interactive element is not
  listed when a click on it would land on something else, i.e. the top element at the centre of its box
  (`document.elementFromPoint`) is not the element, a descendant, an ancestor or its own `<label>`. Only controls
  are dropped: prose under a see-through backdrop stays, because a person can still read it.
- **Static mode:** excluded are `<head>` (except `<title>`), `<script>`, `<style>`, `<template>`, `<noscript>`,
  `<svg>` text, the `hidden` attribute, `aria-hidden="true"` (any case), inline `style` containing `display:none`
  or `visibility:hidden`, and the content of a `<details>` without `open` (except its first `<summary>`). Hidden
  `<option>`s are not listed.

## 4. Sections and stable ids

**Sections** come from semantic containers, in document order: `header`, `nav`, `main > section | article | aside`,
`section`, `article`, `aside`, `footer`, and dialogs that are open. Content outside any container is grouped under the
nearest preceding `h1`–`h3`, or into one leading section. Nested containers each become their own section. A
section's heading is its first `h1`–`h6` descendant.

**Ids must not depend on CSS classes, inline styles, attribute order, or DOM indices outside the section.**
- Section id: hash of (heading text, level, ordinal among sections with the same heading).
- Element id: hash of (section id, role, accessible name, `href` path for links, ordinal among elements in the same
  section with the same role and name).

Consequences, all tested:
- ids are identical across reloads;
- ids survive renaming CSS classes;
- ids survive inserting a new section elsewhere on the page;
- an element's id is the **same in layout and static mode** when the same page is read both ways (static mode reads
  `PageHandle.snapshot()` output). That's what makes Test 1 and the live simulator speak the same language.

## 5. Rendered text (exact format)

```
PAGE: <title> (<url>)
VIEW: <scrolled_pct>% down · in view: <heading>; <heading>                       ← layout mode only
OUTLINE: <heading> [in view] | <heading> [below] | …                             ← sections with a heading, no ids
--- [s-1a2b3c4d] <label> [in view|above|below]                                   ← marker in layout mode only
<section prose>
[e-1a2b3c4d] button "Add to cart" (large)
[e-5e6f7a8b] select "Size" = "12 x 16 in" | options: 8 x 10 in; 12 x 16 in; 18 x 24 in
[e-9c0d1e2f] link "Shipping" -> /shipping.html
[e-3a4b5c6d] number "Quantity" = "1"
[e-7e8f9a0b] button "Checkout" (disabled)
```
- **The section line carries the section's id**, because `scroll_to` names a section id and the shopper can only name
  what it can read. `<label>` is the heading if there is one, else `(header)`, `(navigation)`, `(footer)` or
  `(dialog)` from the section's `tag`, else `(untitled)`. The `OUTLINE` line lists only sections with a heading and
  carries no ids (it stays short).
- Element notes in parentheses, in this order: `small`/`large` (medium is omitted), `low contrast`, `disabled`.
- **Layout mode** shows full prose and elements **only for sections in view**. A section partly in view counts as
  in view. Every other section shows just its `---` line, so the shopper has to scroll to read or use it. This is
  deliberate: it's what makes "pricing pushed below the fold" a real defect (pre-registration §4b). Sticky or fixed
  headers are in view whenever they're on screen.
- **Static mode** shows every section in full (no markers, no VIEW line), subject to the cap.
- Text is deterministic: no timestamps or random ids. The same page state gives byte-identical `text`.

## 6. Token cap and truncation order (`cap_tokens`, default 4,000: pre-registration A1)

If `token_estimate` exceeds the cap, content is removed **in this order** until it fits. Then `truncated=True`, and a
final line `[truncated: <n> chars omitted]` is added (its length counts toward the cap):
1. prose beyond the first 300 characters of each section (static mode), or prose of sections not in view (layout
   mode, which normally shows none anyway);
2. link elements in `header`, `nav` and `footer` sections;
3. remaining prose, trimmed from the end of the longest section first;
4. elements beyond the first 15 per section, keeping buttons, selects and inputs before links.

**Never removed:** the PAGE and VIEW lines, section `---` lines, and every button, select and input in sections in
view (layout) or in the first 3 sections that have them (static). If the never-removed content alone exceeds the
cap, keep it anyway, set `truncated=True`, and report it.

## 7. Done-when tests (`tests/world/test_page_reader.py`; fixtures in `tests/world/fixtures/reader/`)

- **Golden files:** for the mock store's home page, a collection page, a product page and the cart page, in both
  modes. Golden text is checked in and reviewed once by eye.
- **Id stability:** across reload; across an edit renaming every CSS class (the CSS is edited with it); across
  inserting a new section above; and the same id in layout vs static mode for the same page.
- **Hidden content:** a fixture with each hiding technique in §3 never shows the hidden text, in both modes, while
  visible text next to it does show.
- **Viewport:** after scrolling, sections and elements move between in view, above and below; `VIEW` updates; a
  button below the fold isn't listed until it's in view.
- **Cap:** a synthetic page of about 200 KB (generated in the test, not real OPeRA data, which is research-only and
  never committed) stays under the cap; the truncation order is respected; the never-removed items survive.
- **Determinism:** the same page read twice gives an identical `text` and `obs_hash`.
- **Performance:** layout-mode read of each mock-store page in under 150 ms after settle (report the measured time).

## 8. Resolved during implementation (settled 2026-12-22; behaviour as implemented and tested)

- **Section id** hashes (heading, level, **container tag**, ordinal), so an extra untitled section in one mode can't
  shift the ordinals of header, nav or footer sections. **Same-page `#anchor` links** hash the anchor.
- **Empty sections:** container sections (`header`, `nav`, …) are kept even when empty. Loose, heading-grouped
  sections are dropped when empty. A container's heading is its first heading directly inside it, and isn't repeated
  in its prose.
- **Visibility:** layout mode also hides content positioned entirely left of the page. **Static mode can't see
  stylesheet-based hiding** (a CSS class whose rule sets `display:none`), because it has no stylesheet engine. Only the
  attribute and inline-style rules in §3 apply. The live simulator uses layout mode, so the hard rule holds there.
  OPeRA's simplified HTML (the only static input) has no stylesheets. A visually hidden "skip to content" link
  therefore appears in static mode only.
- **Thresholds** (module docstring): small = min(w, h) < 16 px, or area < 600 px², or font < 12 px; large = area ≥ 6,000
  px² or font ≥ 20 px. Low contrast = WCAG ratio < 4.5 (< 3 for text ≥ 24 px, or bold ≥ 18.66 px). A disabled control
  in the browser's default disabled colour isn't flagged.
- **Format:** element notes come last, after any `| options:` part. `OUTLINE` is omitted when no section has a
  heading. `VIEW` shows `(none)` when no headed section is in view. The text has no trailing newline.
- **Cap, step 5:** if steps 1–4 still leave the text over the cap, removable elements are dropped from the end of the
  page backwards (never the protected ones in §6).
- **Measured** on the mock store: a layout read takes 7–25 ms after settle; observations are 210–635 tokens.

- **Fixes after review (1.3):** `<br>`/block tags inside a heading and inline controls inside prose insert a space
  (`Sale<br>50% off` -> `Sale 50% off`). A multi-select reports its **first** selected option in both modes. The cap
  steps keep running lengths and labels are indexed once, so a 4,000-section page reads in well under 2 s.

- **`locate` (added in 1.4):** `async def locate(page, element_or_section_id) -> ElementHandle | None` returns the live
  DOM node for an id. It runs the same JS walk as `read` (one extra cfg flag makes the walk remember each node it
  emits) and the same Python assembly and id derivation (`_assemble`, `_derive_ids`, which `read` also uses), so the ids
  cannot drift. It adds no attributes and no text to the page. A section id resolves to its container, to the heading
  for a heading-grouped section, or to `<body>` for the leading untitled section. `None` when no id matches (the
  page changed since the observation). `read` output is unchanged.

- **Section ids in the text (2026-12-22, decision 0018):** the first real smoke run (`results/2.5-smoke.md`) showed
  the model could not see section ids: `--- Description [below]` gave no id to name in `scroll_to`, so 173 of 200
  actions were blind scrolls and every session looped to the step cap. The scripted test shopper hid this because it
  looks sections up in the structured `Observation`, not the text. Fix: `Section.tag`, and the section line in §5
  (`--- [s-…] <label> …`). Ids are unchanged; the text grows by about 5 tokens per section (the four mock pages:
  +13 to +35 tokens). A test now checks that every section id the action schema offers is on a `---` line.

- **Covered controls (2026-12-22, Test 2 rehearsal finding 1):** after Add to cart the mock store opens its cart
  drawer with a backdrop over the whole page (`.drawer-overlay`, as most real stores do). The reader still listed
  the header's "Cart (1)" link and the product form under it; a click there waited out the executor's 5 s timeout
  and was logged as an error step (23 steps in 14 of 300 rehearsal sessions). **The fault was the reader's, not the
  store's:** legality is computed from the observation alone (`docs/actions.md` section 2), so the observation is
  the only place that can say a control cannot be used, and a backdrop over the header is what real stores do, so
  changing the store would only have hidden the gap (and changed the frozen page hashes). The rule (same JS walk,
  so `read` and `locate` agree; one `elementFromPoint` per control, no extra round-trip):
  - the centre of the control's box is hit-tested. The control, anything inside it, an ancestor (an inline link
    wrapped over two lines has its centre in the paragraph) and its own `<label>` count as the control;
  - a control under a **fixed** layer (a sticky bar), or off screen in a section that is in view, is dropped only if
    the middle of the viewport, where scrolling would bring it, is under a fixed layer too. So a sticky bar never
    hides a control, and a modal's backdrop hides all of them;
  - a control scrolled out of sight inside an `overflow:auto|scroll` box is not judged (a person can scroll the box);
  - `pointer-events:none` layers do not cover anything (clicks pass through them);
  - static mode has no layout and lists everything, as before.
  Nothing changes on a page with no overlay: the four golden files and every id are unchanged, and a layout read of
  the mock pages still takes 4 to 10 ms. With the drawer open the product page now lists exactly `Close`,
  `View cart` and `Checkout`. Ids of the remaining controls are unchanged (an ordinal could shift only if a covered
  control shared role and name with a listed one in the same section).

Out of scope for 1.3: executing actions (1.4), screenshots, and OPeRA field mapping (5.2/5.3).
