# Viewer handoff: real data into the crowd viewer

The viewer reads one folder with two files, plus any images `pages.json` points to. It only reads and validates.

- `sessions.jsonl` is the real session log: format `docs/logs.md` (schema `1.0`), one writer
  (`ecosim/simulation/episode_logger.py`). The viewer takes a run's output file as it is, with no mapping step. A
  record is valid here exactly when the logger's `validate_record` accepts it.
- `pages.json` is the viewer's own file (schema `0.2-draft`, rules in `ecosim/visualization/schema.py`): the layout
  of one page per page version, the page the sessions start on.

## Where pages.json comes from

| Field | Comes from |
|---|---|
| `pages[v].sections`, element `id`/`role`/`text`/`box` | 1.3 reader in layout mode, through `from_reader.page_from_observation`: `name = Section.id`, `label = heading` (or `(header)`, `(navigation)`, `(footer)`, `(dialog)` from `Section.tag` when there is no heading), `y = y_top`, `height = y_bottom - y_top`; element `text` is the accessible name (plus value for selects and inputs), `box = Element.box`. Ids are 1.3's `s-…`/`e-…`, never minted here. Sections may nest, as 1.3 makes them |
| `pages[v].page_hash` | 1.6 `page_hash` of that page on that version: the value the log's steps on that page carry |
| `pages[v].screenshot` (optional) | 1.2 harness (`PageHandle.raw`), sized `width` x `height` px |
| `pages[v].changed_ids`, `edit` | 1.6: what the edit changed |

## Rules across the two files (`validate`)

- Each session's `page_version` must be in `pages.json`, and at least one of its steps must be on that page
  (same `page_hash`).
- For steps on that page: `section` (when not null) must be one of its sections, and `target.id` one of its
  elements (or sections, for a `scroll_to`).
- Steps on other pages are not checked against a layout. They are counted in one warning.
- Fork rule (3.2): on an edited page, the steps before `first_exposure_step` (all of them when it is null) must
  equal the baseline session of the same shopper in the same crowd, apart from `page_hash`. A difference is a warning.

## What the viewer derives

Each session gets one outcome word, in this order: `checkout`, `error`, `cart` (added to cart, then left or hit
the step cap), `left`, `step cap`. A cart is marked at `add_to_cart_at`, not at the session's last step.

## Commands

```
cd docs/visualizer-mockup && python3 gen_mock_sessions.py   # generate mock data
python3 -m ecosim.visualization validate DIR                          # exit 1 on any error
python3 -m ecosim.visualization capture --store tamsin-hollow --out DIR A=/cart.html   # real pages: 1.3 reader + screenshot
python3 -m ecosim.visualization serve --data DIR --port 8001          # validates first, still serves
```

A real run, start to finish (the entry page's hash is `steps[0].page_hash` of any session in the file):

```
mkdir DIR && cp results/2.5-smoke.jsonl DIR/sessions.jsonl
python3 -m ecosim.visualization capture --store tamsin-hollow --out DIR --hash A=pv-… A=/index.html
python3 -m ecosim.visualization serve --data DIR
```

## Mock data

`docs/visualizer-mockup/gen_mock_sessions.py` writes its sessions through the real logger, fed with made-up
observations, so the mock file has the real format by construction: 60 shoppers on versions A and B of a
one-page store. `ecosim/visualization/records.py` builds `pages.json` only.

## Open

- **Sessions cross pages; the viewer shows one page per version.** Lanes and the detail panel show every step.
  The page and replay views can only place steps taken on the page in `pages.json`; the rest are counted
  ("N steps on other pages") and drawn at a fallback spot. In the 2.5 smoke run, 183 of 200 steps are on other
  pages (mostly the product page each shopper chose). Showing those needs a decision on how the views handle
  several pages.
- Element ids on a page can change after the shopper acts (an option picked, a cart count). A step whose target
  is not in the captured layout is an error today; relax it to a warning if real runs hit it.
- A crowd run with `variant: "no_persona"` gives every session the id `<crowd>/none/<version>` (logger rule), so
  such a file holds at most one session per version before ids repeat.
- Measured layouts round edges: adjacent sections may share 1 px, and the last section may end 1 px past the page height. The validator allows 1 px.
- A `<section>` or loose block without a heading still shows its `s-` id.
- `screenshot` must be a plain relative path to an image file (png, jpg, jpeg, webp, gif, avif): no scheme, drive letter, backslash or `..`.
