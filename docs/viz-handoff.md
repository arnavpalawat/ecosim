# Viewer handoff: real data into the crowd viewer

Schema version `0.2-draft`, **proposed** (decision 0015). The lead freezes names at 2.4 with the human's OK.

The viewer reads one folder with two files, plus any images `pages.json` points to. The viewer only reads and
validates. It never writes real logs: there is one producer, 2.4's `ecosim/simulation/episode_logger.py`.

## The two files

`sessions.jsonl`: one session per line (one persona on one page version). `pages.json`: the layout of each page version the sessions ran on. Rules live in `ecosim/visualization/schema.py`; `validate` enforces them.

| Field | Comes from |
|---|---|
| `persona` | 2.2 persona sampler (`ecosim.profile.profile_sampler.Persona`, field for field) |
| `steps[].state` (stage, beliefs, doubts, intention) | 2.3 mental state |
| `steps[].action` (+ `target`) | 1.4 action vocabulary, as executed |
| `steps[]`, `outcome`, `usage`, `latency_ms`, `obs_hash` | 2.4 episode logger, fed by the 2.5 shopper loop. `section` is the 1.3 `Section.id` the shopper is in |
| `pages[v].sections`, element `id`/`role`/`text`/`box` | 1.3 reader in layout mode, through `from_reader.page_from_observation`: `name = Section.id`, `label = heading`, `y = y_top`, `height = y_bottom - y_top`; element `text` is the accessible name (plus value for selects and inputs), `box = Element.box`. Ids are 1.3's `s-…`/`e-…`, never minted here. Sections may nest, as 1.3 makes them |
| `pages[v].screenshot` (optional) | 1.2 harness (`PageHandle.raw`), keyed by the page's `obs_hash`, sized `width` x `height` px |
| `pages[v].changed_ids`, `first_exposure_step` | 1.6: changed ids, and the step a shopper first sees one |
| `crowd_id`, `seed`, `edit`, `page_version`, `page_hash` | 3.1 crowd: the same `seed` per persona across page versions. `page_hash` names the page version (1.6 / 3.2), not the scroll-dependent `obs_hash` |

Fork rule (3.2): on an edited page, `steps[:first_exposure_step]` must equal the baseline session of the same persona. `validate` warns when it does not.

## Commands

```
cd docs/visualizer-mockup && python3 gen_mock_sessions.py   # generate mock data
python3 -m ecosim.visualization validate DIR                          # exit 1 on any error
python3 -m ecosim.visualization capture --store tamsin-hollow --out DIR A=/cart.html   # real pages: 1.3 reader + screenshot
python3 -m ecosim.visualization serve --data DIR --port 8001          # validates first, still serves
```

## Mock data only

`ecosim/visualization/records.py` (`SessionRecorder`, `page_layout`, `pages_doc`) builds the mock data in
`docs/visualizer-mockup/`, checked against the same schema. It is not a writer for real runs, and it is removed
once 2.4's episode logger exists.

## Open

- Multi-page sessions: `url` per step is reserved. The viewer is single-page and ignores it.
- Element id stability depends on 1.3's frozen format. Ids must match across page versions for unchanged elements.
- `capture` reads real local store pages with the 1.3 reader and screenshots them; sessions on those pages wait for 2.4/2.5. Without a screenshot, the replay draws a wireframe of the real layout at its true positions.
- Measured layouts round edges: adjacent sections may share 1 px, and the last section may end 1 px past the page height. The validator allows 1 px.
- Sections without a heading show their `s-` id: 1.3 gives no other name for them.
- `screenshot` must be a plain relative path to an image file (png, jpg, jpeg, webp, gif, avif): no scheme, drive letter, backslash or `..`. Numbers must be finite; `append_jsonl` refuses NaN and Infinity.
