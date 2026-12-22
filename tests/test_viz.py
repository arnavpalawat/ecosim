"""Tests for ecosim.visualization: the viewer reads real session logs (docs/logs.md) plus its own pages.json."""

from __future__ import annotations

import copy
import functools
import http.client
import json
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from types import SimpleNamespace as NS

from ecosim.config.action_config import Action
from ecosim.simulation.episode_logger import SessionLog, validate_record
from ecosim.visualization import records, schema
from ecosim.visualization.server import Handler

ROOT = Path(__file__).resolve().parents[1]
MOCK = ROOT / "docs" / "visualizer-mockup"


# ---------------------------------------------------------------- fixtures

def make_elements():
    return [
        {"id": "h1", "role": "heading", "text": "Hello", "changed": False},
        {"id": "buy", "role": "button", "text": "Buy", "changed": False},
    ]


def make_pages(**page_over):
    page = {
        "page_hash": "sha256:aaaa",
        "edit": None,
        "height": 1000,
        "changed_ids": [],
        "sections": [
            {"name": "hero", "y": 0, "height": 400, "elements": [make_elements()[0]]},
            {"name": "features", "y": 400, "height": 600, "elements": [make_elements()[1]]},
        ],
    }
    page.update(page_over)
    return {
        "schema_version": "0.2-draft",
        "store": "s",
        "viewport": {"width": 1280, "height": 800},
        "pages": {"A": page},
    }


HASH = {"A": "sha256:aaaa", "B": "sha256:bbbb"}


def fake_obs(in_view):
    """What the logger reads from an observation of the make_pages() page, with one section filling the screen."""
    top, bottom = {"hero": (0, 400), "features": (400, 1000)}[in_view]
    return NS(url="/index.html", obs_hash=f"sha256:{in_view}", viewport=NS(scroll_y=top, height=bottom - top),
              sections=[NS(id="hero", heading="Hero", tag="", y_top=0, y_bottom=400),
                        NS(id="features", heading="Features", tag="", y_top=400, y_bottom=1000)],
              elements=[NS(id="h1", role="heading", name="Hello"), NS(id="buy", role="button", name="Buy")])


def make_session(pid="p1", version="A", crowd="c1", edit=None, forked_from=None, persona=True, end="step_cap"):
    """A real record from the real logger: scroll from hero to features, then click Buy (an add to cart).
    On version B the Buy button is what the edit changed, so the second step is the first exposure."""
    log = SessionLog.start(crowd_id=crowd, store="s", page_version=version, edit=edit, entry_path="/index.html",
                           seed=1, model="m", prompt_commit="abc1234", variant="full" if persona else "no_persona",
                           persona={"persona_id": pid} if persona else None, forked_from=forked_from,
                           started_at="2026-12-22T18:00:00Z")
    state = {"stage": "explore", "beliefs": [], "doubts": [], "intention": "look"}
    plain = NS(purchase_intent=False, purchase_kind=None, navigated=False, error=None)
    buy = NS(purchase_intent=True, purchase_kind="add_to_cart", navigated=False, error=None)
    log.add_step(obs=fake_obs("hero"), state=state, action=Action("scroll_to", "features"), info=plain,
                 page_hash=HASH[version], exposed=False)
    log.add_step(obs=fake_obs("features"), state=state, action=Action("click", "buy"), info=buy,
                 page_hash=HASH[version], exposed=version == "B")
    if end == "leave":
        log.add_step(obs=fake_obs("features"), state=state, action=Action("leave"), info=plain,
                     page_hash=HASH[version], exposed=version == "B")
    return log.finish(end)


def two_page_docs():
    """Pages A and B, and one shopper's session on each; the B session forks from A at its first exposure."""
    pages = make_pages()
    b = copy.deepcopy(pages["pages"]["A"])
    b.update(page_hash=HASH["B"], edit="edit-1", changed_ids=["buy"])
    pages["pages"]["B"] = b
    base = make_session()
    fork = make_session(version="B", edit="edit-1", forked_from={"session_id": base["session_id"], "step": 1})
    return pages, base, fork


def bundle(sessions=None, pages=None):
    return schema.check_bundle(sessions if sessions is not None else [make_session()], pages or make_pages())


def joined(problems):
    return "\n".join(problems)


def write_dir(path, sessions, pages):
    path.mkdir(parents=True, exist_ok=True)
    (path / "sessions.jsonl").write_text("".join(json.dumps(s) + "\n" for s in sessions))
    (path / "pages.json").write_text(json.dumps(pages))
    return path


# ---------------------------------------------------------------- valid baseline

def test_minimal_valid_bundle_clean():
    errors, warnings = bundle()
    assert errors == []
    assert warnings == []


def test_unknown_role_allowed():
    pages = make_pages()
    pages["pages"]["A"]["sections"][0]["elements"][0]["role"] = "carousel"
    errors, _ = bundle(pages=pages)
    assert errors == []


# ---------------------------------------------------------------- session rules

def test_a_record_from_the_real_logger_needs_no_mapping():
    for rec in (make_session(), make_session(end="leave"), make_session(persona=False)):
        assert rec["schema_version"] == schema.SESSION_SCHEMA_VERSION == "1.0"
        assert schema.check_session(rec) == []


def break_end(r): r["outcome"]["end"] = "bought"
def break_numbering(r): r["steps"][1]["step"] = 9
def break_missing(r): del r["prompt_commit"]
def break_action(r): r["steps"][1]["action"] = {"type": "click", "id": "buy"}
def break_exposed(r): r["steps"][0]["exposed"] = True


@pytest.mark.parametrize("breaker", [break_end, break_numbering, break_missing, break_action, break_exposed])
def test_session_rules_are_the_loggers_rules(breaker):
    rec = make_session()
    breaker(rec)
    problems = schema.check_session(rec)
    assert problems and problems == validate_record(rec)


def test_the_retired_draft_format_is_rejected():
    draft = {"schema_version": "0.2-draft", "session_id": "s1", "store": "s", "page_version": "A",
             "page_hash": HASH["A"], "seed": 1, "persona": {"persona_id": "p1"}, "first_exposure_step": None,
             "steps": [{"step": 0, "section": "hero", "state": {"stage": "explore", "beliefs": [], "doubts": [],
                                                                  "intention": "look"},
                        "action": {"type": "click", "id": "buy"}}],
             "outcome": {"type": "add_to_cart", "step": 0, "section": "hero"}}
    assert schema.check_session(draft)
    assert schema.check_session("not a record") and schema.check_session(None)


# ---------------------------------------------------------------- bundle / cross-file rules

def test_problem_names_session_id_in_bundle():
    bad = make_session(pid="weird-id")
    bad["steps"][1]["step"] = 9
    errors, _ = bundle([bad])
    assert "c1/weird-id/A" in joined(errors)


def test_duplicate_session_id():
    errors, _ = bundle([make_session(), make_session()])
    assert errors == ["session c1/p1/A: duplicate session_id"]


def test_same_shopper_in_two_crowds_is_fine():
    assert bundle([make_session(), make_session(crowd="c2")]) == ([], [])


def test_session_without_a_persona_is_fine():
    assert bundle([make_session(persona=False)]) == ([], [])


def test_unknown_page_version():
    errors, _ = bundle([make_session(version="B", edit="edit-1")])
    assert errors == ["session c1/p1/B: page_version 'B' is not in pages.json"]


def test_no_step_on_the_page_is_an_error():
    pages = make_pages(page_hash="sha256:other")
    errors, warnings = bundle(pages=pages)
    assert len(errors) == 1 and "no step is on page A" in errors[0] and warnings == []


def test_steps_on_other_pages_are_counted_in_one_warning():
    a, b = make_session(), make_session(pid="p2", end="leave")
    a["steps"][1].update(page_hash="pv-product", section="s-elsewhere")   # ids of a page pages.json does not have
    a["steps"][1]["action"]["target"] = a["steps"][1]["target"]["id"] = "e-elsewhere"
    a["outcome"]["section"] = "s-elsewhere"
    b["steps"][2]["page_hash"] = b["steps"][1]["page_hash"] = "pv-product"
    assert validate_record(a) == [] and validate_record(b) == []
    errors, warnings = bundle([a, b, make_session(pid="p3")])
    assert errors == []
    assert len(warnings) == 1 and warnings[0].startswith("3 step(s) in 2 session(s) are on pages that are not in")


def test_unknown_section():
    s = make_session()
    s["steps"][0]["section"] = "nowhere"
    errors, _ = bundle([s])
    assert errors == ["session c1/p1/A: steps[0].section 'nowhere' is not a section of page A"]


def test_null_section_is_allowed():
    s = make_session()
    s["steps"][0]["section"] = None
    assert bundle([s]) == ([], [])


def test_unresolved_element_target():
    s = make_session()
    s["steps"][1]["action"]["target"] = s["steps"][1]["target"]["id"] = "ghost"
    errors, _ = bundle([s])
    assert errors == ["session c1/p1/A: steps[1].target.id 'ghost' is not an element of page A"]


def test_scroll_target_must_be_a_section_not_an_element():
    s = make_session()
    s["steps"][0]["action"]["target"] = s["steps"][0]["target"]["id"] = "buy"
    errors, _ = bundle([s])
    assert errors == ["session c1/p1/A: steps[0].target.id 'buy' is not a section of page A"]


def test_fork_prefix_matching_has_no_warning():
    pages, base, fork = two_page_docs()
    assert fork["first_exposure_step"] == 1 and fork["steps"][0]["page_hash"] != base["steps"][0]["page_hash"]
    assert schema.check_bundle([base, fork], pages) == ([], [])
    assert schema.check_bundle([fork, base], pages) == ([], [])


def test_fork_prefix_mismatch_is_warning_not_error():
    pages, base, fork = two_page_docs()
    fork["steps"][0]["state"]["intention"] = "something else"
    errors, warnings = schema.check_bundle([base, fork], pages)
    assert errors == []
    assert warnings == ["session c1/p1/B: steps[:1] differ from baseline session c1/p1/A (fork at first exposure)"]


def test_fork_check_ignores_steps_from_the_first_exposure_on():
    pages, base, fork = two_page_docs()
    fork["steps"][1]["state"]["intention"] = "the edit changed my mind"
    assert schema.check_bundle([base, fork], pages) == ([], [])


def test_never_exposed_session_is_compared_in_full():
    pages, base, fork = two_page_docs()
    for s in fork["steps"]:
        s["exposed"] = False
    fork["first_exposure_step"] = None
    assert schema.check_bundle([base, fork], pages) == ([], [])
    fork["steps"][1]["state"]["intention"] = "drifted"
    errors, warnings = schema.check_bundle([base, fork], pages)
    assert errors == [] and len(warnings) == 1 and "steps[:2]" in warnings[0]


def test_malformed_record_is_reported_once_and_skips_the_cross_file_rules():
    bad = make_session()
    bad["page_version"] = ["A"]
    bad["persona"] = {"persona_id": ["x"]}
    errors, _ = bundle([bad, "junk"])
    assert errors and all(e.startswith(("session c1/p1/A:", "session #2:")) for e in errors)


# ---------------------------------------------------------------- pages rules

def test_pages_valid():
    assert schema.check_pages(make_pages()) == []


def test_sections_overlap():
    pages = make_pages()
    pages["pages"]["A"]["sections"][1]["y"] = 300
    assert schema.check_pages(pages) != []


def _sec(name, y, h, **kw):
    return {"name": name, "y": y, "height": h, "elements": [], **kw}


def test_nested_sections_are_allowed():
    # 1.3 makes nested containers their own sections (e.g. a nav inside a header).
    pages = make_pages(sections=[_sec("s-header", 0, 200), _sec("s-nav", 40, 80), _sec("s-main", 200, 800)],
                       height=1000)
    assert schema.check_pages(pages) == []


def test_partial_overlap_is_rejected_even_when_sorted():
    pages = make_pages(sections=[_sec("s-a", 0, 300), _sec("s-b", 200, 300)], height=1000)
    assert any("partially overlaps" in p for p in schema.check_pages(pages))


def test_section_label_must_be_a_string():
    ok = make_pages(sections=[_sec("s-a", 0, 1000, label="Pricing")], height=1000)
    bad = make_pages(sections=[_sec("s-a", 0, 1000, label=5)], height=1000)
    assert schema.check_pages(ok) == []
    assert any("label" in p for p in schema.check_pages(bad))


def test_sections_unsorted():
    pages = make_pages()
    pages["pages"]["A"]["sections"].reverse()
    assert schema.check_pages(pages) != []


def test_sections_exceed_height():
    pages = make_pages(height=900)
    assert schema.check_pages(pages) != []


def test_sections_empty():
    pages = make_pages(sections=[])
    assert schema.check_pages(pages) != []


def test_duplicate_section_name():
    pages = make_pages()
    pages["pages"]["A"]["sections"][1]["name"] = "hero"
    assert schema.check_pages(pages) != []


def test_duplicate_element_id():
    pages = make_pages()
    pages["pages"]["A"]["sections"][1]["elements"][0]["id"] = "h1"
    assert schema.check_pages(pages) != []


def test_nonpositive_page_height():
    assert schema.check_pages(make_pages(height=0)) != []


def test_pages_optional_fields_ok():
    pages = make_pages(width=1440, screenshot="a.png")
    pages["pages"]["A"]["sections"][0]["x"] = 0
    pages["pages"]["A"]["sections"][0]["width"] = 1440
    pages["pages"]["A"]["sections"][0]["elements"][0]["box"] = {"x": 0, "y": 0, "w": 10, "h": 10}
    assert schema.check_pages(pages) == []


# ---------------------------------------------------------------- load / validate_dir

def test_load_sessions_bad_json_names_line(tmp_path):
    p = tmp_path / "s.jsonl"
    p.write_text(json.dumps({"a": 1}) + "\n{not json\n")
    with pytest.raises(ValueError, match="line 2"):
        schema.load_sessions(p)


def test_load_sessions_non_object_line(tmp_path):
    p = tmp_path / "s.jsonl"
    p.write_text("[1, 2]\n")
    with pytest.raises(ValueError, match="line 1"):
        schema.load_sessions(p)


def test_load_sessions_skips_blank_lines(tmp_path):
    p = tmp_path / "s.jsonl"
    p.write_text('\n{"a": 1}\n\n   \n{"b": 2}\n')
    assert schema.load_sessions(p) == [{"a": 1}, {"b": 2}]


def test_validate_dir_ok(tmp_path):
    d = write_dir(tmp_path / "d", [make_session()], make_pages())
    assert schema.validate_dir(d) == ([], [])


def test_validate_dir_missing_files_are_errors(tmp_path):
    d = tmp_path / "empty"
    d.mkdir()
    errors, _ = schema.validate_dir(d)
    assert errors
    d2 = write_dir(tmp_path / "only_pages", [], make_pages())
    (d2 / "sessions.jsonl").unlink()
    errors, _ = schema.validate_dir(d2)
    assert errors


# ---------------------------------------------------------------- records


def test_page_layout_default_height_and_key_order():
    sections = [
        {"name": "a", "y": 0, "height": 300, "elements": []},
        {"name": "b", "y": 300, "height": 450, "elements": []},
    ]
    pg = records.page_layout(page_hash="sha256:x", sections=sections)
    assert pg["height"] == 750
    assert list(pg) == ["page_hash", "edit", "height", "changed_ids", "sections"]
    assert pg["edit"] is None and list(pg["changed_ids"]) == []


def test_page_layout_optional_keys():
    sections = [{"name": "a", "y": 0, "height": 300, "elements": []}]
    pg = records.page_layout(page_hash="h", sections=sections, width=1440, screenshot="a.png",
                             edit="e", changed_ids=["x"])
    assert list(pg) == ["page_hash", "edit", "height", "changed_ids", "sections", "width", "screenshot"]
    assert pg["width"] == 1440 and pg["screenshot"] == "a.png"


def test_page_layout_invalid_raises():
    sections = [
        {"name": "a", "y": 0, "height": 300, "elements": []},
        {"name": "b", "y": 100, "height": 300, "elements": []},
    ]
    with pytest.raises(ValueError):
        records.page_layout(page_hash="h", sections=sections)


def test_pages_doc_shape():
    pg = records.page_layout(page_hash="h", sections=[{"name": "a", "y": 0, "height": 10, "elements": []}])
    doc = records.pages_doc(store="s", pages={"A": pg})
    assert doc["schema_version"] == schema.SCHEMA_VERSION
    assert doc["store"] == "s"
    assert doc["viewport"] == {"width": 1280, "height": 800}
    assert doc["pages"] == {"A": pg}
    assert schema.check_pages(doc) == []


def test_pages_doc_version_is_the_viewers_own():
    assert schema.SCHEMA_VERSION == "0.2-draft" != schema.SESSION_SCHEMA_VERSION
    assert records.pages_doc(store="s", pages={})["schema_version"] == "0.2-draft"


def test_records_module_builds_pages_only():
    # Session logs have one writer, the 2.4 logger. Nothing here may grow a second one.
    assert not hasattr(records, "SessionRecorder") and not hasattr(records, "append_jsonl")


# ---------------------------------------------------------------- CLI

def run_cli(*args):
    return subprocess.run([sys.executable, "-m", "ecosim.visualization", *args], cwd=ROOT, capture_output=True,
                          text=True, timeout=60)


def test_cli_validate_ok(tmp_path):
    d = write_dir(tmp_path / "ok", [make_session()], make_pages())
    r = run_cli("validate", str(d))
    assert r.returncode == 0, r.stdout + r.stderr


def test_cli_validate_invalid(tmp_path):
    bad = make_session()
    bad["steps"][0]["step"] = 7
    d = write_dir(tmp_path / "bad", [bad], make_pages())
    r = run_cli("validate", str(d))
    assert r.returncode == 1
    assert "error:" in r.stdout + r.stderr


def test_cli_validate_warning_only_exits_zero(tmp_path):
    pages, base, fork = two_page_docs()
    fork["steps"][0]["state"]["intention"] = "something else"
    d = write_dir(tmp_path / "warn", [base, fork], pages)
    r = run_cli("validate", str(d))
    assert r.returncode == 0
    assert "warning:" in r.stdout + r.stderr


# ---------------------------------------------------------------- serve

@pytest.fixture()
def server(tmp_path):
    d = write_dir(tmp_path / "data", [make_session()], make_pages())
    handler = functools.partial(Handler, directory=str(d))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield srv.server_address[1]
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5)


def get(port, path):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def test_serve_index_wrapped(server):
    status, body = get(server, "/")
    assert status == 200
    assert body.decode().lower().startswith("<!doctype html>")


def test_serve_replay_js(server):
    status, body = get(server, "/replay.js")
    assert status == 200 and len(body) > 0


def test_serve_data_file(server):
    status, body = get(server, "/sessions.jsonl")
    assert status == 200
    assert json.loads(body.decode().splitlines()[0])["session_id"] == "c1/p1/A"


def test_serve_traversal_404(server):
    for path in ("/../../AGENTS.md", "/%2e%2e/%2e%2e/AGENTS.md", "/..%2f..%2fAGENTS.md"):
        status, _ = get(server, path)
        assert status == 404, path


# ---------------------------------------------------------------- shipped mock data

def test_shipped_mock_data_clean():
    assert schema.validate_dir(MOCK) == ([], [])


def test_shipped_mock_sessions_are_real_format_ab_pairs():
    recs = schema.load_sessions(MOCK / "sessions.jsonl")
    assert len(recs) == 120 and all(validate_record(r) == [] for r in recs)
    by = {(r["persona"]["persona_id"], r["page_version"]): r for r in recs}
    assert len(by) == 120 and {v for _, v in by} == {"A", "B"}
    pages = json.loads((MOCK / "pages.json").read_text())["pages"]
    for (pid, v), r in by.items():
        assert {s["page_hash"] for s in r["steps"]} == {pages[v]["page_hash"]}
        assert r["seed"] == by[(pid, "A")]["seed"]
        if v == "B":
            k = r["first_exposure_step"]
            assert r["forked_from"] == {"session_id": by[(pid, "A")]["session_id"],
                                        "step": len(r["steps"]) if k is None else k}
        else:
            assert r["forked_from"] is None and r["first_exposure_step"] is None
    ends = {r["outcome"]["end"] for r in recs}
    assert "leave" in ends and any(r["outcome"]["add_to_cart"] for r in recs)


def test_mock_generator_reproduces_the_shipped_files(tmp_path):
    r = subprocess.run([sys.executable, str(MOCK / "gen_mock_sessions.py"), "--out", str(tmp_path / "sessions.jsonl"),
                        "--pages-out", str(tmp_path / "pages.json")], cwd=tmp_path, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr
    for name in ("sessions.jsonl", "pages.json"):
        assert (tmp_path / name).read_text() == (MOCK / name).read_text(), name


# ---------------------------------------------------------------- review fixes


def test_unhashable_section_name_and_element_id_do_not_crash():
    pg = make_pages()
    pg["pages"]["A"]["sections"][0]["name"] = ["x"]
    pg["pages"]["A"]["sections"][0]["elements"][0]["id"] = ["x"]
    errs, _ = bundle(pages=pg)
    assert "name must be a string" in joined(errs)


def test_non_object_page_value_does_not_crash():
    pg = make_pages()
    pg["pages"]["A"] = 5
    errs, _ = bundle(pages=pg)
    assert "must be an object" in joined(errs)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_numbers_rejected(bad):
    pg = make_pages()
    pg["pages"]["A"]["height"] = bad
    assert "height" in joined(schema.check_pages(pg))


@pytest.mark.parametrize("w", [0, -5])
def test_viewport_must_be_positive(w):
    pg = make_pages()
    pg["viewport"]["width"] = w
    assert "viewport" in joined(schema.check_pages(pg))


def test_page_layout_copies_sections():
    secs = [{"name": "hero", "y": 0, "height": 100, "elements": []}]
    pg = records.page_layout(page_hash="h", sections=secs)
    secs[0]["name"] = "x"
    assert pg["sections"][0]["name"] == "hero"


@pytest.mark.parametrize("secs", [[5], [{"name": "a", "y": "0", "height": 10, "elements": []}]])
def test_page_layout_malformed_sections_raise_value_error(secs):
    with pytest.raises(ValueError):
        records.page_layout(page_hash="h", sections=secs)


@pytest.mark.parametrize("sc", ["http://evil/x.png", "C:/x.png", "..\\x.png", "a\\b.png", "/x.png",
                                "../x.png", "shot.txt"])
def test_screenshot_must_be_safe_relative_image(sc):
    pg = make_pages()
    pg["pages"]["A"]["screenshot"] = sc
    assert "screenshot" in joined(schema.check_pages(pg))


def test_screenshot_plain_relative_ok():
    pg = make_pages()
    pg["pages"]["A"]["screenshot"] = "shots/a.png"
    assert not schema.check_pages(pg)


def test_symlinked_screenshot_outside_data_warns(tmp_path):
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"x")
    pg = make_pages()
    pg["pages"]["A"]["screenshot"] = "a.png"
    d = write_dir(tmp_path / "data", [make_session()], pg)
    (d / "a.png").symlink_to(outside)
    _, w = schema.validate_dir(d)
    assert "outside the data folder" in joined(w)


def test_serve_does_not_follow_symlink_out_of_data(tmp_path):
    (tmp_path / "secret.txt").write_text("secret")
    d = tmp_path / "data"
    d.mkdir()
    (d / "link.txt").symlink_to(tmp_path / "secret.txt")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(d)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1])
        c.request("GET", "/link.txt")
        assert c.getresponse().status == 404
    finally:
        srv.shutdown()
        srv.server_close()


def test_deeply_nested_json_is_reported_not_raised(tmp_path):
    d = write_dir(tmp_path / "d", [make_session()], make_pages())
    (d / "sessions.jsonl").write_text("[" * 100000 + "]" * 100000 + "\n")
    errs, _ = schema.validate_dir(d)
    assert errs


def test_cli_serve_survives_validator_crash(monkeypatch, capsys):
    from ecosim.visualization import __main__ as cli
    monkeypatch.setattr(cli, "_validate", lambda p: 1 / 0)
    monkeypatch.setattr(cli.server, "main", lambda argv: None)
    assert cli.main(["serve", "--data", "x"]) == 0
    assert "validator crashed" in capsys.readouterr().out


def test_cli_serve_port_in_use_is_one_line(monkeypatch, capsys):
    from ecosim.visualization import __main__ as cli
    monkeypatch.setattr(cli, "_validate", lambda p: 0)

    def boom(argv):
        raise OSError("Address already in use")
    monkeypatch.setattr(cli.server, "main", boom)
    assert cli.main(["serve", "--data", "x"]) == 1
    assert "cannot serve" in capsys.readouterr().out


# ---------------------------------------------------------------- 1.3 reader adapter (shapes from docs/reader.md §2)

def reader_obs(mode="layout"):
    """An Observation.to_dict() as docs/reader.md describes it: a header with a nested nav, then two sections."""
    lay = mode == "layout"
    sec = lambda sid, heading, top, bottom, els: {  # noqa: E731
        "id": sid, "heading": heading, "level": 2 if heading else 0, "text": "", "element_ids": els,
        "y_top": top if lay else None, "y_bottom": bottom if lay else None,
        "in_view": (top < 800) if lay else None, "position": ("in_view" if top < 800 else "below") if lay else None}
    el = lambda eid, sid, role, name, box, value=None: {  # noqa: E731
        "id": eid, "section_id": sid, "role": role, "name": name, "value": value,
        "options": ["12 x 16 in", "18 x 24 in"] if role == "select" else None, "href": None, "disabled": False,
        "in_view": True if lay else None, "size": "medium" if lay else None, "low_contrast": False if lay else None,
        "y": box[1] if lay else None, "box": list(box) if lay else None}
    return {
        "url": "/products/dune-gradient-print.html", "title": "Dune Gradient Print", "mode": mode,
        "sections": [sec("s-00000001", "", 0, 90, ["e-00000001"]),
                     sec("s-00000002", "", 20, 70, ["e-00000002"]),          # nav nested in the header
                     sec("s-00000003", "Dune Gradient Print", 90, 900, ["e-00000003", "e-00000004"]),
                     sec("s-00000004", "Shipping", 900, 1400, [])],
        "elements": [el("e-00000001", "s-00000001", "link", "Tamsin Hollow", (24, 30, 160, 30)),
                     el("e-00000002", "s-00000002", "link", "Wall art", (900, 32, 80, 24)),
                     el("e-00000003", "s-00000003", "select", "Size", (640, 400, 300, 44), value="12 x 16 in"),
                     el("e-00000004", "s-00000003", "button", "Add to cart", (640, 470, 300, 52))],
        "viewport": {"width": 1280, "height": 800, "scroll_y": 0, "page_height": 1400, "scrolled_pct": 0} if lay else None,
        "text": "PAGE: …", "token_estimate": 2, "truncated": False, "omitted_chars": 0, "obs_hash": "sha256:0123456789abcdef"}


def test_reader_layout_maps_to_a_valid_page():
    from ecosim.visualization.from_reader import page_from_observation
    pg = page_from_observation(reader_obs(), page_hash="sha256:page-a")
    assert [s["name"] for s in pg["sections"]] == ["s-00000001", "s-00000002", "s-00000003", "s-00000004"]
    hdr, nav, main, ship = pg["sections"]
    assert (hdr["y"], hdr["height"], nav["y"], nav["height"]) == (0, 90, 20, 50)
    assert "label" not in hdr and main["label"] == "Dune Gradient Print"
    sel, btn = main["elements"]
    assert sel == {"id": "e-00000003", "role": "select", "text": "Size: 12 x 16 in", "changed": False,
                   "box": {"x": 640, "y": 400, "w": 300, "h": 44}}
    assert btn["text"] == "Add to cart" and ship["elements"] == []
    assert pg["height"] == 1400 and "width" not in pg      # 1280 is the default, so it is left out
    doc = {"schema_version": schema.SCHEMA_VERSION, "store": "tamsin-hollow",
           "viewport": {"width": 1280, "height": 800}, "pages": {"A": pg}}
    assert schema.check_pages(doc) == []


def test_reader_sections_without_a_heading_are_labelled_by_their_tag():
    from ecosim.visualization.from_reader import page_from_observation
    obs = reader_obs()
    obs["sections"][0]["tag"], obs["sections"][1]["tag"] = "header", "nav"
    obs["sections"][2]["tag"], obs["sections"][3]["tag"] = "main", "section"
    obs["sections"][3]["heading"] = ""
    labels = {s["name"]: s.get("label") for s in page_from_observation(obs, page_hash="sha256:x")["sections"]}
    assert labels == {"s-00000001": "(header)", "s-00000002": "(navigation)", "s-00000003": "Dune Gradient Print",
                      "s-00000004": None}   # a headingless <section> has no better name than its id
    assert all(s.get("label") is None or s["label"] for s in
               page_from_observation(reader_obs(), page_hash="sha256:x")["sections"])  # no tag field: as before


def test_reader_changed_ids_and_edit_are_carried():
    from ecosim.visualization.from_reader import page_from_observation
    pg = page_from_observation(reader_obs(), page_hash="sha256:page-b", edit="price-above-fold",
                               changed_ids=["e-00000004"])
    assert pg["edit"] == "price-above-fold" and pg["changed_ids"] == ["e-00000004"]
    changed = {e["id"]: e["changed"] for s in pg["sections"] for e in s["elements"]}
    assert changed == {"e-00000001": False, "e-00000002": False, "e-00000003": False, "e-00000004": True}


def test_reader_static_mode_is_refused():
    from ecosim.visualization.from_reader import page_from_observation
    with pytest.raises(ValueError, match="layout-mode"):
        page_from_observation(reader_obs("static"), page_hash="sha256:x")


def test_reader_accepts_an_object_with_to_dict_and_skips_flat_sections():
    from ecosim.visualization.from_reader import page_from_observation
    d = reader_obs()
    d["sections"].append({**d["sections"][-1], "id": "s-00000005", "y_top": 1400, "y_bottom": 1400})

    class Obs:
        def to_dict(self):
            return d

    pg = page_from_observation(Obs(), page_hash="sha256:x")
    assert "s-00000005" not in [s["name"] for s in pg["sections"]]
    with pytest.raises(ValueError):
        page_from_observation(object(), page_hash="sha256:x")


def test_one_pixel_of_rounding_is_tolerated_but_two_is_not():
    # Real 1.3 reads (tamsin-hollow home page): "Featured" 648-1094, "Shop by category" 1093-1411, and the footer
    # ending 1 px past page_height.
    ok = make_pages(sections=[_sec("s-a", 648, 446), _sec("s-b", 1093, 318), _sec("s-f", 1411, 216)], height=1626)
    assert schema.check_pages(ok) == []
    bad = make_pages(sections=[_sec("s-a", 648, 446), _sec("s-b", 1092, 318)], height=1626)
    assert any("partially overlaps" in p for p in schema.check_pages(bad))
    too_tall = make_pages(sections=[_sec("s-a", 0, 1628)], height=1626)
    assert schema.check_pages(too_tall) != []


def test_capture_reads_a_real_store_page_into_a_valid_data_folder(tmp_path):
    # Runs the 1.2 browser and the 1.3 reader on the local mock store (no network beyond 127.0.0.1).
    import struct
    from ecosim.visualization import __main__ as cli
    rc = cli.main(["capture", "--store", "tamsin-hollow", "--out", str(tmp_path), "--hash", "A=sha256:cart",
                   "A=/cart.html"])
    assert rc == 0
    doc = json.loads((tmp_path / "pages.json").read_text())
    pg = doc["pages"]["A"]
    assert pg["page_hash"] == "sha256:cart" and schema.check_pages(doc) == []
    assert all(s["name"].startswith("s-") for s in pg["sections"])
    assert any(e["id"].startswith("e-") and "box" in e for s in pg["sections"] for e in s["elements"])
    w, h = struct.unpack(">II", (tmp_path / pg["screenshot"]).read_bytes()[16:24])
    assert (w, h) == (pg.get("width", 1280), pg["height"])   # the replay lays dots over this image


def test_capture_refuses_urls_instead_of_site_paths(tmp_path, capsys):
    from ecosim.visualization import __main__ as cli
    assert cli.main(["capture", "--store", "tamsin-hollow", "--out", str(tmp_path), "A=https://example.com/"]) == 1
    assert "site paths" in capsys.readouterr().out and not (tmp_path / "pages.json").exists()
