"""Tests for ecosim.visualization, written from the viewer data contract (schema_version 0.2-draft)."""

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


def make_state():
    return {
        "stage": "explore",
        "beliefs": [{"object": "o", "attribute": "a", "judgement": "j", "evidence": "e", "confidence": 0.5}],
        "doubts": [],
        "intention": "look",
    }


def make_session(sid="s1", pid="p1", version="A", page_hash="sha256:aaaa", **over):
    rec = {
        "schema_version": "0.2-draft",
        "session_id": sid,
        "crowd_id": "c1",
        "store": "s",
        "page_version": version,
        "page_hash": page_hash,
        "edit": None,
        "seed": 1,
        "model": "m",
        "persona": {"persona_id": pid},
        "first_exposure_step": None,
        "steps": [
            {"step": 0, "section": "hero", "state": make_state(), "action": {"type": "scroll_to", "section": "features"}},
            {"step": 1, "section": "features", "state": make_state(), "action": {"type": "click", "id": "buy"}},
        ],
        "outcome": {"type": "add_to_cart", "step": 1, "section": "features"},
    }
    rec.update(over)
    return rec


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


def test_constants():
    assert schema.SCHEMA_VERSION == "0.2-draft"
    assert "explore" in schema.STAGES and "confirm" in schema.STAGES
    assert "scroll_to" in schema.ACTION_TYPES and "leave" in schema.ACTION_TYPES
    assert "step_cap" in schema.OUTCOME_TYPES
    assert "heading" in schema.ROLES and "rating" in schema.ROLES


def test_optional_keys_may_be_absent():
    rec = make_session()
    for k in ("crowd_id", "edit", "model", "first_exposure_step"):
        rec.pop(k)
    assert schema.check_session(rec) == []


def test_unknown_role_allowed():
    pages = make_pages()
    pages["pages"]["A"]["sections"][0]["elements"][0]["role"] = "carousel"
    errors, _ = bundle(pages=pages)
    assert errors == []


# ---------------------------------------------------------------- session rules

@pytest.mark.parametrize("key", ["schema_version", "session_id", "store", "page_version", "page_hash",
                                 "seed", "persona", "steps", "outcome"])
def test_session_required_key_missing(key):
    rec = make_session()
    del rec[key]
    assert schema.check_session(rec) != []


def test_persona_id_required():
    rec = make_session(persona={"age_band": "18-24"})
    assert schema.check_session(rec) != []


def test_empty_steps_rejected():
    assert schema.check_session(make_session(steps=[])) != []


@pytest.mark.parametrize("key", ["step", "section", "state", "action"])
def test_step_required_key_missing(key):
    rec = make_session()
    del rec["steps"][0][key]
    assert schema.check_session(rec) != []


def test_bad_stage():
    rec = make_session()
    rec["steps"][0]["state"]["stage"] = "dither"
    assert schema.check_session(rec) != []


def test_bad_action_type():
    rec = make_session()
    rec["steps"][0]["action"] = {"type": "teleport"}
    assert schema.check_session(rec) != []


def test_bad_outcome_type():
    rec = make_session()
    rec["outcome"]["type"] = "win"
    assert schema.check_session(rec) != []


def test_step_index_mismatch():
    rec = make_session()
    rec["steps"][1]["step"] = 5
    assert schema.check_session(rec) != []


def test_outcome_step_mismatch():
    rec = make_session()
    rec["outcome"]["step"] = 0
    assert schema.check_session(rec) != []


def test_outcome_section_mismatch():
    rec = make_session()
    rec["outcome"]["section"] = "hero"
    assert schema.check_session(rec) != []


def test_leave_outcome_needs_leave_action():
    rec = make_session()
    rec["outcome"]["type"] = "leave"
    assert schema.check_session(rec) != []


def test_leave_outcome_with_leave_action_ok():
    rec = make_session()
    rec["steps"][1]["action"] = {"type": "leave"}
    rec["outcome"]["type"] = "leave"
    assert schema.check_session(rec) == []


@pytest.mark.parametrize("action", [
    {"type": "click"},
    {"type": "select_option", "value": "x"},
    {"type": "select_option", "id": "buy"},
    {"type": "set_quantity", "id": "buy"},
    {"type": "set_quantity", "n": 2},
    {"type": "set_quantity", "id": "buy", "n": 0},
    {"type": "scroll_to"},
    {"type": "search"},
])
def test_action_missing_required_arg(action):
    rec = make_session()
    rec["steps"][0]["action"] = action
    assert schema.check_session(rec) != []


@pytest.mark.parametrize("action", [
    {"type": "search", "text": "coffee"},
    {"type": "select_option", "id": "buy", "value": "x"},
    {"type": "set_quantity", "id": "buy", "n": 2},
    {"type": "back"},
    {"type": "read"},
])
def test_action_valid_forms(action):
    rec = make_session()
    rec["steps"][0]["action"] = action
    assert schema.check_session(rec) == []


def test_target_id_must_match_action_id():
    rec = make_session()
    rec["steps"][1]["action"]["target"] = {"id": "other", "role": "button", "text": "x"}
    assert schema.check_session(rec) != []


def test_target_id_matching_ok():
    rec = make_session()
    rec["steps"][1]["action"]["target"] = {"id": "buy", "role": "button", "text": "Buy"}
    assert schema.check_session(rec) == []


@pytest.mark.parametrize("k", [-1, 2, 99])
def test_first_exposure_out_of_range(k):
    assert schema.check_session(make_session(first_exposure_step=k)) != []


def test_first_exposure_in_range_ok():
    assert schema.check_session(make_session(first_exposure_step=1)) == []


def test_negative_usage_rejected():
    rec = make_session()
    rec["steps"][0]["usage"] = {"prompt_tokens": -1, "cached_tokens": 0, "completion_tokens": 0}
    assert schema.check_session(rec) != []


def test_problem_names_session_id_in_bundle():
    bad = make_session(sid="weird-id")
    bad["steps"][1]["step"] = 9
    errors, _ = bundle([bad])
    assert "weird-id" in joined(errors)


# ---------------------------------------------------------------- bundle / cross-file rules

def test_duplicate_session_id():
    a = make_session(sid="dup", pid="p1")
    b = make_session(sid="dup", pid="p2")
    errors, _ = bundle([a, b])
    assert errors and "dup" in joined(errors)


def test_duplicate_persona_and_page_version():
    a = make_session(sid="a", pid="p1")
    b = make_session(sid="b", pid="p1")
    errors, _ = bundle([a, b])
    assert errors and "p1" in joined(errors)


def test_unknown_page_version():
    errors, _ = bundle([make_session(version="Z")])
    assert errors and "Z" in joined(errors)


def test_page_hash_mismatch():
    errors, _ = bundle([make_session(page_hash="sha256:other")])
    assert errors


def test_unknown_section():
    s = make_session()
    s["steps"][0]["section"] = "nowhere"
    errors, _ = bundle([s])
    assert errors and "nowhere" in joined(errors)


def test_unresolved_action_id():
    s = make_session()
    s["steps"][1]["action"]["id"] = "ghost"
    errors, _ = bundle([s])
    assert errors and "ghost" in joined(errors)


def test_unresolved_target_id():
    s = make_session()
    s["steps"][1]["action"] = {"type": "read", "target": {"id": "ghost", "role": "text", "text": "t"}}
    errors, _ = bundle([s])
    assert errors and "ghost" in joined(errors)


def two_page_docs():
    pages = make_pages()
    b = copy.deepcopy(pages["pages"]["A"])
    b["page_hash"] = "sha256:bbbb"
    b["edit"] = "edit-1"
    pages["pages"]["B"] = b
    base = make_session(sid="a", pid="p1", version="A")
    fork = make_session(sid="b", pid="p1", version="B", page_hash="sha256:bbbb", edit="edit-1",
                        first_exposure_step=1)
    return pages, base, fork


def test_fork_prefix_matching_has_no_warning():
    pages, base, fork = two_page_docs()
    errors, warnings = schema.check_bundle([base, fork], pages)
    assert errors == []
    assert warnings == []


def test_fork_prefix_mismatch_is_warning_not_error():
    pages, base, fork = two_page_docs()
    fork["steps"][0]["action"] = {"type": "read"}
    errors, warnings = schema.check_bundle([base, fork], pages)
    assert errors == []
    assert warnings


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

def recorder(**over):
    kw = dict(session_id="r1", store="s", page_version="A", page_hash="sha256:aaaa", seed=3,
              persona={"persona_id": "p1"})
    kw.update(over)
    return records.SessionRecorder(**kw)


def add_two_steps(r):
    r.step(section="hero", state=make_state(), action={"type": "scroll_to", "section": "features"})
    r.step(section="features", state=make_state(), action={"type": "click", "id": "buy"})


def test_recorder_step_indices_and_return():
    r = recorder()
    s0 = r.step(section="hero", state=make_state(), action={"type": "read"})
    s1 = r.step(section="hero", state=make_state(), action={"type": "read"})
    assert (s0["step"], s1["step"]) == (0, 1)


def test_recorder_optional_step_keys_omitted():
    r = recorder()
    s = r.step(section="hero", state=make_state(), action={"type": "read"})
    assert list(s) == ["step", "section", "state", "action"]


def test_recorder_step_key_order_full():
    r = recorder()
    s = r.step(section="hero", state=make_state(), action={"type": "read"}, obs_hash="h",
               usage={"prompt_tokens": 1, "cached_tokens": 0, "completion_tokens": 1},
               latency_ms=5, url="/x")
    assert list(s) == ["step", "obs_hash", "section", "state", "action", "usage", "latency_ms", "url"]


def test_recorder_record_key_order_and_validity():
    r = recorder(crowd_id="c", edit=None, model="m")
    add_two_steps(r)
    rec = r.finish("add_to_cart")
    assert list(rec) == ["schema_version", "session_id", "crowd_id", "store", "page_version", "page_hash",
                         "edit", "seed", "model", "persona", "first_exposure_step", "steps", "outcome"]
    assert rec["outcome"] == {"type": "add_to_cart", "step": 1, "section": "features"}
    assert rec["schema_version"] == schema.SCHEMA_VERSION
    assert schema.check_session(rec) == []
    json.dumps(rec)


def test_mark_exposure_records_next_step_index():
    r = recorder()
    r.step(section="hero", state=make_state(), action={"type": "read"})
    r.mark_exposure()
    r.step(section="hero", state=make_state(), action={"type": "scroll_to", "section": "features"})
    r.step(section="features", state=make_state(), action={"type": "click", "id": "buy"})
    assert r.finish("add_to_cart")["first_exposure_step"] == 1


def test_mark_exposure_only_first_call_counts():
    r = recorder()
    r.mark_exposure()
    r.step(section="hero", state=make_state(), action={"type": "read"})
    r.mark_exposure()
    r.step(section="features", state=make_state(), action={"type": "click", "id": "buy"})
    assert r.finish("add_to_cart")["first_exposure_step"] == 0


def test_no_exposure_is_none():
    r = recorder()
    add_two_steps(r)
    assert r.finish("add_to_cart").get("first_exposure_step") is None


def test_finish_twice_raises():
    r = recorder()
    add_two_steps(r)
    r.finish("add_to_cart")
    with pytest.raises(ValueError):
        r.finish("add_to_cart")


def test_finish_without_steps_raises():
    with pytest.raises(ValueError):
        recorder().finish("leave")


def test_finish_invalid_record_raises_with_problems():
    r = recorder()
    add_two_steps(r)
    with pytest.raises(ValueError):
        r.finish("leave")  # last action is click, not leave


def test_finish_invalid_stage_raises():
    r = recorder()
    bad = make_state()
    bad["stage"] = "nope"
    r.step(section="hero", state=bad, action={"type": "read"})
    with pytest.raises(ValueError):
        r.finish("step_cap")


def test_persona_dict_from_persona_and_dict():
    from dataclasses import fields

    from ecosim.profile import profile_sampler as personas

    p = personas.sample(1, seed=1)[0]
    d = records.persona_dict(p)
    assert isinstance(d, dict)
    assert list(d) == [f.name for f in fields(p)]
    assert d["persona_id"] == p.persona_id
    json.dumps(d)
    d2 = records.persona_dict({"persona_id": "x", "age_band": "18-24"})
    assert d2["persona_id"] == "x"
    json.dumps(d2)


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


def test_append_jsonl(tmp_path):
    p = tmp_path / "sub.jsonl"
    records.append_jsonl(p, [{"a": 1}])
    records.append_jsonl(p, [{"b": 2}, {"c": 3}])
    lines = p.read_text().splitlines()
    assert [json.loads(x) for x in lines] == [{"a": 1}, {"b": 2}, {"c": 3}]
    assert lines[0] == json.dumps({"a": 1})


def test_recorder_output_validates_in_dir(tmp_path):
    pg = records.page_layout(
        page_hash="sha256:aaaa",
        sections=[{"name": "hero", "y": 0, "height": 400, "elements": [make_elements()[0]]},
                  {"name": "features", "y": 400, "height": 600, "elements": [make_elements()[1]]}],
    )
    r = recorder()
    add_two_steps(r)
    rec = r.finish("add_to_cart")
    d = tmp_path / "out"
    d.mkdir()
    records.append_jsonl(d / "sessions.jsonl", [rec])
    (d / "pages.json").write_text(json.dumps(records.pages_doc(store="s", pages={"A": pg})))
    assert schema.validate_dir(d) == ([], [])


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
    fork["steps"][0]["action"] = {"type": "read"}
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
    assert json.loads(body.decode().splitlines()[0])["session_id"] == "s1"


def test_serve_traversal_404(server):
    for path in ("/../../AGENTS.md", "/%2e%2e/%2e%2e/AGENTS.md", "/..%2f..%2fAGENTS.md"):
        status, _ = get(server, path)
        assert status == 404, path


# ---------------------------------------------------------------- shipped mock data

def test_shipped_mock_data_clean():
    errors, warnings = schema.validate_dir(MOCK)
    assert errors == []
    assert warnings == []


# ---------------------------------------------------------------- review fixes

def test_unhashable_page_version_and_persona_id_do_not_crash():
    errs, _ = bundle([make_session(page_version=["A"], persona={"persona_id": ["x"]})])
    assert "page_version must be a string" in joined(errs)
    assert "persona_id must be a string" in joined(errs)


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
    s = make_session(persona={"persona_id": "p1", "budget": bad})
    assert "budget" in joined(schema.check_session(s))


@pytest.mark.parametrize("w", [0, -5])
def test_viewport_must_be_positive(w):
    pg = make_pages()
    pg["viewport"]["width"] = w
    assert "viewport" in joined(schema.check_pages(pg))


def test_append_jsonl_rejects_non_finite(tmp_path):
    with pytest.raises(ValueError):
        records.append_jsonl(tmp_path / "x.jsonl", [{"a": float("nan")}])


def test_recorder_closed_after_finish():
    r = recorder()
    add_two_steps(r)
    rec = r.finish("add_to_cart")
    with pytest.raises(ValueError):
        r.step(section="hero", state=make_state(), action={"type": "read"})
    with pytest.raises(ValueError):
        r.mark_exposure()
    assert len(rec["steps"]) == 2


def test_recorder_copies_inputs_and_output():
    r = recorder()
    st = make_state()
    r.step(section="hero", state=st, action={"type": "leave"})
    st["intention"] = "changed later"
    rec = r.finish("leave")
    assert rec["steps"][0]["state"]["intention"] == "look"
    r.steps[0]["section"] = "mutated"
    assert rec["steps"][0]["section"] == "hero"


def test_page_layout_copies_sections():
    secs = [{"name": "hero", "y": 0, "height": 100, "elements": []}]
    pg = records.page_layout(page_hash="h", sections=secs)
    secs[0]["name"] = "x"
    assert pg["sections"][0]["name"] == "hero"


@pytest.mark.parametrize("secs", [[5], [{"name": "a", "y": "0", "height": 10, "elements": []}]])
def test_page_layout_malformed_sections_raise_value_error(secs):
    with pytest.raises(ValueError):
        records.page_layout(page_hash="h", sections=secs)


def test_persona_dict_rejects_non_dict():
    with pytest.raises(ValueError):
        records.persona_dict(5)


@pytest.mark.parametrize("t", ["leave", "read", "back"])
def test_non_id_actions_type_check_optional_fields(t):
    s = make_session()
    s["steps"][0]["action"] = {"type": t, "id": ["x"]}
    assert "action.id must be a string" in joined(schema.check_session(s))
    s["steps"][0]["action"] = {"type": t, "section": 3, "text": 4}
    out = joined(schema.check_session(s))
    assert "action.section must be a string" in out and "action.text must be a string" in out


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


def test_fork_check_skipped_for_out_of_range_k():
    pages, base, fork = two_page_docs()
    fork["steps"][0]["action"] = {"type": "read"}
    fork["first_exposure_step"] = 9
    errors, warnings = schema.check_bundle([base, fork], pages)
    assert errors and warnings == []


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


def test_session_using_reader_ids_validates_against_the_adapted_page():
    from ecosim.visualization.from_reader import page_from_observation
    pg = page_from_observation(reader_obs(), page_hash="sha256:page-a")
    pages = {"schema_version": schema.SCHEMA_VERSION, "store": "tamsin-hollow",
             "viewport": {"width": 1280, "height": 800}, "pages": {"A": pg}}
    rec = records.SessionRecorder(session_id="c/p1/A", store="tamsin-hollow", page_version="A",
                                  page_hash="sha256:page-a", seed=1, persona={"persona_id": "p1"})
    state = {"stage": "decide", "beliefs": [], "doubts": [], "intention": "Buy it."}
    rec.step(section="s-00000003", state=state, action={"type": "select_option", "id": "e-00000003", "value": "12 x 16 in"})
    rec.step(section="s-00000003", state=state, action={"type": "click", "id": "e-00000004"})
    errors, warnings = schema.check_bundle([rec.finish("add_to_cart")], pages)
    assert errors == [] and warnings == []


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
