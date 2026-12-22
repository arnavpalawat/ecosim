"""5.5 baselines on a hand-built sequence. No OPeRA data."""
from ecosim.evaluation import baselines as B

SEQS = [
    ["scroll_to", "scroll_to", "click_other", "scroll_to", "leave"],
    ["search", "click_purchase", "search", "click_purchase", "search"],
]


def test_fit_counts_by_hand():
    f = B.fit(SEQS)
    assert f.n_steps == 10
    assert f.counts[B.START] == {"scroll_to": 1, "search": 1}
    assert f.counts["scroll_to"] == {"scroll_to": 1, "click_other": 1, "leave": 1}
    assert f.counts["search"] == {"click_purchase": 2}
    assert f.counts["click_purchase"] == {"search": 2}
    assert f.totals["scroll_to"] == 3 and f.totals["search"] == 3
    assert f.b1 == "scroll_to"  # tie with search: first in CLASSES order


def test_b2_and_b3():
    f = B.fit(SEQS)
    assert B.predict_b1(f) == "scroll_to"
    assert B.predict_b2(f, None) == "scroll_to" and B.predict_b2(f, "leave") == "leave"
    assert B.predict_b3(f, "search") == "click_purchase"       # 2+1 beats everything
    assert B.predict_b3(f, "click_purchase") == "search"
    assert B.predict_b3(f, "scroll_to") == "scroll_to"          # three-way tie includes B1's type
    assert B.predict_b3(f, "back") == "scroll_to"               # unseen previous: all tied, B1's type
    assert B.predict_b3(f, None) == "scroll_to"                 # start: scroll_to 2, search 2 tie -> B1


def test_b3_tie_without_b1_falls_back_to_overall_frequency():
    f = B.fit([["scroll_to"] * 5, ["leave", "search", "leave", "back", "leave"]])
    # after "leave": search 1+1, back 1+1 tie, B1 (scroll_to) not tied -> the more common overall (search? both 1) -> CLASSES order
    assert B.predict_b3(f, "leave") == "search"


def test_b0_seeded_and_uniform_over_six():
    a = [B.predict_b0(f"k{i}", 7) for i in range(600)]
    assert a == [B.predict_b0(f"k{i}", 7) for i in range(600)]
    assert set(a) == set(B.CLASSES)
    assert all(a.count(c) > 60 for c in B.CLASSES)
    assert a != [B.predict_b0(f"k{i}", 8) for i in range(600)]


def test_rows_have_model_shape_and_roundtrip():
    f = B.fit(SEQS)
    f2 = B.BaselineFit.from_dict(f.to_dict())
    assert f2 == f
    entries = [{"key": "s:0", "session_id": "s", "index": 0, "user_id": "u", "tags": ["uniform"], "true": "search",
                "prev": None},
               {"key": "s:1", "session_id": "s", "index": 1, "user_id": "u", "tags": ["rare"], "true": "leave",
                "prev": "search"}]
    rows = B.baseline_rows(entries, f2)
    assert set(rows) == {"B0", "B1", "B2", "B3"}
    assert [r["pred"] for r in rows["B3"]] == ["scroll_to", "click_purchase"]
    assert [r["pred"] for r in rows["B2"]] == ["scroll_to", "search"]
    assert all(r["usd"] == 0 and r["invalid"] is False and r["pred_target"] is None for n in rows for r in rows[n])
