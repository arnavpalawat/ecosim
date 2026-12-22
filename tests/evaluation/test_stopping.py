"""3.4 stopping rules on synthetic pair streams (no browser, no model)."""
import itertools
import random

import pytest

from ecosim.evaluation import scorer, stats, stopping as S


def stream(seed, p_disc, p_up=0.5, base=0.5):
    """An endless pair stream: a pair is discordant with prob p_disc, then B>A with prob p_up."""
    rng = random.Random(seed)
    calls = []

    def nxt(n):
        calls.append(n)
        out = []
        for _ in range(n):
            if rng.random() < p_disc:
                out.append((0, 1) if rng.random() < p_up else (1, 0))
            else:
                x = int(rng.random() < base)
                out.append((x, x))
        return out
    nxt.calls = calls
    return nxt


def mirrored(pairs):
    return [(b, a) for a, b in pairs]


def fixed(pairs):
    it = iter(pairs)
    return lambda n: list(itertools.islice(it, n))


def test_pilot_never_uses_direction():
    base = stream(1, 0.30, p_up=0.5)(400)
    for kind in ("defect", "neutral"):
        a = S.run_pilot_then_fixed(fixed(base), kind=kind)
        b = S.run_pilot_then_fixed(fixed(mirrored(base)), kind=kind)   # same discordance, every direction flipped
        assert a.sample_size.discordance == b.sample_size.discordance
        assert a.target == b.target and a.n == b.n
    # an extreme direction split with the same discordance count
    disc = [(0, 1)] * 30 + [(0, 0)] * 70
    all_up = disc + [(0, 0)] * 300
    all_down = [(1, 0)] * 30 + [(0, 0)] * 70 + [(0, 0)] * 300
    assert S.run_pilot_then_fixed(fixed(all_up)).target == S.run_pilot_then_fixed(fixed(all_down)).target


def test_blind_removes_sign_only():
    assert S.blind([(0, 1), (1, 0), (1, 1), (0, 0)]) == [(0, 1), (0, 1), (1, 1), (0, 0)]


def test_pilot_draws_100_then_the_rest_and_respects_the_floor():
    nb = stream(2, 0.02)               # almost no discordance: formula wants few, floor is 100
    r = S.run_pilot_then_fixed(nb)
    assert nb.calls == [100] and r.n == 100 and r.target == 100 and r.note is None


@pytest.mark.parametrize("kind,cap", [("defect", 250), ("neutral", 300)])
def test_caps_bind_and_are_reported(kind, cap):
    nb = stream(3, 0.9)                # near-total discordance: the formula wants far more than the cap
    r = S.run_pilot_then_fixed(nb, kind=kind)
    assert r.n == r.target == cap and r.sample_size.cap == cap
    assert nb.calls == [100, cap - 100]
    assert "underpowered" in r.note and not r.short


def test_pilot_between_floor_and_cap_uses_the_formula():
    for d in (0.2, 0.3, 0.4, 0.5):
        r = S.run_pilot_then_fixed(stream(4, d))
        assert 100 <= r.target <= 250 and r.n == r.target
        assert r.target == max(100, scorer.pilot_sample_size(S.blind(r.pairs[:100])).n)


def test_a_dry_source_is_reported():
    r = S.run_pilot_then_fixed(fixed(stream(5, 0.5)(150)))
    assert r.short and r.n == 150 and "ran dry" in r.note
    r = S.run_pilot_then_fixed(fixed(stream(5, 0.5)(60)))
    assert r.short and r.n == 60


def test_bad_kind():
    with pytest.raises(ValueError):
        S.run_pilot_then_fixed(stream(1, 0.3), kind="x")


def test_screen_matches_sequential_mcnemar_and_stops_early():
    data = stream(6, 0.5, p_up=0.1)(400)           # a strong effect: stops at the first look
    r = S.screen_sequential(fixed(data))
    ref = stats.sequential_mcnemar(data)
    assert r.stopped and r.look == ref.look == 100 and r.n == 100 and "not valid" in r.note
    null = stream(7, 0.4)(400)
    r, ref = S.screen_sequential(fixed(null)), stats.sequential_mcnemar(null)
    assert (r.stopped, r.look) == (ref.stopped, ref.look)


def test_screen_draws_only_what_it_needs_and_handles_a_dry_source():
    nb = stream(8, 0.5, p_up=0.5)
    r = S.screen_sequential(nb, looks=(100, 200, 400), alpha=1e-12)   # never significant: all three looks
    assert not r.stopped and r.n == 400 and nb.calls == [100, 100, 200]
    r = S.screen_sequential(fixed(stream(8, 0.5)(150)))
    assert not r.stopped and r.n == 150 and [l for l, _ in r.looks_run] == [100]


def test_screen_false_positive_rate_under_the_null_is_at_most_alpha():
    reps, hits = 1000, 0
    for i in range(reps):
        if S.screen_sequential(stream(10_000 + i, 0.4)).stopped:
            hits += 1
    rate = hits / reps
    print(f"screening false-positive rate {rate:.4f} over {reps} null streams (alpha 0.05)")
    # exact tests are conservative; the rate must not exceed alpha (+ 2 binomial SEs of slack for 1000 reps)
    assert rate <= 0.05 + 2 * (0.05 * 0.95 / reps) ** 0.5
    assert rate <= 0.05
