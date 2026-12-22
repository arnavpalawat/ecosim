"""Acceptance tests for micro-phase 0.2 (ctx), written from docs/plan.md 0.2 and docs/ctx.md.

Complements tests/test_ctx.py: only criteria that file misses or checks weakly are covered here.
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow  # about 130 ctx subprocess runs; kept out of the quick suite

REPO = Path(__file__).resolve().parents[2]
CTX = REPO / "tools" / "ctx.py"
PAST = "2000-01-01T00:00:00Z"
FUTURE = "2999-01-01T00:00:00Z"
ISO_Z = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


def _env(**extra) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items()
           if k not in ("CTX_DIR", "CTX_AGENT") and not k.startswith("GIT_")}
    env.update(GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.com",
               GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@example.com",
               GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull)
    env.update(extra)
    return env


def ctx(args, cwd, stdin="", **env_extra):
    return subprocess.run([sys.executable, str(CTX), *args], cwd=str(cwd), env=_env(**env_extra),
                          input=stdin, capture_output=True, text=True, timeout=30)


def git(cwd, *args):
    return subprocess.run(["git", *args], cwd=str(cwd), env=_env(), check=True,
                          capture_output=True, text=True).stdout.strip()


def spawn(args, cwd, stdin_text=None, **env_extra):
    return subprocess.Popen([sys.executable, str(CTX), *args], cwd=str(cwd), env=_env(**env_extra),
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def finish(procs, stdin_text=""):
    res = []
    for p in procs:
        o, e = p.communicate(stdin_text, timeout=60)
        res.append((p.returncode, o, e))
    return res


@pytest.fixture
def plain(tmp_path):
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    root = tmp_path / "root"
    return cwd, root


@pytest.fixture
def repo(tmp_path):
    main = (tmp_path / "main").resolve()
    main.mkdir()
    git(main, "init", "-q", "-b", "main")
    (main / "README.md").write_text("x\n")
    git(main, "add", ".")
    git(main, "commit", "-q", "-m", "init")
    return main


def claims_of(root):
    return json.loads((root / "claims.json").read_text())["claims"]


# ---- Done-when 1: concurrent claims from several processes (exactly one wins) ----

def test_concurrent_overlapping_prefix_chain_exactly_one_wins(plain):
    """0.2 done-when: concurrent claims, exactly one wins, when paths differ but overlap (parent/child chain)."""
    cwd, root = plain
    paths = ["a", "a/b", "a/b/c.py", "a/b/c.py", "a", "a/b", "a/b/c.py", "a"]
    procs = [spawn(["claim", "--as", f"w{i}", p], cwd, CTX_DIR=str(root)) for i, p in enumerate(paths)]
    res = finish(procs)
    assert sorted(r[0] for r in res) == [0] + [1] * (len(paths) - 1), [r[0] for r in res]
    cl = claims_of(root)
    assert len(cl) == 1
    winner = [i for i, r in enumerate(res) if r[0] == 0][0]
    assert cl[0]["agent"] == f"w{winner}" and cl[0]["path"] == paths[winner]
    for rc, _o, e in res:
        if rc == 1:
            assert e.startswith("CONFLICT ") and "held by" in e


def test_concurrent_disjoint_claims_all_persist_no_lost_update(plain):
    """0.2 done-when: flock makes check-and-write atomic: disjoint concurrent claims must all survive."""
    cwd, root = plain
    n = 10
    procs = [spawn(["claim", "--as", f"w{i}", f"dir{i}/f.py"], cwd, CTX_DIR=str(root)) for i in range(n)]
    res = finish(procs)
    assert all(r[0] == 0 for r in res), res
    assert sorted(c["path"] for c in claims_of(root)) == sorted(f"dir{i}/f.py" for i in range(n))


def test_concurrent_same_agent_renewal_never_duplicates(plain):
    """0.2 done-when/spec 5 claim: same-agent re-claims race but never duplicate the record."""
    cwd, root = plain
    procs = [spawn(["claim", "--as", "me", "x.py"], cwd, CTX_DIR=str(root)) for _ in range(6)]
    assert all(r[0] == 0 for r in finish(procs))
    assert len(claims_of(root)) == 1


def test_concurrent_decide_numbers_unique(plain):
    """Spec 4: decide holds the lock for number allocation; concurrent decides get distinct numbers."""
    cwd, root = plain
    n = 6
    procs = [spawn(["decide", "--as", f"w{i}", f"title {i}"], cwd, CTX_DIR=str(root)) for i in range(n)]
    res = finish(procs, "body")
    assert all(r[0] == 0 for r in res), res
    names = sorted(p.name for p in (root / "decisions").iterdir())
    assert [x[:4] for x in names] == [f"{i:04d}" for i in range(1, n + 1)]


def test_concurrent_handoffs_same_agent_distinct_files(plain):
    """Spec 5 handoff: same agent, same second -> -N suffix; no file is overwritten under concurrency."""
    cwd, root = plain
    n = 6
    procs = [spawn(["handoff", "--as", "same"], cwd, CTX_DIR=str(root)) for _ in range(n)]
    res = finish(procs, "notes")
    assert all(r[0] == 0 for r in res), res
    assert len(list((root / "handoffs").glob("*.md"))) == n
    assert len({r[1].strip() for r in res}) == n


def test_lock_file_survives_and_no_temp_leftovers(plain):
    """Spec 1/4: .lock is never deleted; atomic writes leave no temp files behind."""
    cwd, root = plain
    ctx(["claim", "--as", "a", "f.py"], cwd, CTX_DIR=str(root))
    ctx(["release", "--as", "a"], cwd, CTX_DIR=str(root))
    ctx(["handoff", "--as", "a"], cwd, "n", CTX_DIR=str(root))
    assert (root / ".lock").exists()
    leftovers = [p.name for p in root.rglob("*") if p.name.startswith(".tmp-") or p.suffix == ".part"]
    assert leftovers == []


# ---- Done-when 2: overlapping paths / path escaping ----

@pytest.mark.parametrize("raw,stored", [
    ("./x.py", "x.py"),
    ("a/./b//c.py", "a/b/c.py"),
    ("a/b/../c.py", "a/c.py"),
    ("a/b/", "a/b"),
    ("sub/../x.py", "x.py"),
])
def test_path_normalisation_stored_form(plain, raw, stored):
    """Spec 2: stored form has no ./.. segments, no trailing slash, POSIX separators."""
    cwd, root = plain
    p = ctx(["claim", "--as", "a", raw], cwd, CTX_DIR=str(root))
    assert p.returncode == 0, p.stderr
    assert claims_of(root)[0]["path"] == stored
    assert f"CLAIMED {stored} until " in p.stdout


@pytest.mark.parametrize("raw", ["..", "../x.py", "a/../../x.py", "a/b/../../../x.py"])
def test_dotdot_escape_rejected_for_every_writing_command(plain, raw):
    """Plan 0.2 reviewer focus: path escaping with '..' -> exit 2, nothing written (claim, release)."""
    cwd, root = plain
    for cmd in (["claim", "--as", "a", raw], ["release", "--as", "a", raw], ["release", "--as", "a", "--force", raw]):
        p = ctx(cmd, cwd, CTX_DIR=str(root))
        assert p.returncode == 2, (cmd, p.stdout, p.stderr)
        assert "escapes" in p.stderr
    assert not (root / "claims.json").exists()


def test_symlink_pointing_outside_worktree_rejected(repo, tmp_path):
    """Plan 0.2 reviewer focus: a symlink inside the worktree that resolves outside it must not be claimable."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (repo / "link").symlink_to(outside)
    p = ctx(["claim", "--as", "a", "link/x.py"], repo)
    assert p.returncode == 2 and "escapes" in p.stderr
    assert not (repo / ".context" / "claims.json").exists()


def test_absolute_path_inside_ok_outside_rejected(repo, tmp_path):
    """Spec 2: absolute paths are made relative to the worktree top; outside ones are errors."""
    ok = ctx(["claim", "--as", "a", str(repo / "pkg" / "m.py")], repo)
    assert ok.returncode == 0 and claims_of(repo / ".context")[0]["path"] == "pkg/m.py"
    bad = ctx(["claim", "--as", "a", str(tmp_path)], repo)
    assert bad.returncode == 2


def test_dotdot_that_stays_inside_worktree_from_subdir(repo):
    """Spec 2: relative paths resolve against cwd, stored relative to worktree top (from a subdirectory)."""
    (repo / "sub").mkdir()
    p = ctx(["claim", "--as", "a", "../top.py", "mod.py"], repo / "sub")
    assert p.returncode == 0, p.stderr
    assert sorted(c["path"] for c in claims_of(repo / ".context")) == ["sub/mod.py", "top.py"]


def test_whole_repo_claim_conflicts_with_everything_and_is_displayed_as_dot(plain):
    """Spec 2: '.' is stored as '' and overlaps every path; displayed as '.' in output lines."""
    cwd, root = plain
    p = ctx(["claim", "--as", "a", "."], cwd, CTX_DIR=str(root))
    assert p.returncode == 0 and p.stdout.startswith("CLAIMED . until ")
    assert claims_of(root)[0]["path"] == ""
    q = ctx(["claim", "--as", "b", "deep/er/f.py"], cwd, CTX_DIR=str(root))
    assert q.returncode == 1
    assert re.match(r"^CONFLICT deep/er/f\.py held by a on \. until \d{4}-.*Z$", q.stderr.strip())
    r = ctx(["claim", "--as", "b", "."], cwd, CTX_DIR=str(root))
    assert r.returncode == 1


def test_sibling_with_shared_string_prefix_does_not_overlap(plain):
    """Spec 2 overlap: 'ecosim/reader' vs 'ecosim/reader.py' must not conflict (both directions)."""
    cwd, root = plain
    assert ctx(["claim", "--as", "a", "ecosim/reader.py"], cwd, CTX_DIR=str(root)).returncode == 0
    assert ctx(["claim", "--as", "b", "ecosim/reader"], cwd, CTX_DIR=str(root)).returncode == 0
    assert ctx(["claim", "--as", "c", "ecosim/reader/x.py"], cwd, CTX_DIR=str(root)).returncode == 1


def test_duplicate_paths_in_one_claim_stored_once(plain):
    """Spec 5 claim: no duplicate records for the same agent+path, even within one invocation."""
    cwd, root = plain
    p = ctx(["claim", "--as", "a", "x.py", "./x.py", "y/../x.py"], cwd, CTX_DIR=str(root))
    assert p.returncode == 0
    assert len(claims_of(root)) == 1
    assert p.stdout.count("CLAIMED") == 1


def test_claim_without_paths_is_usage_error(plain):
    """Spec 5/exit codes: argument errors exit 2."""
    cwd, root = plain
    assert ctx(["claim", "--as", "a"], cwd, CTX_DIR=str(root)).returncode == 2
    assert ctx([], cwd, CTX_DIR=str(root)).returncode == 2
    assert ctx(["nosuchcmd"], cwd, CTX_DIR=str(root)).returncode == 2


# ---- Done-when 3: expiry / TTL ----

def test_default_ttl_is_120_minutes_and_times_are_utc_z(plain):
    """Spec 5 claim: default TTL 120 min; claimed_at/expires_at are UTC ISO 8601 'Z' to the second."""
    cwd, root = plain
    before = datetime.now(timezone.utc).replace(microsecond=0)
    ctx(["claim", "--as", "a", "f.py"], cwd, CTX_DIR=str(root))
    c = claims_of(root)[0]
    assert ISO_Z.match(c["claimed_at"]) and ISO_Z.match(c["expires_at"])
    t = lambda s: datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)  # noqa: E731
    assert (t(c["expires_at"]) - t(c["claimed_at"])).total_seconds() == 120 * 60
    assert abs((t(c["claimed_at"]) - before).total_seconds()) < 30


@pytest.mark.parametrize("ttl,minutes", [("1", 1), ("1440", 1440), ("30", 30)])
def test_ttl_sets_expiry_exactly(plain, ttl, minutes):
    """Spec 5 claim: --ttl N minutes -> expires_at = claimed_at + N minutes."""
    cwd, root = plain
    assert ctx(["claim", "--as", "a", "--ttl", ttl, "f.py"], cwd, CTX_DIR=str(root)).returncode == 0
    c = claims_of(root)[0]
    t = lambda s: datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ")  # noqa: E731
    assert (t(c["expires_at"]) - t(c["claimed_at"])).total_seconds() == minutes * 60


def test_non_integer_ttl_exit2(plain):
    """Spec 5 claim: TTL outside bounds / not a number -> exit 2, nothing written."""
    cwd, root = plain
    for bad in ("abc", "1.5", ""):
        assert ctx(["claim", "--as", "a", "--ttl", bad, "f.py"], cwd, CTX_DIR=str(root)).returncode == 2
    assert not (root / "claims.json").exists()


def test_expired_claim_of_other_agent_over_overlapping_path_allows_claim_and_is_pruned(plain):
    """0.2 done-when expiry: expired parent dir claim no longer blocks a child; file rewritten without it."""
    cwd, root = plain
    root.mkdir()
    (root / "claims.json").write_text(json.dumps({"version": 1, "claims": [
        {"path": "pkg", "agent": "dead", "branch": "", "worktree": "", "note": "",
         "claimed_at": PAST, "expires_at": PAST}]}))
    p = ctx(["claim", "--as", "b", "pkg/x.py"], cwd, CTX_DIR=str(root))
    assert p.returncode == 0
    assert [(c["agent"], c["path"]) for c in claims_of(root)] == [("b", "pkg/x.py")]


def test_conflict_reports_holders_expiry_and_leaves_file_byte_identical(plain):
    """Spec 5 claim: on conflict nothing changes (byte-identical claims.json); line format has expires_at."""
    cwd, root = plain
    ctx(["claim", "--as", "a", "--ttl", "5", "pkg"], cwd, CTX_DIR=str(root))
    before = (root / "claims.json").read_bytes()
    exp = claims_of(root)[0]["expires_at"]
    p = ctx(["claim", "--as", "b", "pkg/x.py", "other.py"], cwd, CTX_DIR=str(root))
    assert p.returncode == 1 and p.stdout == ""
    assert p.stderr.strip() == f"CONFLICT pkg/x.py held by a on pkg until {exp}"
    assert (root / "claims.json").read_bytes() == before


# ---- release semantics ----

def test_release_output_lines_and_force_previous_holder(plain):
    """Spec 5 release: RELEASED / FORCED lines; --force names the previous holder."""
    cwd, root = plain
    ctx(["claim", "--as", "a", "f.py"], cwd, CTX_DIR=str(root))
    p = ctx(["release", "--as", "boss", "--force", "f.py"], cwd, CTX_DIR=str(root))
    assert p.returncode == 0
    assert p.stdout.splitlines() == ["FORCED f.py (previously held by a)", "RELEASED f.py"]
    assert claims_of(root) == []


def test_release_without_force_cannot_touch_other_agents_claim(plain):
    """Spec 5 release: with paths, only ID's own claims are released."""
    cwd, root = plain
    ctx(["claim", "--as", "a", "f.py"], cwd, CTX_DIR=str(root))
    p = ctx(["release", "--as", "b", "f.py"], cwd, CTX_DIR=str(root))
    assert p.returncode == 0 and "RELEASED" not in p.stdout
    assert [c["agent"] for c in claims_of(root)] == ["a"]
    assert ctx(["release", "--as", "b"], cwd, CTX_DIR=str(root)).stdout == ""
    assert len(claims_of(root)) == 1


def test_release_requires_exact_path_equality_not_prefix(plain):
    """Spec 5 release: 'stored path equals one of them' (releasing a dir does not release files under it)."""
    cwd, root = plain
    ctx(["claim", "--as", "a", "pkg/x.py", "pkg"], cwd, CTX_DIR=str(root))
    p = ctx(["release", "--as", "a", "pkg"], cwd, CTX_DIR=str(root))
    assert p.stdout.splitlines() == ["RELEASED pkg"]
    assert [c["path"] for c in claims_of(root)] == ["pkg/x.py"]


def test_release_frees_path_for_other_agent(plain):
    """Plan 0.2 goal: after release another agent can claim the same path."""
    cwd, root = plain
    ctx(["claim", "--as", "a", "f.py"], cwd, CTX_DIR=str(root))
    assert ctx(["claim", "--as", "b", "f.py"], cwd, CTX_DIR=str(root)).returncode == 1
    ctx(["release", "--as", "a"], cwd, CTX_DIR=str(root))
    assert ctx(["claim", "--as", "b", "f.py"], cwd, CTX_DIR=str(root)).returncode == 0


def test_release_requires_agent_id(plain):
    """Spec 3: every writing command requires an id, release included."""
    cwd, root = plain
    assert ctx(["release", "f.py"], cwd, CTX_DIR=str(root)).returncode == 2
    assert ctx(["handoff"], cwd, "x", CTX_DIR=str(root)).returncode == 2
    assert ctx(["decide", "t"], cwd, "x", CTX_DIR=str(root)).returncode == 2


def test_malformed_claims_never_reset_by_release(plain):
    """Spec 4: malformed claims.json is an error (exit 2), never silently reset, by release too."""
    cwd, root = plain
    root.mkdir()
    (root / "claims.json").write_text("{oops")
    assert ctx(["release", "--as", "a"], cwd, CTX_DIR=str(root)).returncode == 2
    assert ctx(["claims"], cwd, CTX_DIR=str(root)).returncode == 2
    assert (root / "claims.json").read_text() == "{oops"


@pytest.mark.parametrize("bad", [
    {"version": 1, "claims": [{"path": "a", "agent": "x", "expires_at": "yesterday"}]},
    {"version": 1, "claims": [{"path": 1, "agent": "x", "expires_at": FUTURE}]},
    {"version": 1, "claims": ["str"]},
    {"version": 1},
    [],
])
def test_structurally_invalid_claims_are_malformed(plain, bad):
    """Spec 6: entries need string path/agent and parseable expires_at; anything else is malformed (exit 2)."""
    cwd, root = plain
    root.mkdir()
    (root / "claims.json").write_text(json.dumps(bad))
    assert ctx(["claim", "--as", "a", "f.py"], cwd, CTX_DIR=str(root)).returncode == 2


# ---- Done-when 4: worktree resolution ----

def test_two_linked_worktrees_share_one_claims_file_and_conflict(repo, tmp_path):
    """0.2 done-when worktree resolution: claims from two linked worktrees land in the main .context and conflict."""
    w1, w2 = (tmp_path / "w1").resolve(), (tmp_path / "w2").resolve()
    git(repo, "worktree", "add", "-q", "-b", "f1", str(w1))
    git(repo, "worktree", "add", "-q", "-b", "f2", str(w2))
    assert ctx(["claim", "--as", "a", "src/m.py"], w1).returncode == 0
    p = ctx(["claim", "--as", "b", "src"], w2)
    assert p.returncode == 1 and "held by a on src/m.py" in p.stderr
    assert not (w1 / ".context").exists() and not (w2 / ".context").exists()
    assert ctx(["claim", "--as", "b", "src/other.py"], w2).returncode == 0
    recs = {c["agent"]: c for c in claims_of(repo / ".context")}
    assert recs["a"]["branch"] == "f1" and recs["a"]["worktree"] == str(w1)
    assert recs["b"]["branch"] == "f2" and recs["b"]["worktree"] == str(w2)


def test_worktree_from_subdirectory_resolves_same_root(repo, tmp_path):
    """Spec 1: context root found from any cwd inside a linked worktree (git-common-dir)."""
    w = (tmp_path / "w").resolve()
    git(repo, "worktree", "add", "-q", "-b", "f", str(w))
    (w / "deep" / "er").mkdir(parents=True)
    p = ctx(["claim", "--as", "a", "f.py"], w / "deep" / "er")
    assert p.returncode == 0
    assert claims_of(repo / ".context")[0]["path"] == "deep/er/f.py"
    assert not (w / "deep" / "er" / ".context").exists()


def test_ctx_dir_beats_git_discovery(repo, tmp_path):
    """Spec 1: CTX_DIR wins even inside a git repo."""
    root = tmp_path / "elsewhere"
    assert ctx(["claim", "--as", "a", "f.py"], repo, CTX_DIR=str(root)).returncode == 0
    assert (root / "claims.json").exists() and not (repo / ".context").exists()


def test_bare_repo_is_exit2(tmp_path):
    """Spec 1: bare repo (git-common-dir not named .git) -> exit 2 with stderr error."""
    bare = tmp_path / "bare.git"
    subprocess.run(["git", "init", "-q", "--bare", str(bare)], env=_env(), check=True)
    p = ctx(["claims"], bare)
    assert p.returncode == 2 and p.stderr.startswith("ctx: ")


def test_gitignore_covers_context_dir():
    """Plan 0.2 design: .context/ is gitignored (never committed)."""
    r = subprocess.run(["git", "check-ignore", "-q", ".context/claims.json"], cwd=str(REPO),
                       env=_env(), capture_output=True)
    assert r.returncode == 0


# ---- Done-when 5: check flags topology paths that no longer exist ----

def test_check_resolves_against_current_worktree_top(repo, tmp_path):
    """0.2 done-when check: a path that exists only in the main checkout is MISSING from a linked worktree
    that lacks it (paths are relative to the current worktree top)."""
    (repo / "onlymain.py").write_text("")
    git(repo, "add", "."); git(repo, "commit", "-q", "-m", "add")  # noqa: E702
    w = (tmp_path / "w").resolve()
    git(repo, "worktree", "add", "-q", "-b", "f", str(w))
    git(w, "rm", "-q", "onlymain.py"); git(w, "commit", "-q", "-m", "rm")  # noqa: E702
    ctxdir = repo / ".context"
    ctxdir.mkdir()
    (ctxdir / "topology.md").write_text("- `onlymain.py` core\n")
    assert ctx(["check"], repo).returncode == 0
    p = ctx(["check"], w)
    assert p.returncode == 1 and p.stdout.strip() == "MISSING_PATH topology.md onlymain.py"


def test_check_malformed_claims_still_runs_topology_check(plain):
    """Spec 5 check: MALFORMED claims.json -> exit 1 and keep going with the other checks."""
    cwd, root = plain
    root.mkdir()
    (root / "claims.json").write_text("{bad")
    (root / "topology.md").write_text("`nope/gone.py`\n")
    p = ctx(["check"], cwd, CTX_DIR=str(root))
    assert p.returncode == 1
    assert p.stdout.splitlines() == ["MALFORMED claims.json", "MISSING_PATH topology.md nope/gone.py"]


def test_check_expired_claim_line_format_and_duplicate_tokens_reported_once(plain):
    """Spec 5 check: exact EXPIRED_CLAIM format; a repeated missing token yields one line."""
    cwd, root = plain
    root.mkdir()
    (root / "claims.json").write_text(json.dumps({"version": 1, "claims": [
        {"path": "", "agent": "old", "expires_at": PAST}]}))
    (root / "topology.md").write_text("`a/b.py` and again `a/b.py`; `x.TOML` `cfg.toml`\n")
    p = ctx(["check"], cwd, CTX_DIR=str(root))
    assert p.returncode == 1
    assert p.stdout.splitlines() == [
        f"EXPIRED_CLAIM . old {PAST}",
        "MISSING_PATH topology.md a/b.py",
        "MISSING_PATH topology.md cfg.toml",
    ]


@pytest.mark.parametrize("tok", ["a.ts", "b.js", "c.html", "d.json", "e.toml", "f.md", "g.py"])
def test_check_recognises_each_listed_suffix(plain, tok):
    """Spec 5 check: bare tokens ending in the listed suffixes count as paths."""
    cwd, root = plain
    root.mkdir()
    (root / "topology.md").write_text(f"`{tok}`\n")
    assert ctx(["check"], cwd, CTX_DIR=str(root)).stdout.strip() == f"MISSING_PATH topology.md {tok}"


def test_check_does_not_modify_state(plain):
    """Spec 4: check is read-only: no lock/claims/topology changes, expired claims are not pruned."""
    cwd, root = plain
    root.mkdir()
    body = json.dumps({"version": 1, "claims": [{"path": "p", "agent": "o", "expires_at": PAST}]})
    (root / "claims.json").write_text(body)
    ctx(["check"], cwd, CTX_DIR=str(root))
    ctx(["claims", "--all"], cwd, CTX_DIR=str(root))
    ctx(["brief"], cwd, CTX_DIR=str(root))
    assert (root / "claims.json").read_text() == body


# ---- brief / hook wiring ----

def test_brief_hook_agent_id_is_first_8_chars_lowercased(plain):
    """Spec 5 brief --hook: 'Your ctx agent id: claude-<first 8 chars of session_id, lower-cased>'."""
    cwd, root = plain
    p = ctx(["brief", "--hook"], cwd, '{"session_id":"AbCdEf12-3456"}', CTX_DIR=str(root))
    assert p.returncode == 0
    assert p.stdout.splitlines()[0] == "Your ctx agent id: claude-abcdef12"
    assert "## Project" in p.stdout


def test_brief_hook_without_session_id_prints_no_id_line(plain):
    """Spec 5 brief --hook: id line only if session_id present."""
    cwd, root = plain
    for stdin in ('{"other":1}', "[]", '{"session_id": 5}'):
        p = ctx(["brief", "--hook"], cwd, stdin, CTX_DIR=str(root))
        assert p.returncode == 0 and "Your ctx agent id" not in p.stdout


def test_brief_section_order(plain):
    """Spec 5 brief: sections appear in the specified order."""
    cwd, root = plain
    out = ctx(["brief"], cwd, CTX_DIR=str(root)).stdout
    heads = re.findall(r"^## (.+)$", out, re.M)
    assert heads == ["Project", "Topology", "Decisions", "Active claims", "Recent handoffs", "Check"]
    assert out.count("(none yet)") >= 3


def test_brief_exit0_when_check_has_problems_and_does_not_prune(plain):
    """Spec 6: brief exits 0 even with check problems; problems are shown under ## Check."""
    cwd, root = plain
    root.mkdir()
    (root / "topology.md").write_text("`missing/x.py`\n")
    p = ctx(["brief"], cwd, CTX_DIR=str(root))
    assert p.returncode == 0
    assert "MISSING_PATH topology.md missing/x.py" in p.stdout.split("## Check")[1]


def test_claude_settings_sessionstart_hook_runs_ctx_brief_hook():
    """Plan 0.2 design: .claude/settings.json SessionStart hook runs `ctx brief --hook`."""
    cfg = json.loads((REPO / ".claude" / "settings.json").read_text())
    cmds = [h["command"] for g in cfg["hooks"]["SessionStart"] for h in g["hooks"] if h["type"] == "command"]
    assert any("tools/ctx.py" in c and "brief" in c and "--hook" in c for c in cmds)


def test_session_start_hook_command_runs_and_exits_zero_even_outside_a_repo(tmp_path):
    """Plan 0.2 design: the configured hook command, executed as written, exits 0 and prints the agent id."""
    cfg = json.loads((REPO / ".claude" / "settings.json").read_text())
    cmd = cfg["hooks"]["SessionStart"][0]["hooks"][0]["command"]
    scratch = tmp_path / "nogit"
    scratch.mkdir()
    p = subprocess.run(cmd, shell=True, cwd=str(scratch), input='{"session_id":"deadbeefcafe"}',
                       env=_env(CLAUDE_PROJECT_DIR=str(REPO), CTX_DIR=str(tmp_path / "r")),
                       capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr
    assert p.stdout.splitlines()[0] == "Your ctx agent id: claude-deadbeef"
    assert "Traceback" not in p.stdout + p.stderr


def test_agents_md_tells_codex_to_run_brief_first():
    """Plan 0.2 design: AGENTS.md instructs agents to run `ctx brief` at session start."""
    text = (REPO / "AGENTS.md").read_text()
    assert "python3 tools/ctx.py brief" in text
    assert "python3 tools/ctx.py claim" in text


# ---- stdlib only / no network / no git writes ----

def test_ctx_imports_stdlib_only():
    """Spec header + 7: ctx.py is Python 3.11 standard library only."""
    tree = ast.parse(CTX.read_text())
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.level == 0:
            mods.add((n.module or "").split(".")[0])
    assert mods <= set(sys.stdlib_module_names) | {"__future__"}, mods - set(sys.stdlib_module_names)
    assert not mods & {"socket", "urllib", "http", "requests"}


def test_ctx_makes_no_git_writes(repo):
    """Spec 7: no git writes: every ctx command leaves HEAD, index and refs untouched."""
    def snap():
        return (git(repo, "rev-parse", "HEAD"), git(repo, "status", "--porcelain=v1", "-uno"),
                git(repo, "for-each-ref"))
    before = snap()
    ctx(["claim", "--as", "a", "README.md"], repo)
    ctx(["handoff", "--as", "a"], repo, "n")
    ctx(["decide", "--as", "a", "t"], repo, "n")
    ctx(["brief"], repo)
    ctx(["check"], repo)
    ctx(["release", "--as", "a"], repo)
    after = snap()
    assert before == after


def test_env_helper_strips_git_vars(monkeypatch):
    """Test-harness hygiene: _env() drops inherited GIT_* so helper subprocesses never touch a real repo."""
    monkeypatch.setenv("GIT_DIR", "/nonexistent-decoy")
    monkeypatch.setenv("GIT_WORK_TREE", "/nonexistent-decoy")
    e = _env()
    assert "GIT_DIR" not in e and "GIT_WORK_TREE" not in e
