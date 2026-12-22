"""Black-box tests for tools/ctx.py, written from docs/ctx.md only."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
CTX = REPO / "tools" / "ctx.py"

PAST = "2000-01-01T00:00:00Z"
FUTURE = "2999-01-01T00:00:00Z"
ISO_Z = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


def _base_env() -> dict[str, str]:
    # Drop every inherited GIT_* variable: under `git rebase -x pytest` or a git hook, git exports GIT_DIR /
    # GIT_WORK_TREE / GIT_INDEX_FILE etc., and the tmp-repo git commands below would then hit the REAL repo
    # (this once set core.bare=true and created a stray branch there).
    env = {k: v for k, v in os.environ.items()
           if k not in ("CTX_DIR", "CTX_AGENT") and not k.startswith("GIT_")}
    env.update(
        GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.com",
        GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@example.com",
        GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull,
    )
    return env


def run_ctx(args, cwd, env_extra=None, stdin="", timeout=30):
    env = _base_env()
    env.update(env_extra or {})
    return subprocess.run(
        [sys.executable, str(CTX), *args],
        cwd=str(cwd), env=env, input=stdin, capture_output=True, text=True, timeout=timeout,
    )


def git(cwd, *args):
    return subprocess.run(
        ["git", *args], cwd=str(cwd), env=_base_env(), check=True, capture_output=True, text=True
    ).stdout.strip()


def out_all(p):
    return p.stdout + p.stderr


class Env:
    """A plain (non-git) working dir plus an explicit CTX_DIR."""

    def __init__(self, tmp_path: Path):
        self.cwd = tmp_path / "cwd"
        self.cwd.mkdir()
        self.root = tmp_path / "ctxroot"

    def run(self, *args, stdin="", cwd=None, **env):
        e = {"CTX_DIR": str(self.root)}
        e.update(env)
        return run_ctx(args, cwd or self.cwd, e, stdin)

    @property
    def claims_path(self):
        return self.root / "claims.json"

    def claims(self):
        return json.loads(self.claims_path.read_text())["claims"]

    def write_claims(self, claims):
        self.root.mkdir(parents=True, exist_ok=True)
        self.claims_path.write_text(json.dumps({"version": 1, "claims": claims}))


def rec(path, agent, expires=FUTURE, note=""):
    return {
        "path": path, "agent": agent, "branch": "", "worktree": "", "note": note,
        "claimed_at": "2000-01-01T00:00:00Z", "expires_at": expires,
    }


@pytest.fixture
def env(tmp_path):
    return Env(tmp_path)


@pytest.fixture
def gitrepo(tmp_path):
    main = (tmp_path / "main").resolve()
    main.mkdir()
    git(main, "init", "-b", "main")
    (main / "README.md").write_text("hi\n")
    git(main, "add", ".")
    git(main, "commit", "-m", "init")
    return main


# 1. context root -----------------------------------------------------------

def test_worktree_claim_visible_from_main_and_context_in_main(gitrepo, tmp_path):
    wt = (tmp_path / "wt").resolve()
    git(gitrepo, "worktree", "add", "-b", "feat", str(wt))
    p = run_ctx(["claim", "--as", "agent-a", "src/x.py"], wt)
    assert p.returncode == 0, out_all(p)
    assert (gitrepo / ".context" / "claims.json").is_file()
    assert not (wt / ".context").exists()
    q = run_ctx(["claims"], gitrepo)
    assert q.returncode == 0
    assert "src/x.py" in q.stdout and "agent-a" in q.stdout
    data = json.loads((gitrepo / ".context" / "claims.json").read_text())
    assert data["version"] == 1
    (c,) = data["claims"]
    assert c["path"] == "src/x.py"
    assert c["branch"] == "feat"
    assert c["worktree"] == str(wt)


def test_ctx_dir_override(env):
    p = env.run("claim", "--as", "a1", "f.py")
    assert p.returncode == 0, out_all(p)
    assert env.claims_path.is_file()
    assert not (env.cwd / ".context").exists()


def test_claim_record_shape_outside_git(env):
    p = env.run("claim", "--as", "a1", "--note", "hello", "f.py")
    assert p.returncode == 0
    assert re.search(r"^CLAIMED f\.py until \S+Z$", p.stdout, re.M)
    (c,) = env.claims()
    assert set(c) == {"path", "agent", "branch", "worktree", "note", "claimed_at", "expires_at"}
    assert c["agent"] == "a1" and c["note"] == "hello"
    assert c["branch"] == "" and c["worktree"] == ""
    assert ISO_Z.match(c["claimed_at"]) and ISO_Z.match(c["expires_at"])


def test_readonly_command_does_not_create_root(env):
    p = env.run("claims")
    assert p.returncode == 0
    assert not env.root.exists()


# 2. overlap ----------------------------------------------------------------

@pytest.mark.parametrize(
    "held,req,conflict",
    [
        ("a/b.py", "a/b.py", True),
        ("a", "a/b.py", True),
        ("a/b.py", "a", True),
        ("ecosim/reader", "ecosim/reader.py", False),
        ("ecosim/reader.py", "ecosim/reader", False),
        (".", "deep/er/file.py", True),
        ("deep/er/file.py", ".", True),
        ("a/b", "a/c", False),
    ],
)
def test_overlap_rule(env, held, req, conflict):
    assert env.run("claim", "--as", "holder", held).returncode == 0
    p = env.run("claim", "--as", "other", req)
    if conflict:
        assert p.returncode == 1, out_all(p)
        assert "CONFLICT" in p.stderr
        assert [c["agent"] for c in env.claims()] == ["holder"]
    else:
        assert p.returncode == 0, out_all(p)
        assert sorted(c["agent"] for c in env.claims()) == ["holder", "other"]


def test_whole_repo_claim_stored_as_empty_string(env):
    assert env.run("claim", "--as", "a1", ".").returncode == 0
    assert [c["path"] for c in env.claims()] == [""]


def test_conflict_line_format(env):
    env.write_claims([rec("a", "holder", expires="2999-01-01T00:00:00Z")])
    p = env.run("claim", "--as", "other", "a/b")
    assert p.returncode == 1
    assert "CONFLICT a/b held by holder on a until 2999-01-01T00:00:00Z" in p.stderr.splitlines()


def test_conflict_is_all_or_nothing(env):
    assert env.run("claim", "--as", "holder", "x").returncode == 0
    before = env.claims_path.read_bytes()
    p = env.run("claim", "--as", "other", "y", "z", "x/file")
    assert p.returncode == 1
    assert re.search(r"^CONFLICT ", p.stderr, re.M)
    assert env.claims_path.read_bytes() == before


# 3. renew / own overlap ----------------------------------------------------

def test_same_agent_reclaim_renews_without_duplicate(env):
    assert env.run("claim", "--as", "a1", "--note", "one", "p.py").returncode == 0
    assert env.run("claim", "--as", "a1", "--note", "two", "p.py").returncode == 0
    cs = env.claims()
    assert len(cs) == 1
    assert cs[0]["note"] == "two"


def test_own_overlapping_claims_do_not_conflict(env):
    assert env.run("claim", "--as", "a1", "d").returncode == 0
    p = env.run("claim", "--as", "a1", "d/f.py")
    assert p.returncode == 0, out_all(p)
    assert {c["path"] for c in env.claims()} >= {"d", "d/f.py"}


# 4. usage errors -----------------------------------------------------------

def test_path_escape_exit2_nothing_written(env):
    p = env.run("claim", "--as", "a1", "../outside")
    assert p.returncode == 2
    assert p.stderr.strip()
    assert not env.claims_path.exists()


def test_path_escape_in_multi_path_claim_writes_nothing(env):
    p = env.run("claim", "--as", "a1", "ok.py", "../outside")
    assert p.returncode == 2
    assert not env.claims_path.exists()


def test_missing_agent_exit2(env):
    p = env.run("claim", "f.py")
    assert p.returncode == 2
    assert not env.claims_path.exists()


@pytest.mark.parametrize("bad", ["Bad", "has space", "-lead", ".lead", "x" * 65, ""])
def test_invalid_agent_exit2(env, bad):
    p = env.run("claim", "--as", bad, "f.py")
    assert p.returncode == 2
    assert not env.claims_path.exists()


@pytest.mark.parametrize("good", ["a", "claude-abcdef12", "a.b_c:d-e", "x" * 64])
def test_valid_agent_ids(env, good):
    assert env.run("claim", "--as", good, "f.py").returncode == 0


def test_ctx_agent_env_fallback(env):
    p = env.run("claim", "f.py", CTX_AGENT="envagent")
    assert p.returncode == 0, out_all(p)
    assert env.claims()[0]["agent"] == "envagent"


def test_as_flag_beats_ctx_agent_env(env):
    p = env.run("claim", "--as", "flagagent", "f.py", CTX_AGENT="envagent")
    assert p.returncode == 0
    assert env.claims()[0]["agent"] == "flagagent"


@pytest.mark.parametrize("ttl", ["0", "-1", "1441", "100000"])
def test_ttl_out_of_range_exit2(env, ttl):
    p = env.run("claim", "--as", "a1", "--ttl", ttl, "f.py")
    assert p.returncode == 2
    assert not env.claims_path.exists()


@pytest.mark.parametrize("ttl", ["1", "1440"])
def test_ttl_boundaries_accepted(env, ttl):
    assert env.run("claim", "--as", "a1", "--ttl", ttl, "f.py").returncode == 0


# 5. expiry -----------------------------------------------------------------

def test_expired_claims_ignored_for_conflicts_and_pruned_on_write(env):
    env.write_claims([rec("p", "old", PAST), rec("q", "old", PAST)])
    p = env.run("claim", "--as", "b", "p")
    assert p.returncode == 0, out_all(p)
    cs = env.claims()
    assert [(c["path"], c["agent"]) for c in cs] == [("p", "b")]


def test_claims_hides_expired_and_all_shows_them(env):
    env.write_claims([rec("zzlive", "a1"), rec("zzdead", "old", PAST)])
    live = env.run("claims")
    assert live.returncode == 0
    assert "zzlive" in live.stdout and "zzdead" not in live.stdout
    allp = env.run("claims", "--all")
    assert allp.returncode == 0
    dead_lines = [ln for ln in allp.stdout.splitlines() if "zzdead" in ln]
    assert dead_lines and all("EXPIRED" in ln for ln in dead_lines)
    assert not any("EXPIRED" in ln for ln in allp.stdout.splitlines() if "zzlive" in ln)


def test_check_reports_expired_claim(env):
    env.write_claims([rec("zzdead", "old", PAST)])
    p = env.run("check")
    assert p.returncode == 1
    assert f"EXPIRED_CLAIM zzdead old {PAST}" in out_all(p).splitlines()


# 6. malformed claims.json --------------------------------------------------

@pytest.mark.parametrize("junk", ["{not json", "[1,2", "garbage\x00"])
def test_malformed_claims_claim_exit2_file_untouched(env, junk):
    env.root.mkdir()
    env.claims_path.write_bytes(junk.encode())
    p = env.run("claim", "--as", "a1", "f.py")
    assert p.returncode == 2
    assert env.claims_path.read_bytes() == junk.encode()


def test_malformed_claims_check_reports(env):
    env.root.mkdir()
    env.claims_path.write_text("{not json")
    p = env.run("check")
    assert p.returncode == 1
    assert "MALFORMED claims.json" in out_all(p)


def test_empty_claims_file_means_no_claims(env):
    env.root.mkdir()
    env.claims_path.write_text("")
    assert env.run("claim", "--as", "a1", "f.py").returncode == 0
    assert len(env.claims()) == 1


# 7. release ----------------------------------------------------------------

def test_release_specific_path_own_only(env):
    env.run("claim", "--as", "a1", "p1", "p2")
    env.run("claim", "--as", "b1", "q")
    p = env.run("release", "--as", "a1", "p1", "q")
    assert p.returncode == 0
    assert "RELEASED p1" in p.stdout.splitlines()
    assert "RELEASED q" not in p.stdout
    assert sorted(c["path"] for c in env.claims()) == ["p2", "q"]


def test_release_all_own(env):
    env.run("claim", "--as", "a1", "p1", "p2")
    env.run("claim", "--as", "b1", "q")
    p = env.run("release", "--as", "a1")
    assert p.returncode == 0
    assert "RELEASED p1" in p.stdout and "RELEASED p2" in p.stdout
    assert [c["agent"] for c in env.claims()] == ["b1"]


def test_release_nothing_is_not_an_error(env):
    p = env.run("release", "--as", "a1", "nothing")
    assert p.returncode == 0


def test_release_force_takes_others_claim(env):
    env.run("claim", "--as", "holder", "p")
    p = env.run("release", "--as", "boss", "--force", "p")
    assert p.returncode == 0, out_all(p)
    assert any("FORCED" in ln and "holder" in ln for ln in p.stdout.splitlines())
    assert env.claims() == []


def test_release_force_requires_paths(env):
    env.run("claim", "--as", "holder", "p")
    p = env.run("release", "--as", "boss", "--force")
    assert p.returncode == 2
    assert len(env.claims()) == 1


# 8. handoff ----------------------------------------------------------------

@pytest.mark.parametrize("body", ["", "  \n\t\n"])
def test_handoff_empty_body_exit2(env, body):
    p = env.run("handoff", "--as", "a1", stdin=body)
    assert p.returncode == 2
    assert not list((env.root / "handoffs").glob("*")) if (env.root / "handoffs").exists() else True


def test_handoff_header_and_body(env):
    env.run("claim", "--as", "a1", "src/one.py")
    p = env.run("handoff", "--as", "a1", "--title", "My title", stdin="the body text\n")
    assert p.returncode == 0, out_all(p)
    (f,) = (env.root / "handoffs").glob("*.md")
    assert re.fullmatch(r"\d{8}T\d{6}Z-a1\.md", f.name)
    assert f.name in p.stdout
    text = f.read_text()
    lines = text.splitlines()
    assert lines[0] == "# Handoff: My title"
    assert lines[1] == "- agent: a1"
    assert lines[2].startswith("- time: ") and ISO_Z.match(lines[2][len("- time: "):])
    assert lines[3] == "- branch: "
    assert lines[4].startswith("- commit:")
    assert lines[5].startswith("- worktree:")
    assert lines[6] == "- claims held: src/one.py"
    assert text.rstrip().endswith("the body text")


def test_handoff_untitled_and_no_claims(env):
    p = env.run("handoff", "--as", "a1", stdin="x")
    assert p.returncode == 0
    (f,) = (env.root / "handoffs").glob("*.md")
    text = f.read_text()
    assert text.startswith("# Handoff: untitled")
    assert "- claims held: none" in text.splitlines()


def test_handoff_in_git_repo_fills_branch_and_commit(gitrepo, tmp_path):
    root = tmp_path / "ctxroot"
    p = run_ctx(["handoff", "--as", "a1"], gitrepo, {"CTX_DIR": str(root)}, "body")
    assert p.returncode == 0, out_all(p)
    (f,) = (root / "handoffs").glob("*.md")
    lines = f.read_text().splitlines()
    sha = git(gitrepo, "rev-parse", "--short", "HEAD")
    assert "- branch: main" in lines
    assert any(ln.startswith("- commit: ") and sha[:7] in ln for ln in lines)
    assert f"- worktree: {gitrepo}" in lines


def test_handoff_same_second_names_get_numeric_suffix(env):
    procs = [
        subprocess.Popen(
            [sys.executable, str(CTX), "handoff", "--as", "a1"],
            cwd=str(env.cwd), env={**_base_env(), "CTX_DIR": str(env.root)},
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        for _ in range(4)
    ]
    for pr in procs:
        pr.communicate("body")
        assert pr.returncode == 0
    names = sorted(f.name for f in (env.root / "handoffs").glob("*.md"))
    assert len(names) == 4 and len(set(names)) == 4
    groups: dict[str, set[str]] = {}
    for n in names:
        m = re.fullmatch(r"(\d{8}T\d{6}Z)-a1(?:-(\d+))?\.md", n)
        assert m, n
        groups.setdefault(m.group(1), set()).add(m.group(2) or "1")
    for suffixes in groups.values():
        assert suffixes == {str(i) for i in range(1, len(suffixes) + 1)}


# 9. decide -----------------------------------------------------------------

def test_decide_numbering_and_content(env):
    p1 = env.run("decide", "--as", "a1", "Use SQLite for state", stdin="because\n")
    assert p1.returncode == 0, out_all(p1)
    p2 = env.run("decide", "--as", "a1", "Second one")
    assert p2.returncode == 0
    d = env.root / "decisions"
    assert sorted(f.name for f in d.glob("*.md")) == [
        "0001-use-sqlite-for-state.md", "0002-second-one.md",
    ]
    lines = (d / "0001-use-sqlite-for-state.md").read_text().splitlines()
    assert lines[0] == "# 0001. Use SQLite for state"
    assert lines[1] == "- status: accepted"
    assert lines[2].startswith("- date: ") and ISO_Z.match(lines[2][len("- date: "):])
    assert lines[3] == "- agent: a1"
    assert "because" in lines
    assert "0001-use-sqlite-for-state.md" in p1.stdout


def test_decide_continues_after_highest_number(env):
    (env.root / "decisions").mkdir(parents=True)
    (env.root / "decisions" / "0007-old.md").write_text("# 0007. Old\n")
    p = env.run("decide", "--as", "a1", "New")
    assert p.returncode == 0
    assert (env.root / "decisions" / "0008-new.md").is_file()


def test_decide_slug_rules(env):
    env.run("decide", "--as", "a1", "!!Hello,   World!! (v2)??")
    env.run("decide", "--as", "a1", "a" * 80)
    names = {f.name for f in (env.root / "decisions").glob("*.md")}
    assert "0001-hello-world-v2.md" in names
    assert f"0002-{'a' * 50}.md" in names


# 10. brief -----------------------------------------------------------------

HEADINGS = ["## Project", "## Topology", "## Decisions", "## Active claims",
            "## Recent handoffs", "## Check"]


def _heading_positions(out):
    lines = out.splitlines()
    return [lines.index(h) for h in HEADINGS]


def test_brief_empty_root_sections_and_no_creation(env):
    p = env.run("brief")
    assert p.returncode == 0, out_all(p)
    pos = _heading_positions(p.stdout)
    assert pos == sorted(pos)
    assert "(none yet)" in p.stdout
    assert not env.root.exists()


def test_brief_populated(env):
    env.root.mkdir()
    (env.root / "project.md").write_text("PROJECT-TEXT\n")
    (env.root / "topology.md").write_text("TOPOLOGY-TEXT\n")
    env.run("decide", "--as", "a1", "First choice")
    env.run("decide", "--as", "a1", "Second choice")
    env.run("claim", "--as", "a1", "src/mod")
    p = env.run("brief")
    assert p.returncode == 0, out_all(p)
    out = p.stdout
    pos = _heading_positions(out)
    assert pos == sorted(pos)
    assert "PROJECT-TEXT" in out and "TOPOLOGY-TEXT" in out
    assert out.index("0001. First choice") < out.index("0002. Second choice")
    assert "src/mod" in out


def test_brief_files_marks_overlapping_claims(env):
    env.run("claim", "--as", "a1", "src/mod")
    env.run("claim", "--as", "a1", "other/zz")
    p = env.run("brief", "--files", "src/mod/x.py")
    assert p.returncode == 0
    marked = [ln for ln in p.stdout.splitlines() if "src/mod" in ln and ln.startswith("!! ")]
    assert marked
    assert not any(ln.startswith("!! ") for ln in p.stdout.splitlines() if "other/zz" in ln)
    q = env.run("brief")
    assert not any(ln.startswith("!! ") for ln in q.stdout.splitlines())


def _write_handoffs(env):
    h = env.root / "handoffs"
    h.mkdir(parents=True)
    for i in range(1, 5):
        extra = " touches ecosim/reader.py" if i == 1 else ""
        (h / f"2024010{i}T000000Z-a1.md").write_text(f"# Handoff: h{i}\n\nBODY-{i}{extra}\n")


def test_brief_handoffs_newest_first_and_limited(env):
    _write_handoffs(env)
    p = env.run("brief", "--handoffs", "2")
    assert p.returncode == 0
    out = p.stdout
    assert out.index("BODY-4") < out.index("BODY-3")
    assert "BODY-2" not in out and "BODY-1" not in out


def test_brief_default_shows_three_handoffs(env):
    _write_handoffs(env)
    out = env.run("brief").stdout
    assert all(f"BODY-{i}" in out for i in (4, 3, 2))
    assert "BODY-1" not in out


def test_brief_files_adds_related_older_handoffs(env):
    _write_handoffs(env)
    out = env.run("brief", "--handoffs", "2", "--files", "ecosim/reader.py").stdout
    assert "### Related to your files" in out
    assert out.index("### Related to your files") < out.index("BODY-1")
    assert "BODY-2" not in out


def test_brief_output_capped(env):
    env.root.mkdir()
    (env.root / "project.md").write_text("PROJECT-TEXT\n")
    h = env.root / "handoffs"
    h.mkdir()
    for i in range(1, 4):
        (h / f"2024010{i}T000000Z-a1.md").write_text(f"# Handoff: h{i}\n\n" + "z" * 60000 + "\n")
    p = env.run("brief")
    assert p.returncode == 0
    assert len(p.stdout) <= 40000
    assert "[truncated: run ctx brief --handoffs 1 or read .context/handoffs/]" in p.stdout
    assert "PROJECT-TEXT" in p.stdout


def test_brief_hook_prints_agent_id_first(env):
    p = env.run("brief", "--hook", stdin='{"session_id":"ABCDEF123456"}')
    assert p.returncode == 0, out_all(p)
    assert p.stdout.splitlines()[0] == "Your ctx agent id: claude-abcdef12"


def test_brief_hook_garbage_stdin_exit0_no_traceback(env):
    p = env.run("brief", "--hook", stdin="not json {{{")
    assert p.returncode == 0
    assert "Traceback" not in out_all(p)


def test_brief_hook_empty_stdin_exit0(env):
    p = env.run("brief", "--hook", stdin="")
    assert p.returncode == 0
    assert "Traceback" not in out_all(p)


def test_brief_hook_malformed_claims_exit0_no_traceback(env):
    env.root.mkdir()
    env.claims_path.write_text("{not json")
    p = env.run("brief", "--hook", stdin='{"session_id":"ABCDEF123456"}')
    assert p.returncode == 0
    assert "Traceback" not in out_all(p)


def test_brief_hook_outside_git_and_no_ctx_dir_exit0(tmp_path):
    d = tmp_path / "nogit"
    d.mkdir()
    p = run_ctx(["brief", "--hook"], d, {"GIT_CEILING_DIRECTORIES": str(tmp_path)}, "{}")
    assert p.returncode == 0
    assert "Traceback" not in out_all(p)


def test_no_git_no_ctx_dir_is_exit2(tmp_path):
    d = tmp_path / "nogit"
    d.mkdir()
    p = run_ctx(["claims"], d, {"GIT_CEILING_DIRECTORIES": str(tmp_path)})
    assert p.returncode == 2
    assert p.stderr.strip()


# 11. check -----------------------------------------------------------------

def _check_env(gitrepo, tmp_path):
    root = tmp_path / "ctxroot"
    root.mkdir()
    return root, {"CTX_DIR": str(root)}


def test_check_missing_path_reports_only_real_candidates(gitrepo, tmp_path):
    root, e = _check_env(gitrepo, tmp_path)
    (gitrepo / "exists").mkdir()
    (gitrepo / "exists" / "file.py").write_text("")
    (root / "topology.md").write_text(
        "- `ecosim/missing.py` gone\n"
        "- `missing_top.py` gone\n"
        "- `exists/file.py` fine\n"
        "- `README.md` fine\n"
        "- `.context/foo.md` skipped\n"
        "- `has space/x.py` skipped\n"
        "- `a/<b>.md` skipped\n"
        "- `src/*.py` skipped\n"
        "- `/abs/path.py` skipped\n"
        "- `plainword` skipped\n"
    )
    p = run_ctx(["check"], gitrepo, e)
    assert p.returncode == 1
    lines = [ln for ln in out_all(p).splitlines() if ln.strip()]
    assert sorted(lines) == [
        "MISSING_PATH topology.md ecosim/missing.py",
        "MISSING_PATH topology.md missing_top.py",
    ]


def test_check_clean_exit0_no_output(gitrepo, tmp_path):
    root, e = _check_env(gitrepo, tmp_path)
    (root / "topology.md").write_text("see `README.md` and `.context/x.md`\n")
    p = run_ctx(["check"], gitrepo, e)
    assert p.returncode == 0
    assert out_all(p).strip() == ""


def test_check_no_context_at_all_is_clean(env):
    p = env.run("check")
    assert p.returncode == 0
    assert out_all(p).strip() == ""


def test_brief_check_section_reports_problems(env):
    env.write_claims([rec("zzdead", "old", PAST)])
    p = env.run("brief")
    assert p.returncode == 0
    tail = p.stdout.split("## Check", 1)[1]
    assert "EXPIRED_CLAIM zzdead old" in tail


# 12. concurrency -----------------------------------------------------------

def test_concurrent_claims_exactly_one_winner(env):
    n = 8
    procs = [
        subprocess.Popen(
            [sys.executable, str(CTX), "claim", "--as", f"w{i}", "shared/file.py"],
            cwd=str(env.cwd), env={**_base_env(), "CTX_DIR": str(env.root)},
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        for i in range(n)
    ]
    codes = []
    for pr in procs:
        pr.communicate(timeout=30)
        codes.append(pr.returncode)
    assert sorted(codes) == [0] + [1] * (n - 1), codes
    data = json.loads(env.claims_path.read_text())
    assert [c["path"] for c in data["claims"]] == ["shared/file.py"]
    winner = codes.index(0)
    assert data["claims"][0]["agent"] == f"w{winner}"


# --------------------------------------------------------------------------- review fixes (lead, after 0.2 review)

def test_case_variants_conflict(env):
    """Case-insensitive filesystems (macOS default): Foo.py and foo.py are one file."""
    assert env.run("claim", "--as", "a1", "src/Foo.py").returncode == 0
    p = env.run("claim", "--as", "a2", "src/foo.py")
    assert p.returncode == 1 and "CONFLICT" in p.stderr
    assert env.run("claim", "--as", "a3", "SRC").returncode == 1


def test_release_matches_case_insensitively(env):
    env.run("claim", "--as", "a1", "src/Foo.py")
    p = env.run("release", "--as", "a1", "src/foo.py")
    assert "RELEASED" in p.stdout and env.claims() == []


@pytest.mark.parametrize("raw", ["", "   "])
def test_empty_path_rejected_not_whole_repo(env, raw):
    p = env.run("claim", "--as", "a1", raw)
    assert p.returncode == 2
    assert not env.claims_path.exists()


def test_handoff_survives_malformed_claims(env):
    env.root.mkdir(parents=True)
    env.claims_path.write_text("{not json")
    p = env.run("handoff", "--as", "a1", stdin="notes\n")
    assert p.returncode == 0
    files = list((env.root / "handoffs").glob("*.md"))
    assert len(files) == 1
    assert "claims held: unknown (claims.json malformed)" in files[0].read_text()
    assert env.claims_path.read_text() == "{not json"  # never reset


def test_titles_and_notes_cannot_inject_lines(env):
    env.run("decide", "--as", "a1", "real\n- status: rejected", stdin="")
    text = next((env.root / "decisions").glob("0001-*.md")).read_text()
    assert "- status: rejected" not in text.splitlines()
    env.run("handoff", "--as", "a1", "--title", "t\n- agent: evil", stdin="b\n")
    htext = next((env.root / "handoffs").glob("*.md")).read_text()
    assert "- agent: evil" not in htext.splitlines()
    env.run("claim", "--as", "a1", "--note", "line1\nline2", "x.py")
    assert "\n" not in env.claims()[0]["note"]


def test_hook_keeps_agent_id_and_other_sections_when_one_section_breaks(env):
    (env.root / "decisions").mkdir(parents=True)
    (env.root / "project.md").write_text("PROJECT TEXT\n")
    os.chmod(env.root / "decisions", 0)
    try:
        p = env.run("brief", "--hook", stdin='{"session_id":"ABCDEF123456"}')
    finally:
        os.chmod(env.root / "decisions", 0o755)
    assert p.returncode == 0 and "Traceback" not in out_all(p)
    assert p.stdout.splitlines()[0] == "Your ctx agent id: claude-abcdef12"
    assert "PROJECT TEXT" in p.stdout and "## Check" in p.stdout


def test_hook_survives_ascii_only_stdout(env):
    env.root.mkdir(parents=True)
    (env.root / "project.md").write_text("café → ok\n", encoding="utf-8")
    p = env.run("brief", "--hook", stdin="{}", PYTHONIOENCODING="ascii")
    assert p.returncode == 0 and "Traceback" not in out_all(p)
    assert "## Project" in p.stdout and "## Check" in p.stdout


def test_option_abbreviations_rejected(env):
    assert env.run("brief", "--hoo").returncode == 2


def test_inherited_git_env_cannot_reach_the_real_repo(tmp_path, monkeypatch):
    """Regression: GIT_DIR/GIT_WORK_TREE exported by a git hook or `rebase -x` must not redirect the
    tmp-repo git commands or ctx onto another repository."""
    decoy = tmp_path / "decoy"
    decoy.mkdir()
    git(decoy, "init", "-q")
    cfg_before = (decoy / ".git" / "config").read_text()
    monkeypatch.setenv("GIT_DIR", str(decoy / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(decoy))
    monkeypatch.setenv("GIT_INDEX_FILE", str(decoy / ".git" / "index"))
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    (repo / "f.txt").write_text("x")
    git(repo, "add", "f.txt")
    git(repo, "commit", "-q", "-m", "init")
    p = run_ctx(["claim", "--as", "a1", "f.txt"], repo)
    assert p.returncode == 0, p.stderr
    assert (repo / ".context" / "claims.json").exists()
    assert not (decoy / ".context").exists()
    assert (decoy / ".git" / "config").read_text() == cfg_before
    assert git(decoy, "branch", "--list") == ""  # no commits/branches were created in the decoy
