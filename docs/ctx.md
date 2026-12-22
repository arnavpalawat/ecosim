# `ctx`: shared context for coding agents (spec, micro-phase 0.2)

`ctx` lets several coding agents work on this repo at the same time, possibly in different git worktrees, without
stepping on each other. It also gives every new session the same starting brief. The context is **local**: it lives
in `.context/` (gitignored) in the main checkout and is never committed.

Implementation: `tools/ctx.py`, a single file, **Python 3.11 standard library only**, run as
`python3 tools/ctx.py <command> ...`.

## 1. Where the context lives

- If the environment variable `CTX_DIR` is set, the context root is that directory (tests use this).
- Otherwise run `git rev-parse --path-format=absolute --git-common-dir` from the current directory. If the result's
  last path component is `.git`, the context root is `<its parent>/.context`. That's the main checkout's folder, the
  same from every linked worktree. If the command fails or the repo is bare, exit 2 with an error on stderr.
- The root and its subfolders are created on the first write. Read-only commands on a missing root print empty
  sections and don't create it.

Layout under the root:

```
.context/
  project.md            # human/agent-written: goal, rules, decisions table, gates
  topology.md           # module map and contracts
  decisions/NNNN-<slug>.md
  handoffs/<YYYYMMDDTHHMMSSZ>-<agent>[-N].md
  claims.json           # live file claims
  .lock                 # flock target; never deleted
```

## 2. Paths

Command-line paths are resolved against the current working directory, then made relative to the top of the
**current worktree** (`git rev-parse --show-toplevel`). With `CTX_DIR` set and no git repo, they're made relative to
the current working directory.

- Stored form: POSIX separators, normalised (no `.` or `..` segments), no leading `./`, no trailing `/`.
- `.` (the worktree top itself) is stored as the empty string `""`, which means **the whole repo**.
- A path that resolves outside the worktree top is an error: exit 2, nothing written.
- Paths don't have to exist (you may claim a file before creating it).

**Overlap:** two stored paths `a` and `b` overlap if `a == b`, or either is `""`, or `b` starts with `a + "/"`, or
`a` starts with `b + "/"`. (`ecosim/reader` does **not** overlap `ecosim/reader.py`.)

## 3. Agent ids

Commands that write take `--as ID`. If it's missing, the `CTX_AGENT` environment variable is used. If neither is
given, exit 2. An id must match `^[a-z0-9][a-z0-9._:-]{0,63}$`, or exit 2.

## 4. Locking and atomic writes

- Every command that writes (`claim`, `release`, `handoff`, `decide`) holds an exclusive `fcntl.flock` on
  `<root>/.lock` for its whole read-check-write sequence. The lock is released automatically if the process dies.
- Files are written to a temp file in the same directory, then moved into place with `os.replace`, so readers never
  see a half-written file. Readers (`brief`, `claims`, `check`) don't take the lock.
- A missing or empty `claims.json` means no claims. A malformed one is an error (exit 2); it's never silently reset.

## 5. Commands

Exit codes: `0` success, `1` refused or issues found (claim conflict, `check` problems), `2` usage or environment error.

### `claim [--as ID] [--ttl MINUTES] [--note TEXT] PATH...`
- Default TTL is 120 minutes. TTL must be between 1 and 1440, or exit 2.
- Under the lock: load the claims, **drop expired ones** (`expires_at` <= now), then check every requested path
  against every live claim **held by a different agent**. If any overlaps, change nothing, print one line per
  conflict on stderr (`CONFLICT <requested> held by <agent> on <path> until <expires_at>`), and exit 1.
- Otherwise add the claims, and save the file with the expired claims removed. If the same agent re-claims a path
  it already holds, the claim is renewed (new `expires_at`, note updated), not duplicated. An agent's own
  overlapping claims never conflict with each other.
- Claim record: `{"path", "agent", "branch", "worktree", "note", "claimed_at", "expires_at"}`. `branch` is
  `git rev-parse --abbrev-ref HEAD` or `""`; `worktree` is the absolute worktree top or `""`. Times are UTC ISO 8601
  with a `Z` suffix, to the second.
- `claims.json` is `{"version": 1, "claims": [ ... ]}`.
- On success, print one line per claim: `CLAIMED <path> until <expires_at>`.

### `release [--as ID] [--force] [PATH...]`
- With no paths: release every claim held by ID.
- With paths: release ID's claims whose stored path equals one of them.
- `--force` (paths required, else exit 2): release the given paths **whoever holds them**. Print a `FORCED` line
  naming the previous holder.
- Releasing nothing is not an error. Print `RELEASED <path>` per removed claim. Exit 0.

### `claims [--all]`
Print the live claims as a table: path, agent, branch, expires_at, note. `--all` also lists expired claims, marked
`EXPIRED`. Exit 0.

### `handoff [--as ID] [--title TEXT]`
- The body is read from stdin. An empty or whitespace-only body means exit 2.
- Under the lock, write `handoffs/<UTC timestamp YYYYMMDDTHHMMSSZ>-<ID>.md`. If that name exists, add `-2`, `-3`, ...
- File contents: a header block, then the body:
  ```
  # Handoff: <title or "untitled">
  - agent: <ID>
  - time: <ISO UTC>
  - branch: <branch or "">
  - commit: <short HEAD sha or "">
  - worktree: <worktree path or "">
  - claims held: <comma-separated paths of ID's live claims, or "none">

  <body>
  ```
- Print the written path. Exit 0.

### `decide [--as ID] TITLE`
- The body is read from stdin (it may be empty).
- Under the lock: the number is 1 + the highest `NNNN` in `decisions/` (start at `0001`). The slug is the title
  lower-cased, with runs of non-alphanumerics turned into `-`, stripped of leading/trailing `-`, cut to 50 characters.
- File `decisions/NNNN-<slug>.md`:
  ```
  # NNNN. <title>
  - status: accepted
  - date: <ISO UTC>
  - agent: <ID>

  <body>
  ```
- Print the written path. Exit 0.

### `brief [--files PATH...] [--handoffs N] [--hook]`
Print, in this order, with `## ` section headings:
1. `## Project`: the contents of `project.md` (or `(none yet)`).
2. `## Topology`: the contents of `topology.md` (or `(none yet)`).
3. `## Decisions`: one line per decision file, `NNNN. <title>` (from the file's first heading), in number order.
4. `## Active claims`: the live claims. With `--files`, mark each claim that overlaps a given path with `!! `.
5. `## Recent handoffs`: the full text of the last N handoffs (default 3), newest first. With `--files`, also include
   up to N older handoffs whose text contains any given path (as stored), under `### Related to your files`.
6. `## Check`: the output of `check` (see below), or `ok`.

- Output is capped at 40,000 characters. If it's longer, earlier sections are kept whole and the handoffs are
  truncated, ending with a line `[truncated: run ctx brief --handoffs 1 or read .context/handoffs/]`.
- `--hook` mode is for the Claude Code SessionStart hook. Read a JSON object from stdin; if it has `session_id`, the
  first printed line is `Your ctx agent id: claude-<first 8 characters of session_id, lower-cased>`. **In `--hook`
  mode the command must always exit 0** and never print a traceback: any error becomes one line `ctx: <message>`.

### `check`
Report problems, one per line, and exit 1 if there are any (0 and no output when clean):
- `EXPIRED_CLAIM <path> <agent> <expires_at>` for expired claims still in `claims.json`.
- `MISSING_PATH topology.md <path>` for each backticked token in `topology.md` that looks like a repo path (contains
  `/`, or ends in `.py`, `.md`, `.json`, `.toml`, `.ts`, `.js`, `.html`), isn't absolute, doesn't start with `.context`,
  contains no spaces or `<`/`>`/`*`, and doesn't exist relative to the current worktree top.
- `MALFORMED claims.json` if it can't be parsed. In that case exit 1 and keep going with the other checks.

## 6. Resolved details (settled during implementation)

These points were open in the spec above. Behaviour as implemented and tested:

- **Path comparison is case-insensitive** (overlap, renew and release all compare case-folded paths). On the default
  macOS filesystem `Foo.py` and `foo.py` are the same file. On case-sensitive filesystems this can only cause a false
  conflict, never a missed one.
- **An empty or whitespace-only path argument is rejected** (exit 2). An unset shell variable must not silently claim
  the whole repo. Use `.` for that.
- Titles (`decide`, `handoff --title`) and `--note` are collapsed to one line, so they can't inject header lines or
  break the claims table.
- `handoff` still writes when `claims.json` is malformed, with `claims held: unknown (claims.json malformed)`.
  An agent's notes are never lost over an unrelated broken file.
- `brief`: each section fails on its own, as `(unavailable: ...)`, instead of losing the whole brief. In `--hook` mode
  the agent-id line is written and flushed first. Stdin is only read when it isn't a terminal.
- Output streams use `errors="replace"`, so a terminal that can't encode a path never turns a saved claim into a
  reported failure.
- Option abbreviations are disabled (`--hoo` is an error, not `--hook`).
- `release --force` prints `FORCED <path> (previously held by <agent>)`, then `RELEASED <path>`. `release` removes only
  the matching claims (expired or not). Pruning of other agents' expired claims happens on `claim`.
- `decide` with a blank title exits 2. A title whose slug comes out empty gets the slug `untitled`.
- `brief` (without `--hook`) exits 0 even when `check` finds problems; those problems appear under `## Check`. It exits
  2 only on environment errors. With a malformed `claims.json`, the claims section shows a placeholder.
- An empty claims list prints `(none)`. The claims table is column-aligned with spaces.
- A `claims.json` entry must have string `path`, `agent` and a parseable `expires_at`; anything else counts as malformed.
- Paths are passed through `realpath` before being made relative, so symlinked directories (e.g. macOS `/tmp`) resolve.
- Handoffs are ordered by their timestamp prefix, then modification time, then name.
- Argument errors exit 2.
- Untested, left open: which stream `check`/`release` lines go to; whether `handoff`/`decide` print absolute or
  relative paths; whether the truncation marker counts toward the 40,000-character cap (the total stays under it).

## 7. Non-goals

No network access. No git writes. No daemon. Claims are **advisory**: `ctx` doesn't stop a process from editing a
file. It tells agents who's working where.
