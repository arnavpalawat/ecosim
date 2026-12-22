"""A miniature repo for tools/freeze_prompt.py, built from the tool's own lists (FILES, SYMBOLS, CONSTANTS), so it
holds every name the tool hashes however those lists change. Shared by tests/tools and tests/evaluation."""
from __future__ import annotations

from pathlib import Path

PRIOR = "ecosim/profile/priors/a.json"
# Values the tests read or change. Any other constant the tool names gets ``NAME = 1``.
CONSTANT_SOURCE = {
    "MAX_TOKENS": "MAX_TOKENS = 700",
    "DECODE_SEED": "SAMPLE_SEED = 20261222\nDECODE_SEED = SAMPLE_SEED",  # a name bound earlier in the file resolves
    "PROMPT_VARIANT": 'PROMPT_VARIANT = "control"',
    "CAP_TOKENS": "CAP_TOKENS = 8000",
    "SESSION_KEYS": 'SESSION_KEYS = ("max_tokens", "temperature")',
    "_DEFAULT_SESSION": '_DEFAULT_SESSION = {"max_tokens": 700, "temperature": 0.7}',
}
SCORER = "def score(x):\n    return 'scoring'\n"   # code beside the hashed symbols that the freeze must ignore


def stub_source(symbols: list[str], constants: list[str]) -> str:
    """A module with every constant and symbol named. ``f`` is ``def f(x): return "f"``; ``C.m`` is a method of C."""
    lines = [CONSTANT_SOURCE.get(c, f"{c} = 1") for c in constants]
    classes: dict[str, list[str]] = {}
    for s in symbols:
        head, _, method = s.partition(".")
        if method:
            classes.setdefault(head, []).append(method)
        else:
            lines.append(f'def {s}(x):\n    return "{s}"')
    for cls, methods in classes.items():
        lines.append(f"class {cls}:\n" + "\n".join(f'    def {m}(self):\n        return "{cls}.{m}"' for m in methods)
                     + "\n    def other(self):\n        return 2")
    return "\n".join(lines) + "\n" + SCORER


def build_tree(fp, root: Path) -> Path:
    """Write the miniature repo under ``root`` (no git, no freeze record). ``fp`` is the freeze tool as a module."""
    for rel in fp.FILES + [PRIOR]:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(f"# {rel}\n")
    for rel in dict.fromkeys(list(fp.SYMBOLS) + list(fp.CONSTANTS)):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(stub_source(fp.SYMBOLS.get(rel, []), fp.CONSTANTS.get(rel, [])))
    (root / "docs").mkdir(exist_ok=True)
    return root
