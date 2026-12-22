"""Acceptance tests for micro-phase 0.1 (repo scaffold) and the package layout move (decision 0013)."""
import ast
import configparser
import importlib
import pkgutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "ecosim"

SUBPACKAGES = [
    "world", "config", "profile", "infrastructure", "cognition",
    "policy", "planning", "simulation", "evaluation", "visualization",
]
OLD_MODULES = ["personas", "browser", "llm", "spend", "stores"]


def _pyproject():
    return tomllib.loads((ROOT / "pyproject.toml").read_text())


def _gitignore_lines():
    return [ln.strip() for ln in (ROOT / "ecosim/../.gitignore").read_text().splitlines()
            if ln.strip() and not ln.startswith("#")]


def test_pyproject_package_and_python_version():
    """0.1 deliverable: pyproject.toml, Python 3.11, package `ecosim/`."""
    proj = _pyproject()
    assert proj["project"]["name"] == "ecosim"
    assert proj["project"]["requires-python"].replace(" ", "") == ">=3.11"
    assert proj["tool"]["setuptools"]["packages"]["find"]["include"] == ["ecosim*"]
    assert (PKG / "__init__.py").is_file()


def test_pytest_config_matches_agents_md():
    """0.1 deliverable: pytest config; AGENTS.md says tests live in tests/ and run via `python3 -m pytest`."""
    cfg = _pyproject()["tool"]["pytest"]["ini_options"]
    assert cfg["testpaths"] == ["tests"]
    assert "." in cfg["pythonpath"]
    agents = (ROOT / "AGENTS.md").read_text()
    assert "python3 -m pytest" in agents
    assert "`tests/`" in agents and (ROOT / "tests").is_dir()


def test_gitignore_covers_local_state():
    """0.1 deliverable: .gitignore covers .context/, .env*, data/, worktrees (checked via git itself)."""
    lines = _gitignore_lines()
    for needed in (".context/", ".env", ".env.*", "data/", ".worktrees/"):
        assert needed in lines, needed
    assert "results/" not in lines and "results" not in lines


def test_gitignore_behaviour_in_tmp_repo(tmp_path):
    """0.1 deliverable: git really ignores .context, .env*, data/, worktrees, but tracks results/."""
    import os
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    (tmp_path / ".gitignore").write_text((ROOT / ".gitignore").read_text())
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, env=env, check=True)

    def ignored(p):
        r = subprocess.run(["git", "check-ignore", "-q", p], cwd=tmp_path, env=env)
        return r.returncode == 0

    for p in (".context/x.md", ".env", ".env.local", ".env.production", "data/opera/a.parquet",
              ".worktrees/viz/f.py", "ecosim/__pycache__/a.pyc"):
        assert ignored(p), p
    for p in ("results/report.md", "results/.gitkeep", "ecosim/world/browser.py", "docs/plan.md"):
        assert not ignored(p), p


def test_results_dir_is_tracked():
    """0.1 deliverable: `results/` is tracked (exists, has .gitkeep)."""
    assert (ROOT / "results").is_dir()
    assert (ROOT / "results" / ".gitkeep").is_file()


def test_claude_md_is_exactly_agents_import():
    """0.1 deliverable: CLAUDE.md is one line: `@AGENTS.md`."""
    text = (ROOT / "CLAUDE.md").read_text()
    assert text.strip() == "@AGENTS.md"
    assert len(text.strip().splitlines()) == 1
    assert (ROOT / "AGENTS.md").is_file()


def test_agents_md_is_canonical_and_complete():
    """0.1 done-when: both instruction files load; AGENTS.md carries the canonical sections and hard rules."""
    text = (ROOT / "AGENTS.md").read_text()
    assert text.startswith("# ")
    for needle in ("docs/plan.md", "ctx.py brief", "## Hard rules", "## Git", "## Layout",
                   "ShopMind", "OPeRA", "No secrets"):
        assert needle in text, needle
    assert "CLAUDE.md" in text and "imports" in text


def test_agents_md_layout_table_paths_exist():
    """0.1 contract: AGENTS.md Layout table paths (where code, tests, docs go) exist."""
    text = (ROOT / "AGENTS.md").read_text()
    section = text.split("## Layout", 1)[1]
    paths = [ln.split("`")[1] for ln in section.splitlines() if ln.startswith("| `")]
    assert paths
    for p in paths:
        if p == ".context/":
            continue  # local, never committed
        assert (ROOT / p.split()[0]).exists(), p


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_is_importable_package(name):
    """layout (0013): every ecosim subpackage has __init__.py and imports cleanly."""
    assert (PKG / name / "__init__.py").is_file()
    mod = importlib.import_module(f"ecosim.{name}")
    assert mod.__name__ == f"ecosim.{name}"


def test_every_module_imports_cleanly():
    """0.1 done-when / layout: every module under ecosim imports without error (no dangling old paths)."""
    failures = []
    for info in pkgutil.walk_packages([str(PKG)], prefix="ecosim."):
        if info.name.endswith("__main__"):
            continue
        try:
            importlib.import_module(info.name)
        except ModuleNotFoundError as e:
            if e.name and e.name.split(".")[0] in ("playwright", "modal", "pyarrow"):
                continue  # optional extras
            failures.append((info.name, repr(e)))
        except Exception as e:  # noqa: BLE001
            failures.append((info.name, repr(e)))
    assert not failures, failures


def test_package_has_version():
    """0.1 done-when: package installs/imports with a version."""
    import ecosim
    assert ecosim.__version__


def test_plan_layout_modules_exist_where_built():
    """layout (0013): the moved modules sit at the plan's module paths."""
    for rel in ("world/browser.py", "world/store.py", "profile/profile_sampler.py",
                "infrastructure/llm_client.py", "infrastructure/spend.py"):
        assert (PKG / rel).is_file(), rel
    assert (ROOT / "scripts/modal_vllm.py").is_file()
    assert (ROOT / "tools/ctx.py").is_file()
    assert (ROOT / "stores").is_dir()


@pytest.mark.parametrize("name", OLD_MODULES)
def test_old_module_paths_are_gone(name):
    """layout (0013): pre-move module paths no longer exist as source (no shims)."""
    assert not (PKG / f"{name}.py").exists()
    d = PKG / name
    assert not d.exists() or not list(d.rglob("*.py")), f"{d} still has source"
    assert not (d / "__init__.py").exists()


@pytest.mark.parametrize("name", OLD_MODULES)
def test_old_module_paths_do_not_import(name):
    """layout (0013): `import ecosim.<old>` fails (shim removed)."""
    sys.modules.pop(f"ecosim.{name}", None)
    try:
        mod = importlib.import_module(f"ecosim.{name}")
    except ImportError:
        return
    # A leftover untracked __pycache__-only dir imports as an empty namespace package; that is not a shim.
    srcs = [f for p in mod.__path__ for f in Path(p).rglob("*.py")]
    assert getattr(mod, "__file__", None) is None and not srcs, f"ecosim.{name} still importable"


def test_nothing_imports_old_paths():
    """layout (0013): no tracked py file imports the old module paths."""
    bad = []
    old = {f"ecosim.{n}" for n in OLD_MODULES}
    for path in list(PKG.rglob("*.py")) + list((ROOT / "tests").rglob("*.py")) + \
            list((ROOT / "scripts").rglob("*.py")) + list((ROOT / "tools").rglob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.level == 0:
                    names = [mod] + [f"{mod}.{a.name}" for a in node.names]
            for n in names:
                if n in old or any(n.startswith(o + ".") for o in old):
                    bad.append((str(path.relative_to(ROOT)), n))
    assert not bad, bad


def test_plan_does_not_reference_old_paths():
    """layout (0013): docs/plan.md module paths point at the new layout."""
    plan = (ROOT / "docs/plan.md").read_text()
    for old in ("ecosim/personas.py", "ecosim/browser.py", "ecosim/llm.py", "ecosim/spend.py"):
        assert old not in plan, old
    assert "decision 0013" in plan


def test_tests_tree_mirrors_package():
    """layout (0013): tests/ mirrors ecosim/ for the moved modules."""
    for rel in ("tests/world/test_browser.py", "tests/world/test_store.py",
                "tests/profile/test_profile_sampler.py", "tests/infrastructure/test_llm_client.py",
                "tests/infrastructure/test_spend.py"):
        assert (ROOT / rel).is_file(), rel


def test_pytest_collects_without_error():
    """0.1 done-when: `pytest` runs green (collection of the whole suite has no errors)."""
    import os
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    r = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
                        "--ignore=tests/acceptance"],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
