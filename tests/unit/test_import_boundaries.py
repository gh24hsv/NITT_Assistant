"""Module boundaries (docs/architecture.md, "Module boundaries").

Enforces prohibited dependencies per package and the absence of import cycles between
repository modules. Packages that do not exist yet are simply not scanned.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PACKAGES = ["contracts", "config", "db", "core", "ingest", "api", "workers", "eval"]

APP_LAYERS = {"api", "ingest", "workers", "eval"}
WEB = {"fastapi", "starlette", "uvicorn"}
DB_DRIVERS = {"psycopg", "psycopg2", "pgvector", "sqlalchemy", "asyncpg"}
FRAMEWORK_CHAINS = {"langchain", "langchain_core", "langchain_community", "llama_index"}

FORBIDDEN: dict[str, set[str]] = {
    "contracts": {"config", "db", "core"} | APP_LAYERS | WEB | DB_DRIVERS,
    "config": {"db", "core"} | APP_LAYERS | WEB | DB_DRIVERS,
    "db": {"core"} | APP_LAYERS | WEB,
    "core": APP_LAYERS | WEB,
}


def _module_name(path: Path, root: Path) -> str:
    parts = list(path.relative_to(root).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.add(node.module)
            found.update(f"{node.module}.{alias.name}" for alias in node.names)
    return found


def import_graph(root: Path, packages: list[str]) -> dict[str, set[str]]:
    """Map each repository module to the repository modules it imports."""
    files = {
        _module_name(p, root): p
        for pkg in packages
        if (root / pkg).is_dir()
        for p in (root / pkg).rglob("*.py")
    }
    return {name: {m for m in _imports(path) if m in files} for name, path in files.items()}


def find_cycle(graph: dict[str, set[str]]) -> list[str] | None:
    """Return one import cycle as a list of modules, or None."""
    state: dict[str, int] = {}  # 1 = on stack, 2 = done
    stack: list[str] = []

    def visit(node: str) -> list[str] | None:
        state[node] = 1
        stack.append(node)
        for nxt in sorted(graph.get(node, ())):
            if state.get(nxt) == 1:
                return [*stack[stack.index(nxt) :], nxt]
            if nxt not in state and (cycle := visit(nxt)):
                return cycle
        stack.pop()
        state[node] = 2
        return None

    for node in sorted(graph):
        if node not in state and (cycle := visit(node)):
            return cycle
    return None


def _python_files(package: str) -> list[Path]:
    return sorted((ROOT / package).rglob("*.py")) if (ROOT / package).is_dir() else []


@pytest.mark.parametrize("package", sorted(FORBIDDEN))
def test_prohibited_dependencies(package: str) -> None:
    files = _python_files(package)
    assert files, f"{package} has no modules to check"
    for path in files:
        tops = {name.split(".")[0] for name in _imports(path)}
        bad = tops & FORBIDDEN[package]
        assert not bad, f"{path.relative_to(ROOT)} imports {sorted(bad)}"


def test_no_framework_chains_anywhere() -> None:
    for package in [*PACKAGES, "tests"]:
        for path in _python_files(package):
            tops = {name.split(".")[0] for name in _imports(path)}
            assert not tops & FRAMEWORK_CHAINS, f"{path.relative_to(ROOT)} uses a framework chain"


def test_no_import_cycles_between_repository_modules() -> None:
    graph = import_graph(ROOT, PACKAGES)
    assert graph
    assert find_cycle(graph) is None


def test_cycle_detector_finds_a_planted_cycle(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "a.py").write_text("import pkg.b\n")
    (pkg / "b.py").write_text("from pkg import c\n")
    (pkg / "c.py").write_text("from pkg.a import x\n")
    assert find_cycle(import_graph(tmp_path, ["pkg"])) == ["pkg.a", "pkg.b", "pkg.c", "pkg.a"]
