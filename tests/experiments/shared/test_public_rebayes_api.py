"""The experiments and tests reach rebayes through its public API only."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SOURCES = sorted(
    path
    for folder in ("experiments", "tests")
    for path in (ROOT / folder).rglob("*")
    if path.suffix in {".py", ".md", ".yaml"} and "__pycache__" not in path.parts
)


def _private_rebayes_imports(path: Path) -> list[str]:
    """Return every import of a private rebayes module or name in ``path``."""
    tree = ast.parse(path.read_text(), filename=str(path))
    found = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
            names = []
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            modules = [node.module]
            names = [alias.name for alias in node.names]
        else:
            continue

        for module in modules:
            parts = module.split(".")
            if parts[0] != "rebayes":
                continue

            private = [part for part in parts if part.startswith("_")]
            private += [name for name in names if name.startswith("_")]

            if private:
                found.append(f"{path.relative_to(ROOT)}:{node.lineno} {module} {private}")

    return found


def test_sources_import_no_private_rebayes_names():
    python_files = [path for path in SOURCES if path.suffix == ".py"]
    assert python_files, "no sources found; is ROOT the repository root?"

    offending = [hit for path in python_files for hit in _private_rebayes_imports(path)]
    assert offending == []
