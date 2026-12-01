"""The domain layer imports nothing but the standard library and itself.

`import-linter` (run in CI) checks the direction of dependencies between
layers. This test checks the stronger rule for the innermost one: no framework,
no driver, no SDK. If the domain needs a third-party package, that is a design
conversation, and this failing test is where it starts.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

DOMAIN = Path(__file__).parents[2] / "src" / "yatendi" / "domain"


def _imported_roots(path: Path) -> set[str]:
    roots: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def test_domain_imports_only_the_standard_library() -> None:
    allowed = set(sys.stdlib_module_names) | {"yatendi"}
    offenders = {
        f"{path.name}: {root}"
        for path in DOMAIN.glob("*.py")
        for root in _imported_roots(path)
        if root not in allowed
    }
    assert not offenders, f"third-party imports in the domain layer: {sorted(offenders)}"


def test_domain_only_reaches_into_itself() -> None:
    offenders: set[str] = set()
    for path in DOMAIN.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.startswith("yatendi.")
                and not node.module.startswith("yatendi.domain")
            ):
                offenders.add(f"{path.name}: {node.module}")
    assert not offenders, f"the domain layer imports outer layers: {sorted(offenders)}"
