"""Cross-OS PostToolUse validation hook.

Enforces two hard invariants without failing during early scaffolding:
1. Zero-leakage firewall: `src/xword/player/*.py` never imports `creator`.
2. Checker gate: if `assignment/check_puzzle.py` exists, run its `check()`
   against any exported puzzle JSONs under `deliverables/` and `runs/`.
"""

from __future__ import annotations

import ast
import importlib.util
import inspect
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLAYER_DIR = ROOT / "src" / "xword" / "player"
CHECKER_PATH = ROOT / "assignment" / "check_puzzle.py"

NON_PUZZLE_FILENAMES = {
    "manifest.json",
    "traces.json",
    "state.json",
    "creator_state.json",
    "predictions.json",
    "candidates.json",
    "top10.json",
    "spend.json",
    "eval_results.json",
}


def check_player_imports() -> list[str]:
    """Return a list of violation descriptions if player/ imports creator/."""
    violations: list[str] = []
    if not PLAYER_DIR.exists():
        return violations

    for py_file in sorted(PLAYER_DIR.rglob("*.py")):
        source = py_file.read_text(encoding="utf-8")
        if not source.strip():
            continue
        try:
            tree = ast.parse(source, filename=str(py_file))
        except SyntaxError as exc:
            violations.append(f"{py_file.relative_to(ROOT)}: SyntaxError: {exc}")
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "creator" in alias.name.split("."):
                        violations.append(
                            f"{py_file.relative_to(ROOT)}:{node.lineno} imports {alias.name}"
                        )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if "creator" in mod.split("."):
                    violations.append(
                        f"{py_file.relative_to(ROOT)}:{node.lineno} imports from {mod}"
                    )
    return violations


def load_checker():
    """Dynamically load assignment/check_puzzle.py if present."""
    if not CHECKER_PATH.exists():
        return None
    spec = importlib.util.spec_from_file_location("assignment_check_puzzle", CHECKER_PATH)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def invoke_checker(checker_mod, puzzle_path: Path) -> None:
    """Invoke assignment/check_puzzle.py's check(p) and raise on any returned errors."""
    check_fn = getattr(checker_mod, "check", None)
    if check_fn is None:
        raise RuntimeError(f"{CHECKER_PATH} does not define check()")

    data = json.loads(puzzle_path.read_text(encoding="utf-8"))
    errors = check_fn(data)
    if errors:
        raise ValueError("; ".join(errors))


def find_exported_puzzles() -> list[Path]:
    """Find exported puzzle JSON files under deliverables/ and runs/."""
    candidates: list[Path] = []
    deliverables_dir = ROOT / "deliverables"
    if deliverables_dir.exists():
        for p in sorted(deliverables_dir.glob("*.json")):
            if p.name not in NON_PUZZLE_FILENAMES:
                candidates.append(p)

    runs_dir = ROOT / "runs"
    if runs_dir.exists():
        for p in sorted(runs_dir.rglob("*.json")):
            if p.name in NON_PUZZLE_FILENAMES:
                continue
            if p.name.startswith(("round-", "final-", "puzzle")):
                candidates.append(p)
    return candidates


def main() -> int:
    violations = check_player_imports()
    if violations:
        print("HOOK ERROR: Player-Creator leakage detected:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1

    checker_mod = load_checker()
    puzzles = find_exported_puzzles()
    if checker_mod is None or not puzzles:
        return 0

    failures: list[str] = []
    for puzzle_path in puzzles:
        try:
            invoke_checker(checker_mod, puzzle_path)
        except Exception as exc:
            failures.append(f"{puzzle_path.relative_to(ROOT)}: {exc}")

    if failures:
        print("HOOK ERROR: Puzzle validation failed:", file=sys.stderr)
        for fail in failures:
            print(f"  - {fail}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
