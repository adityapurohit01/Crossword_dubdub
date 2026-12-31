"""Zero-leakage firewall tests for src/xword/player/ and PublicPuzzle."""

from __future__ import annotations

import ast
from pathlib import Path

from xword.models import PublicEntry, PublicPuzzle
from xword.rules import assert_disjoint_dates, clue_contains_answer

PLAYER_DIR = Path(__file__).resolve().parent.parent / "src" / "xword" / "player"


def test_player_never_imports_creator() -> None:
    """AST check: no module in src/xword/player/ may import xword.creator."""
    py_files = sorted(PLAYER_DIR.rglob("*.py"))
    assert py_files, "Expected Python files in src/xword/player/"

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "creator" not in alias.name.split("."), (
                        f"{py_file} imports forbidden module {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "creator" not in mod.split("."), (
                    f"{py_file} imports from forbidden module {mod}"
                )


def test_public_puzzle_has_no_answer_topic_or_url_fields() -> None:
    """Verify PublicPuzzle and PublicEntry expose zero secret fields."""
    entry_fields = set(PublicEntry.model_fields.keys())
    puzzle_fields = set(PublicPuzzle.model_fields.keys())
    forbidden = {"answer", "answers", "topic", "topics", "url", "source", "sources", "article_id"}
    assert not (entry_fields & forbidden)
    assert not (puzzle_fields & forbidden)


def test_clue_leakage_normalization() -> None:
    """Clue leakage detector catches punctuation/space-split answer occurrences."""
    assert clue_contains_answer("KOHLI", "Star batter V. Koh-li hits century")
    assert not clue_contains_answer("KOHLI", "Indian captain scores century in Perth")


def test_disjoint_dates_validation() -> None:
    """Schedule validator rejects overlapping date splits."""
    assert_disjoint_dates(
        dev=["2026-12-19", "2026-12-20"],
        eval_dates=["2026-12-13", "2026-12-14"],
        train=["2026-12-22", "2026-12-23"],
        final=["2026-12-31", "2027-01-01"],
    )
