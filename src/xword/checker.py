"""Puzzle export schema, deterministic invariant gate, and assignment/check_puzzle.py wrapper."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

from xword.creator.grid import GridLayout
from xword.models import DayCorpus, PersonaPlayResult, PublicEntry, PublicPuzzle
from xword.rules import ANSWER_PATTERN, GRID_SIZE, MISS_LIMITS, WORDS_PER_PUZZLE, clue_contains_answer

CHECKER_PATH = Path(__file__).resolve().parent.parent.parent / "assignment" / "check_puzzle.py"


def load_assignment_checker():
    """Dynamically load assignment/check_puzzle.py if present (never modifying it)."""
    if not CHECKER_PATH.exists():
        return None
    spec = importlib.util.spec_from_file_location("assignment_check_puzzle", CHECKER_PATH)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def call_assignment_check(checker_mod: Any, data: dict[str, Any]) -> None:
    """Invoke assignment/check_puzzle.py's check(p) and raise on any returned errors."""
    check_fn = getattr(checker_mod, "check", None)
    if check_fn is None:
        raise RuntimeError(f"{CHECKER_PATH} does not define check()")
    errors = check_fn(data)
    if errors:
        raise ValueError("assignment/check_puzzle.py failed:\n  - " + "\n  - ".join(errors))


def build_exported_puzzle_dict(
    *,
    puzzle_id: str,
    news_date: str,
    layout: GridLayout,
    tiers: list[int],
    corpus: DayCorpus,
    traces: list[PersonaPlayResult],
) -> dict[str, Any]:
    """Build export JSON matching assignment/sample_puzzle.json schema exactly."""
    art_map = {a.id: a for a in corpus.articles}
    words_out: list[dict[str, Any]] = []
    for pw, tier in zip(layout.words, tiers):
        art = art_map[pw.candidate.article_id]
        clue = pw.candidate.clues.get(tier) or next(iter(pw.candidate.clues.values()))
        words_out.append(
            {
                "id": pw.id,
                "direction": pw.direction,
                "row": pw.row,
                "col": pw.col,
                "answer": pw.candidate.answer,
                "clue": clue,
                "topic": pw.candidate.topic,
                "source": {
                    "title": art.title,
                    "url": art.url,
                    "published_date": art.published_date,
                },
            }
        )

    plays_out: list[dict[str, Any]] = []
    for tr in traces:
        plays_out.append(
            {
                "persona": tr.persona,
                "attempts": [{"word": a.word, "guess": a.guess} for a in tr.attempts],
                "gave_up": tr.gave_up,
                "words_solved": tr.words_solved,
            }
        )

    return {
        "puzzle_id": puzzle_id,
        "news_date": news_date,
        "grid": layout.filled_grid,
        "words": words_out,
        "plays": plays_out,
    }


def layout_to_public_puzzle(
    puzzle_id: str,
    layout: GridLayout,
    tiers: list[int],
) -> PublicPuzzle:
    """Strip answers, topics, tiers, and source URLs into PublicPuzzle for the Player."""
    public_entries: list[PublicEntry] = []
    for pw, tier in zip(layout.words, tiers):
        clue = pw.candidate.clues.get(tier) or next(iter(pw.candidate.clues.values()))
        public_entries.append(
            PublicEntry(
                id=pw.id,
                direction=pw.direction,
                row=pw.row,
                col=pw.col,
                length=len(pw.candidate.answer),
                clue=clue,
            )
        )
    return PublicPuzzle(puzzle_id=puzzle_id, mask=layout.mask, entries=public_entries)


def verify_puzzle_invariants(data: dict[str, Any]) -> None:
    """Enforce deterministic rules plus assignment/check_puzzle.py when present."""
    checker_mod = load_assignment_checker()
    if checker_mod is not None:
        call_assignment_check(checker_mod, data)
        return

    grid = data.get("grid", [])
    words = data.get("words", [])
    plays = data.get("plays", [])
    if len(grid) != GRID_SIZE or len(words) != WORDS_PER_PUZZLE:
        raise ValueError("Invalid grid or word count.")
    for w in words:
        if not ANSWER_PATTERN.match(w["answer"]):
            raise ValueError(f"Invalid answer: {w['answer']}")
        if clue_contains_answer(w["answer"], w["clue"]):
            raise ValueError(f"Clue leaks answer {w['answer']}")
    for p in plays:
        limit = MISS_LIMITS[p["persona"]]
        streak = 0
        for a in p["attempts"]:
            if streak >= limit:
                raise ValueError(f"{p['persona']} kept playing after giving up")
            ans = next(w["answer"] for w in words if w["id"] == a["word"])
            streak = 0 if a["guess"] == ans else streak + 1


def export_and_check_puzzle(
    data: dict[str, Any],
    output_path: Path,
) -> None:
    """Write puzzle JSON and validate via assignment/check_puzzle.py."""
    verify_puzzle_invariants(data)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    checker_mod = load_assignment_checker()
    if checker_mod is not None:
        loaded = json.loads(output_path.read_text(encoding="utf-8"))
        call_assignment_check(checker_mod, loaded)
