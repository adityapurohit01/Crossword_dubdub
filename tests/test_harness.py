"""Tests for the frozen Player harness: streak limits, pattern filter, retry rules, freeze hash."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

from xword.config import load_config
from xword.llm import LLMClient
from xword.models import CandidateGuess, DayCorpus, PublicEntry, PublicPuzzle
from xword.news.sources import MockNewsSource
from xword.player.agent import ClueCandidateList, PlayerTurnResponse
from xword.player.harness import compute_player_freeze_hash, matches_pattern, play_puzzle


def _sample_public_puzzle() -> tuple[PublicPuzzle, dict[str, str]]:
    # Simple valid connected 9x9 layout with 8 words (4 across, 4 down)
    answers = {
        "1A": "CAT",
        "1D": "CAR",
        "2A": "RAT",
        "2D": "TAR",
        "3A": "DOG",
        "3D": "DIG",
        "4A": "GOT",
        "4D": "GAS",
    }
    mask = [
        "CAT#DOG##",
        "A#R#I#A##",
        "RAT#GOT##",
        "#########",
        "#########",
        "#########",
        "#########",
        "#########",
        "#########",
    ]
    # Replace letters in mask with '.' for PublicPuzzle
    public_mask = ["".join("#" if ch == "#" else "." for ch in row) for row in mask]
    entries = [
        PublicEntry(id="1A", direction="across", row=1, col=1, length=3, clue="Feline"),
        PublicEntry(id="1D", direction="down", row=1, col=1, length=3, clue="Auto"),
        PublicEntry(id="2A", direction="across", row=3, col=1, length=3, clue="Rodent"),
        PublicEntry(id="2D", direction="down", row=1, col=3, length=3, clue="Paving"),
        PublicEntry(id="3A", direction="across", row=1, col=5, length=3, clue="Canine"),
        PublicEntry(id="3D", direction="down", row=1, col=5, length=3, clue="Excavate"),
        PublicEntry(id="4A", direction="across", row=3, col=5, length=3, clue="Obtained"),
        PublicEntry(id="4D", direction="down", row=1, col=7, length=3, clue="Fuel"),
    ]
    return PublicPuzzle(puzzle_id="test-1", mask=public_mask, entries=entries), answers


def _sample_corpus() -> DayCorpus:
    src = MockNewsSource()
    arts = src.fetch_topic("2026-12-31", "sports")[:2]
    return DayCorpus(news_date="2026-12-31", source="mock", articles=arts)


def test_matches_pattern_strict() -> None:
    assert matches_pattern("CAT", "___")
    assert matches_pattern("CAT", "C_T")
    assert not matches_pattern("CATS", "___")
    assert not matches_pattern("BAT", "C_T")
    assert not matches_pattern("CA1", "___")


def test_miss_limit_and_empty_guess_cutoff(tmp_path: Path) -> None:
    """Sports fan stops at exactly 3 misses (including empty-guess padding)."""
    cfg = load_config(Path("config.yaml"))
    cfg.run.cache_dir = tmp_path / "cache"
    cfg.llm.mode = "mock"
    puzzle, answers = _sample_public_puzzle()
    corpus = _sample_corpus()

    def wrong_handler(task_tag: str, prompt: str, model_cls: type[BaseModel]) -> BaseModel:
        return PlayerTurnResponse(
            clues=[
                ClueCandidateList(
                    id="1A",
                    candidates=[CandidateGuess(guess="BAD", confidence=0.9)],
                )
            ]
        )

    llm = LLMClient(cfg, mock_handler=wrong_handler)
    res = play_puzzle(
        puzzle=puzzle,
        corpus=corpus,
        persona_key="sports_fan",
        llm=llm,
        check_guess=lambda wid, g: answers[wid] == g,
    )
    assert res.words_solved == 0
    assert res.gave_up is True
    assert res.final_streak == 3
    assert len(res.attempts) == 3
    assert res.attempts[0].guess == "BAD"
    assert res.attempts[1].guess == ""
    assert res.attempts[2].guess == ""


def test_streak_reset_and_retry_only_on_new_letter(tmp_path: Path) -> None:
    """Correct guess resets streak; missed word is retried only after crossing letter reveals."""
    cfg = load_config(Path("config.yaml"))
    cfg.run.cache_dir = tmp_path / "cache"
    cfg.llm.mode = "mock"
    puzzle, answers = _sample_public_puzzle()
    corpus = _sample_corpus()

    calls = 0

    def adaptive_handler(task_tag: str, prompt: str, model_cls: type[BaseModel]) -> BaseModel:
        nonlocal calls
        calls += 1
        if calls == 1:
            # 1D wrong ("COP" matches ___), 1A right ("CAT" fills C_T -> 1D becomes C__)
            return PlayerTurnResponse(
                clues=[
                    ClueCandidateList(
                        id="1D",
                        candidates=[CandidateGuess(guess="COP", confidence=0.95)],
                    ),
                    ClueCandidateList(
                        id="1A",
                        candidates=[CandidateGuess(guess="CAT", confidence=0.80)],
                    ),
                ]
            )
        if calls == 2:
            # Now 1D has pattern C__, so it is eligible again and solved with CAR
            return PlayerTurnResponse(
                clues=[
                    ClueCandidateList(
                        id="1D",
                        candidates=[CandidateGuess(guess="CAR", confidence=0.99)],
                    )
                ]
            )
        return PlayerTurnResponse(clues=[])

    llm = LLMClient(cfg, mock_handler=adaptive_handler)
    res = play_puzzle(
        puzzle=puzzle,
        corpus=corpus,
        persona_key="sports_fan",
        llm=llm,
        check_guess=lambda wid, g: answers[wid] == g,
    )
    # Sequence: 1D("COP", miss -> streak=1), 1A("CAT", hit -> streak=0),
    # 1D("CAR", hit -> streak=0), then 3 empty guesses -> limit 3 reached.
    assert res.words_solved == 2
    assert res.gave_up is True
    assert res.final_streak == 3
    assert [(a.word, a.guess, a.correct) for a in res.attempts[:3]] == [
        ("1D", "COP", False),
        ("1A", "CAT", True),
        ("1D", "CAR", True),
    ]
    assert res.attempts[2].pattern_before == "C__"


def test_freeze_hash_deterministic() -> None:
    cfg = load_config(Path("config.yaml"))
    h1 = compute_player_freeze_hash(cfg)
    h2 = compute_player_freeze_hash(cfg)
    assert len(h1) == 64
    assert h1 == h2
