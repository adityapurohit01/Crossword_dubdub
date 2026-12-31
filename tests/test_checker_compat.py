"""Compatibility tests against assignment/check_puzzle.py and assignment/sample_puzzle.json."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from xword.checker import call_assignment_check, load_assignment_checker
from xword.config import load_config
from xword.llm import LLMClient
from xword.models import CandidateGuess, DayCorpus, PublicEntry, PublicPuzzle
from xword.news.sources import MockNewsSource
from xword.player.agent import ClueCandidateList, PlayerTurnResponse
from xword.player.harness import play_puzzle


def test_sample_puzzle_passes_official_checker() -> None:
    """assignment/sample_puzzle.json passes assignment/check_puzzle.check()."""
    sample_path = Path("assignment/sample_puzzle.json")
    checker = load_assignment_checker()
    assert checker is not None
    data = json.loads(sample_path.read_text(encoding="utf-8"))
    call_assignment_check(checker, data)


def test_player_plays_sample_puzzle_cleanly(tmp_path: Path) -> None:
    """Frozen Player harness plays assignment/sample_puzzle.json and passes check_puzzle.py."""
    sample_path = Path("assignment/sample_puzzle.json")
    sample = json.loads(sample_path.read_text(encoding="utf-8"))

    public_mask = ["".join("#" if ch == "#" else "." for ch in row) for row in sample["grid"]]
    answers = {w["id"]: w["answer"] for w in sample["words"]}
    pub_puzzle = PublicPuzzle(
        puzzle_id=sample["puzzle_id"],
        mask=public_mask,
        entries=[
            PublicEntry(
                id=w["id"],
                direction=w["direction"],
                row=w["row"],
                col=w["col"],
                length=len(w["answer"]),
                clue=w["clue"],
            )
            for w in sample["words"]
        ],
    )

    cfg = load_config(Path("config.yaml"))
    cfg.run.cache_dir = tmp_path / "cache"
    cfg.llm.mode = "mock"
    src = MockNewsSource()
    corpus = DayCorpus(
        news_date=sample["news_date"],
        source="mock",
        articles=src.fetch_topic(sample["news_date"], "sports")[:2],
    )

    def handler(task_tag: str, prompt: str, model_cls: type[BaseModel]) -> BaseModel:
        # Solve 5 of the 8 sample words cleanly
        clues = []
        for wid in ("1D", "2D", "3A", "5D", "7A"):
            clues.append(
                ClueCandidateList(
                    id=wid,
                    candidates=[CandidateGuess(guess=answers[wid], confidence=0.95)],
                )
            )
        return PlayerTurnResponse(clues=clues)

    llm = LLMClient(cfg, mock_handler=handler)
    plays = []
    for persona_key in ("sports_fan", "entertainment_fan", "current_affairs_fan"):
        res = play_puzzle(
            puzzle=pub_puzzle,
            corpus=corpus,
            persona_key=persona_key,
            llm=llm,
            check_guess=lambda wid, g: answers.get(wid) == g,
        )
        plays.append(
            {
                "persona": res.persona,
                "attempts": [{"word": a.word, "guess": a.guess} for a in res.attempts],
                "gave_up": res.gave_up,
                "words_solved": res.words_solved,
            }
        )

    replayed = dict(sample)
    replayed["plays"] = plays
    checker = load_assignment_checker()
    assert checker is not None
    call_assignment_check(checker, replayed)
