"""Player LLM call and top-5 candidate response parsing."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from xword.llm import LLMClient
from xword.models import CandidateGuess, DayCorpus, PublicPuzzle
from xword.player.prompt import (
    build_player_system_prompt,
    build_player_turn_prompt,
    build_reading_set,
)
from xword.rules import PERSONAS


class ClueCandidateList(BaseModel):
    """Candidate guesses for a single crossword clue."""

    id: str
    candidates: list[CandidateGuess] = Field(default_factory=list, max_length=5)


class PlayerTurnResponse(BaseModel):
    """Structured response returned by the frozen Player LLM."""

    clues: list[ClueCandidateList] = Field(default_factory=list)


def normalize_guess(raw: str) -> str:
    """Uppercase and strip non-A-Z characters without trusting LLM formatting."""
    return re.sub(r"[^A-Z]", "", raw.upper())


def query_player_candidates(
    *,
    llm: LLMClient,
    puzzle: PublicPuzzle,
    corpus: DayCorpus,
    persona_key: str,
    patterns: dict[str, str],
    eligible_ids: list[str],
    turn_num: int,
    reading_set: str | None = None,
) -> dict[str, list[CandidateGuess]]:
    """Query the Player LLM once for all eligible unsolved clues."""
    persona = PERSONAS[persona_key]
    sys_prompt = build_player_system_prompt(persona)
    rset = reading_set if reading_set is not None else build_reading_set(corpus, persona)
    user_prompt = build_player_turn_prompt(
        puzzle=puzzle,
        reading_set=rset,
        patterns=patterns,
        eligible_ids=eligible_ids,
    )

    resp = llm.generate_structured(
        role="player",
        system_instruction=sys_prompt,
        prompt=user_prompt,
        response_model=PlayerTurnResponse,
        task_tag=f"player:{puzzle.puzzle_id}:{persona_key}:t{turn_num}",
    )

    parsed: dict[str, list[CandidateGuess]] = {eid: [] for eid in eligible_ids}
    eligible_set = set(eligible_ids)
    for item in resp.clues:
        if item.id not in eligible_set:
            continue
        seen_guesses: set[str] = set()
        cleaned: list[CandidateGuess] = []
        for cand in item.candidates[:5]:
            norm = normalize_guess(cand.guess)
            if not norm or norm in seen_guesses:
                continue
            seen_guesses.add(norm)
            conf = max(0.0, min(1.0, float(cand.confidence)))
            cleaned.append(CandidateGuess(guess=norm, confidence=conf))
        cleaned.sort(key=lambda c: c.confidence, reverse=True)
        parsed[item.id] = cleaned
    return parsed
