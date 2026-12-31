"""Deterministic game rules, persona definitions, and invariant helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

GRID_SIZE: Final[int] = 9
WORDS_PER_PUZZLE: Final[int] = 8
MIN_WORD_LENGTH: Final[int] = 3
MAX_WORD_LENGTH: Final[int] = 9
TARGET_SOLVE_BAND: Final[tuple[int, int]] = (5, 6)

ANSWER_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[A-Z]{3,9}$")

TOPICS: Final[tuple[str, ...]] = ("sports", "entertainment", "current_affairs")

# Editorial safety filter keywords / categories (refined in M0 filter.py)
SENSITIVE_CATEGORIES: Final[tuple[str, ...]] = (
    "deaths",
    "violent_crime",
    "disasters",
    "sexual_offences",
    "suicide",
)


@dataclass(frozen=True)
class PersonaSpec:
    """Immutable specification for a crossword player persona."""

    key: str
    description: str
    full_topics: tuple[str, ...]
    miss_limit: int


PERSONAS: Final[dict[str, PersonaSpec]] = {
    "sports_fan": PersonaSpec(
        key="sports_fan",
        description="sports fan who follows cricket, football, and major sporting events",
        full_topics=("sports",),
        miss_limit=3,
    ),
    "entertainment_fan": PersonaSpec(
        key="entertainment_fan",
        description="entertainment fan who follows films, music, television, and celebrities",
        full_topics=("entertainment",),
        miss_limit=4,
    ),
    "current_affairs_fan": PersonaSpec(
        key="current_affairs_fan",
        description="current affairs reader who follows politics, business, and technology",
        full_topics=("current_affairs",),
        miss_limit=6,
    ),
}

MISS_LIMITS: Final[dict[str, int]] = {
    key: spec.miss_limit for key, spec in PERSONAS.items()
}


def normalize_letters_only(text: str) -> str:
    """Strip all non-a-z characters after lowercasing for leakage checks."""
    return re.sub(r"[^a-z]", "", text.lower())


def clue_contains_answer(answer: str, clue: str) -> bool:
    """Return True if the answer leaks inside the clue (ignoring punctuation/spaces)."""
    norm_answer = normalize_letters_only(answer)
    if not norm_answer:
        return False
    return norm_answer in normalize_letters_only(clue)


def assert_disjoint_dates(
    dev: list[str],
    eval_dates: list[str],
    train: list[str],
    final: list[str],
) -> None:
    """Verify dev, eval, train, and final date splits are strictly disjoint."""
    splits = {
        "dev": set(dev),
        "eval": set(eval_dates),
        "train": set(train),
        "final": set(final),
    }
    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = splits[names[i]] & splits[names[j]]
            if overlap:
                raise ValueError(
                    f"Date split overlap between {names[i]} and {names[j]}: {sorted(overlap)}"
                )
