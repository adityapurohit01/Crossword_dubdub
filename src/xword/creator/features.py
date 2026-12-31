"""Deterministic per-(persona, word, revealed_fraction) feature extractor."""

from __future__ import annotations

import re
import unicodedata
from typing import Final

import numpy as np
from wordfreq import zipf_frequency

from xword.models import Article, Candidate, DayCorpus
from xword.rules import PERSONAS

FEATURE_NAMES: Final[tuple[str, ...]] = (
    "bias",
    "own_topic",
    "answer_in_reading_set",
    "answer_in_any_headline",
    "tier2",
    "tier3",
    "commonness",
    "length_scaled",
    "revealed_fraction",
    "clue_headline_overlap",
)

REVEALED_FRACTION_IDX: Final[int] = FEATURE_NAMES.index("revealed_fraction")


def strip_accents(text: str) -> str:
    """Normalize unicode accents to ASCII equivalents."""
    nkfd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nkfd if not unicodedata.combining(ch))


def tokenize_alpha(text: str) -> set[str]:
    """Extract lowercase alphabetic tokens (>= 2 chars) for Jaccard overlap."""
    clean = strip_accents(text).lower()
    return {tok for tok in re.findall(r"[a-z]{2,}", clean)}


def text_contains_answer(text: str, answer: str, *, prenormalized_clean_lower: str | None = None) -> bool:
    """Check whether uppercase A-Z answer occurs as a word/phrase in text."""
    ans_lower = answer.lower()
    clean = prenormalized_clean_lower if prenormalized_clean_lower is not None else strip_accents(text).lower()
    # 1. Word-boundary match after turning punctuation/hyphens into spaces
    spaced = re.sub(r"[^a-z0-9]+", " ", clean)
    if re.search(rf"(?<![a-z]){re.escape(ans_lower)}(?![a-z])", spaced):
        return True
    # 2. Match hyphen/apostrophe-collapsed words (e.g. "New Delhi" -> "NEWDELHI", "Al-Caraz")
    tokens = re.findall(r"[a-z0-9]+", clean)
    for width in (2, 3):
        for i in range(len(tokens) - width + 1):
            if "".join(tokens[i : i + width]) == ans_lower:
                return True
    return False


def build_persona_reading_texts(corpus: DayCorpus) -> dict[str, str]:
    """Precompute each persona's allowed reading text from public persona rules."""
    texts: dict[str, str] = {}
    for p_key, spec in PERSONAS.items():
        full_topics = set(spec.full_topics)
        chunks: list[str] = []
        for art in corpus.articles:
            chunks.append(art.title)
            if art.topic in full_topics:
                chunks.append(art.body)
        texts[p_key] = "\n".join(chunks)
    return texts


def compute_word_features(
    *,
    candidate: Candidate,
    tier: int,
    clue: str,
    persona_key: str,
    corpus: DayCorpus,
    article_map: dict[str, Article] | None = None,
    persona_reading_texts: dict[str, str] | None = None,
    all_headlines_text: str | None = None,
    revealed_fraction: float = 0.0,
) -> np.ndarray:
    """Compute the 10-element feature vector for (persona, word, revealed_fraction)."""
    if tier not in (1, 2, 3):
        raise ValueError(f"Clue tier must be 1, 2, or 3; got {tier!r}")
    if persona_key not in PERSONAS:
        raise ValueError(f"Unknown persona: {persona_key!r}")

    art_map = article_map or {a.id: a for a in corpus.articles}
    article = art_map[candidate.article_id]
    reading_texts = persona_reading_texts or build_persona_reading_texts(corpus)
    headlines_text = (
        all_headlines_text
        if all_headlines_text is not None
        else "\n".join(a.title for a in corpus.articles)
    )

    spec = PERSONAS[persona_key]
    own_topic = 1.0 if candidate.topic in spec.full_topics else 0.0
    in_reading = 1.0 if text_contains_answer(reading_texts[persona_key], candidate.answer) else 0.0
    in_headline = 1.0 if text_contains_answer(headlines_text, candidate.answer) else 0.0
    tier2 = 1.0 if tier == 2 else 0.0
    tier3 = 1.0 if tier == 3 else 0.0
    commonness = float(zipf_frequency(candidate.answer.lower(), "en")) / 8.0
    length_scaled = (len(candidate.answer) - 6.0) / 3.0

    clue_toks = tokenize_alpha(clue)
    head_toks = tokenize_alpha(article.title)
    if clue_toks and head_toks:
        overlap = len(clue_toks & head_toks) / len(clue_toks | head_toks)
    else:
        overlap = 0.0

    return np.array(
        [
            1.0,
            own_topic,
            in_reading,
            in_headline,
            tier2,
            tier3,
            commonness,
            length_scaled,
            float(revealed_fraction),
            float(overlap),
        ],
        dtype=np.float64,
    )
