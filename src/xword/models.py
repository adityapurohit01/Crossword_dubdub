"""Pydantic v2 data contracts for news, puzzles, traces, and creator state."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from xword.rules import ANSWER_PATTERN, GRID_SIZE

Topic = Literal["sports", "entertainment", "current_affairs"]
Direction = Literal["across", "down"]


class Article(BaseModel):
    """Single cleaned news article in a DayCorpus."""

    id: str
    topic: Topic
    title: str
    url: str
    published_date: str  # YYYY-MM-DD in IST
    body: str

    @field_validator("url")
    @classmethod
    def _url_must_be_http(cls, v: str) -> str:
        if not v.startswith(("http://", "https://")):
            raise ValueError(f"Article url must start with http(s)://, got: {v!r}")
        return v


class CorpusManifestEntry(BaseModel):
    """Committed lightweight metadata for an article (no raw body)."""

    id: str
    topic: Topic
    title: str
    url: str
    published_date: str
    body_sha256: str


class CorpusManifest(BaseModel):
    """Committed daily news manifest with editorial drop counts."""

    news_date: str
    source: str
    articles: list[CorpusManifestEntry]
    dropped_counts: dict[str, int] = Field(default_factory=dict)
    manifest_sha256: str = ""


class DayCorpus(BaseModel):
    """Full day's news corpus stored in gitignored data/corpora/{date}.json."""

    news_date: str
    source: str
    articles: list[Article]
    dropped_counts: dict[str, int] = Field(default_factory=dict)


class Candidate(BaseModel):
    """Validated crossword answer candidate with tiered clues."""

    answer: str
    article_id: str
    topic: Topic
    evidence_span: str
    clues: dict[int, str] = Field(default_factory=dict)  # {1: ..., 2: ..., 3: ...}
    verifier_score: float = 0.0

    @field_validator("answer")
    @classmethod
    def _valid_answer(cls, v: str) -> str:
        if not ANSWER_PATTERN.match(v):
            raise ValueError(f"Answer must match ^[A-Z]{{3,9}}$, got: {v!r}")
        return v


class PublicEntry(BaseModel):
    """Clue entry visible to the Player (never contains answers, topics, or URLs)."""

    id: str  # e.g. "1A", "2D"
    direction: Direction
    row: int = Field(ge=1, le=GRID_SIZE)
    col: int = Field(ge=1, le=GRID_SIZE)
    length: int = Field(ge=3, le=9)
    clue: str


class PublicPuzzle(BaseModel):
    """Zero-leakage puzzle view passed to the Player."""

    puzzle_id: str
    mask: list[str]
    entries: list[PublicEntry]


class CandidateGuess(BaseModel):
    """Single candidate guess with confidence from the Player LLM."""

    guess: str
    confidence: float = Field(ge=0.0, le=1.0)


class AttemptTrace(BaseModel):
    """Single word-attempt observation logged by the Player harness."""

    word: str  # Canonical entry ID, e.g. "1A"
    guess: str
    correct: bool
    pattern_before: str
    candidates: list[CandidateGuess] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    turn: int = Field(ge=1)


class PersonaPlayResult(BaseModel):
    """Complete trace and score for one persona playing a puzzle."""

    persona: str
    words_solved: int = Field(ge=0, le=8)
    gave_up: bool
    final_streak: int = Field(ge=0)
    attempts: list[AttemptTrace] = Field(default_factory=list)


class PlaybookEvidence(BaseModel):
    """Citation linking a playbook bullet to an observed round/word/persona."""

    round: int = Field(ge=1)
    word: str
    persona: str


class PlaybookBullet(BaseModel):
    """Itemized ACE clue-writing rule."""

    id: str
    rule: str = Field(max_length=200)
    evidence: list[PlaybookEvidence] = Field(min_length=1)
    helpful: int = Field(default=0, ge=0)
    harmful: int = Field(default=0, ge=0)


class PlaybookDeltaOp(BaseModel):
    """Structured JSON delta op produced by the ACE reflector."""

    op: Literal["add", "update", "remove"]
    id: str
    rule: str | None = None
    evidence: list[PlaybookEvidence] = Field(default_factory=list)


class SurrogateObservation(BaseModel):
    """Single attempted word observation used to refit the Bayesian surrogate."""

    round_num: int
    persona: str
    word_id: str
    features: list[float]
    solved: int = Field(ge=0, le=1)


class CreatorState(BaseModel):
    """Persisted state of the Creator across rounds."""

    version: int = 0
    feature_names: list[str] = Field(default_factory=list)
    weight_mean: list[float] = Field(default_factory=list)
    weight_cov: list[list[float]] = Field(default_factory=list)
    observations: list[SurrogateObservation] = Field(default_factory=list)
    playbook: list[PlaybookBullet] = Field(default_factory=list)
