"""Deterministic validation gate and single-call batched fairness verifier."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from xword.creator.features import strip_accents, text_contains_answer, tokenize_alpha
from xword.llm import LLMClient
from xword.models import Article, Candidate, DayCorpus
from xword.rules import ANSWER_PATTERN, clue_contains_answer


class ClueFairnessScore(BaseModel):
    """Fairness judgment for one candidate's clue set."""

    article_id: str
    answer: str
    score: float = Field(ge=1.0, le=5.0)
    reason: str = ""


class FairnessVerificationResponse(BaseModel):
    """Batched 1-call-per-day fairness verification output."""

    judgments: list[ClueFairnessScore] = Field(default_factory=list)


_VERIFIER_SYSTEM = (
    "You are an impartial crossword editor auditing clue fairness. "
    "Score each candidate from 1 to 5 on factual support from the provided article snippet, "
    "unambiguity, and playability/wit. Do NOT guess whether a reader persona will know it—"
    "judge factual fairness and clue quality only. Score < 4 if vague, unsupported, or clunky."
)


def _norm_ws(text: str) -> str:
    return " ".join(strip_accents(text).lower().split())


def has_stem_overlap(answer: str, clue: str) -> bool:
    """Detect morphological root/stem leakage (e.g. CRICKETER vs CRICKET)."""
    ans_low = strip_accents(answer).lower()
    if len(ans_low) < 5:
        return False
    stem_len = max(4, len(ans_low) - 2)
    ans_prefix = ans_low[:stem_len]
    for tok in tokenize_alpha(clue):
        if len(tok) >= stem_len and (tok.startswith(ans_prefix) or ans_low.startswith(tok[:stem_len])):
            return True
    return False


def deterministic_validate_candidate(
    candidate: Candidate,
    article: Article,
    *,
    max_clue_chars: int = 80,
) -> Candidate | None:
    """Enforce exact word occurrence, evidence span, clue length, and leakage rules."""
    if not ANSWER_PATTERN.match(candidate.answer):
        return None
    if re.search(r"\d", candidate.answer):
        return None
    if not text_contains_answer(f"{article.title}\n{article.body}", candidate.answer):
        return None

    ev_norm = _norm_ws(candidate.evidence_span)
    body_norm = _norm_ws(f"{article.title} {article.body}")
    if not ev_norm or ev_norm not in body_norm:
        return None

    valid_clues: dict[int, str] = {}
    for tier, clue in candidate.clues.items():
        if tier not in (1, 2, 3):
            continue
        clean_clue = " ".join(clue.strip().split())
        if not clean_clue or len(clean_clue) > max_clue_chars:
            continue
        if clue_contains_answer(candidate.answer, clean_clue):
            continue
        if has_stem_overlap(candidate.answer, clean_clue):
            continue
        valid_clues[tier] = clean_clue

    if not valid_clues:
        return None

    return Candidate(
        answer=candidate.answer,
        article_id=candidate.article_id,
        topic=candidate.topic,
        evidence_span=candidate.evidence_span,
        clues=valid_clues,
        verifier_score=candidate.verifier_score,
    )


def validate_candidates(
    *,
    candidates: list[Candidate],
    corpus: DayCorpus,
    llm: LLMClient,
    min_verifier_score: float = 4.0,
    max_clue_chars: int = 80,
) -> list[Candidate]:
    """Run deterministic gate followed by 1 batched LLM fairness verification call."""
    article_map = {a.id: a for a in corpus.articles}

    det_passed: list[Candidate] = []
    for cand in candidates:
        art = article_map.get(cand.article_id)
        if art is None:
            continue
        validated = deterministic_validate_candidate(
            cand, art, max_clue_chars=max_clue_chars
        )
        if validated is not None:
            det_passed.append(validated)

    if not det_passed:
        return []

    blocks: list[str] = []
    for cand in det_passed:
        art = article_map[cand.article_id]
        clue_lines = " | ".join(f"T{t}: {c}" for t, c in sorted(cand.clues.items()))
        blocks.append(
            f"ID={cand.article_id} ANSWER={cand.answer}\n"
            f"HEADLINE: {art.title}\n"
            f"EVIDENCE: {cand.evidence_span}\n"
            f"CLUES: {clue_lines}"
        )

    prompt = (
        "Score each candidate's clues 1-5 on factual support, unambiguity, and fairness:\n\n"
        + "\n\n".join(blocks)
    )
    resp = llm.generate_structured(
        role="creator",
        system_instruction=_VERIFIER_SYSTEM,
        prompt=prompt,
        response_model=FairnessVerificationResponse,
        task_tag=f"creator:verify:{corpus.news_date}",
    )

    score_map = {(j.article_id, j.answer.upper()): float(j.score) for j in resp.judgments}
    verified: list[Candidate] = []
    for cand in det_passed:
        score = score_map.get((cand.article_id, cand.answer), 0.0)
        if score >= min_verifier_score:
            verified.append(cand.model_copy(update={"verifier_score": score}))

    return verified
