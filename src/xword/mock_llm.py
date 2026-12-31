"""Deterministic offline mock LLM handler for E2E dry runs and CI tests."""

from __future__ import annotations

import hashlib
import re
from typing import Type

from pydantic import BaseModel

from xword.creator.extract import (
    ClueDraftResponse,
    DraftedClueItem,
    RawExtractedItem,
    TopicExtractionResponse,
)
from xword.creator.reflect import ReflectorDeltaResponse
from xword.creator.validate import ClueFairnessScore, FairnessVerificationResponse
from xword.models import CandidateGuess, PlaybookDeltaOp, PlaybookEvidence
from xword.player.agent import ClueCandidateList, PlayerTurnResponse


def _mock_extract(prompt: str) -> TopicExtractionResponse:
    """Extract clean 4-9 letter capitalized/noun tokens verbatim from prompt articles."""
    items: list[RawExtractedItem] = []
    seen: set[str] = set()
    stop = {
        "ARTICLE", "TITLE", "BODY", "TOPIC", "INDIA", "INDIAN", "MATCH", "FIRST",
        "SECOND", "THIRD", "AFTER", "DURING", "BEFORE", "THEIR", "ABOUT", "WORLD",
        "LEAGUE", "OPEN", "CITY", "TOUR", "BILL", "COURT", "STATE", "CLEAN",
        "DISPATCH", "REGIONAL", "NATIONAL", "LOCAL", "COASTAL", "SEASONAL",
    }
    for block in prompt.split("\n\n---\n\n"):
        m_art = re.search(r"ARTICLE\s+([a-f0-9]+)\s+\|\s+TITLE:\s+(.+)", block)
        if not m_art:
            continue
        aid = m_art.group(1)
        title = m_art.group(2)
        body_part = block.split("BODY:", 1)[1] if "BODY:" in block else block
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body_part) if len(s.strip()) > 20]

        # Prefer distinct title/body alphabetic words 5-8 chars
        cand_words = re.findall(r"\b([A-Za-z]{5,8})\b", title + " " + body_part[:500])
        picked = 0
        for raw_w in cand_words:
            ans = raw_w.upper()
            if ans in stop or ans in seen or not (4 <= len(ans) <= 9):
                continue
            # Find sentence in body_part containing raw_w
            ev = ""
            for sent in sentences:
                if re.search(rf"\b{re.escape(raw_w)}\b", sent, re.IGNORECASE):
                    ev = sent[:180]
                    break
            if not ev:
                continue
            seen.add(ans)
            items.append(RawExtractedItem(article_id=aid, answer=ans, evidence_span=ev))
            picked += 1
            if picked >= 3:
                break
    return TopicExtractionResponse(items=items)


def _mock_clues(prompt: str) -> ClueDraftResponse:
    """Draft deterministic Tier 1/2/3 clues without leaking answers."""
    clues: list[DraftedClueItem] = []
    for block in prompt.split("\n\n---\n\n"):
        m = re.search(r"ID:\s*([a-f0-9]+)\s*\|\s*ANSWER:\s*([A-Z]+)", block)
        if not m:
            continue
        aid, ans = m.group(1), m.group(2)
        head_m = re.search(r"HEADLINE:\s*(.+)", block)
        headline = head_m.group(1).strip() if head_m else "Today's news story"
        # Strip answer & long prefix words from headline snippet
        safe_words = [
            w
            for w in re.findall(r"[A-Za-z]{3,}", headline)
            if ans.lower()[:4] not in w.lower() and w.lower() not in ans.lower()
        ]
        head_tag = " ".join(safe_words[:4]) or "Front-page dispatch"
        digest = hashlib.sha256(f"{aid}:{ans}".encode()).hexdigest()[:4]
        t1 = f"{head_tag} key figure ({len(ans)})"[:75]
        t2 = f"Headline subject in {safe_words[-1] if safe_words else 'daily'} report"[:75]
        t3 = f"Specific body detail ref {digest} ({len(ans)} letters)"[:75]
        clues.append(DraftedClueItem(article_id=aid, answer=ans, tier1=t1, tier2=t2, tier3=t3))
    return ClueDraftResponse(clues=clues)


def _mock_verify(prompt: str) -> FairnessVerificationResponse:
    judgments: list[ClueFairnessScore] = []
    for block in prompt.split("\n\n"):
        m = re.search(r"ID=([a-f0-9]+)\s+ANSWER=([A-Z]+)", block)
        if m:
            judgments.append(
                ClueFairnessScore(
                    article_id=m.group(1),
                    answer=m.group(2),
                    score=4.5,
                    reason="Supported by evidence.",
                )
            )
    return FairnessVerificationResponse(judgments=judgments)


def _mock_player(prompt: str) -> PlayerTurnResponse:
    """Realistic offline Player mock using ONLY the prompt's FULL ARTICLES / HEADLINES."""
    full_sec = ""
    head_sec = ""
    if "FULL ARTICLES:" in prompt and "HEADLINES:" in prompt:
        full_sec = prompt.split("FULL ARTICLES:", 1)[1].split("HEADLINES:", 1)[0]
        head_sec = prompt.split("HEADLINES:", 1)[1].split("GRID MASK", 1)[0]

    # Parse individual articles and headlines to match clue tokens against context
    full_articles = [blk.strip() for blk in re.split(r"\n\n\[\d+\]\s+", full_sec) if blk.strip()]
    head_lines = [ln.strip() for ln in head_sec.splitlines() if ln.strip() and not ln.strip().startswith("(none)")]

    clues_out: list[ClueCandidateList] = []
    for line in prompt.splitlines():
        if not line.startswith("- "):
            continue
        m = re.match(
            r"-\s+(\S+)\s+\([^,]+,\s+row\s+\d+,\s+col\s+\d+,\s+length\s+(\d+),\s+pattern:\s+([^)]+)\):\s+(.+)",
            line,
        )
        if not m:
            continue
        eid, length_str, pat_spaced, clue_txt = m.groups()
        length = int(length_str)
        pat = pat_spaced.replace(" ", "")
        pat_re = re.compile("^" + pat.replace("_", ".") + "$")
        clue_tokens = {t.lower() for t in re.findall(r"[A-Za-z]{4,}", clue_txt)}
        is_body_detail = "Specific body detail" in clue_txt

        scored: dict[str, float] = {}
        # Search FULL ARTICLES (high confidence when clue tokens overlap article)
        for art in full_articles:
            art_words = [w.upper() for w in re.findall(r"\b[A-Za-z]{3,9}\b", art)]
            art_toks = {w.lower() for w in art_words}
            overlap = len(clue_tokens & art_toks)
            if overlap == 0 and not is_body_detail:
                continue
            for w in art_words:
                if len(w) == length and pat_re.match(w):
                    conf = min(0.95, 0.55 + 0.12 * overlap) if not is_body_detail else 0.72
                    if conf > scored.get(w, 0.0):
                        scored[w] = conf

        # Search HEADLINES (only for non-body-detail clues, lower confidence)
        if not is_body_detail:
            for hl in head_lines:
                hl_words = [w.upper() for w in re.findall(r"\b[A-Za-z]{3,9}\b", hl)]
                hl_toks = {w.lower() for w in hl_words}
                overlap = len(clue_tokens & hl_toks)
                if overlap == 0:
                    continue
                for w in hl_words:
                    if len(w) == length and pat_re.match(w):
                        conf = min(0.75, 0.45 + 0.10 * overlap)
                        if conf > scored.get(w, 0.0):
                            scored[w] = conf

        ranked = sorted(scored.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
        cands = [CandidateGuess(guess=w, confidence=c) for w, c in ranked]
        clues_out.append(ClueCandidateList(id=eid, candidates=cands))

    return PlayerTurnResponse(clues=clues_out)


def _mock_reflect(task_tag: str, prompt: str) -> ReflectorDeltaResponse:
    m_round = re.search(r"round-(\d+)", task_tag)
    rnd = int(m_round.group(1)) if m_round else 1
    m_word = re.search(r"-\s+(\d+[AD])\s+\|", prompt)
    word_id = m_word.group(1) if m_word else "1A"
    if rnd == 1:
        return ReflectorDeltaResponse(
            ops=[
                PlaybookDeltaOp(
                    op="add",
                    id="tier_balance",
                    rule="Prefer paraphrase clues for cross-topic entries and oblique body clues for specialty entries.",
                    evidence=[PlaybookEvidence(round=rnd, word=word_id, persona="sports_fan")],
                )
            ]
        )
    return ReflectorDeltaResponse(ops=[])


def default_mock_handler(
    task_tag: str, prompt: str, response_model: Type[BaseModel]
) -> BaseModel:
    """Route mock LLM calls across creator and player tasks deterministically."""
    if task_tag.startswith("creator:extract:"):
        return _mock_extract(prompt)
    if task_tag.startswith("creator:clues:"):
        return _mock_clues(prompt)
    if task_tag.startswith("creator:verify:"):
        return _mock_verify(prompt)
    if task_tag.startswith("creator:reflect:"):
        return _mock_reflect(task_tag, prompt)
    if task_tag.startswith("player:"):
        return _mock_player(prompt)
    raise ValueError(f"No mock handler implemented for task_tag={task_tag!r}")
