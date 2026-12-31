"""ACE JSON-delta playbook reflector with anti-overfitting entity guard."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from xword.creator.features import strip_accents
from xword.llm import LLMClient
from xword.models import (
    DayCorpus,
    PersonaPlayResult,
    PlaybookBullet,
    PlaybookDeltaOp,
    PublicEntry,
)
from xword.rules import TARGET_SOLVE_BAND


class ReflectorDeltaResponse(BaseModel):
    """Strict JSON delta operations returned by the ACE reflector."""

    ops: list[PlaybookDeltaOp] = Field(default_factory=list)


_REFLECT_SYSTEM = (
    "You are maintaining an incremental crossword clue-writing playbook (ACE delta ops). "
    "Analyze the round's clues, tiers, features, pre-play predictions, and actual player "
    "guess traces. Emit ONLY small, generalizable JSON delta ops ('add', 'update', 'remove') "
    "that help future puzzles land all three personas in 5-6 solved words. "
    "NEVER include specific puzzle answers, article titles, or proper-noun entity names in rules. "
    "Keep each rule under 200 characters. In `evidence`, set `word` to the canonical grid ID "
    "(e.g. '1A', '3D') and `persona` to one of 'sports_fan', 'entertainment_fan', 'current_affairs_fan'."
)


def extract_proper_noun_entities(corpus: DayCorpus) -> set[str]:
    """Collect capitalized multi-letter proper-noun tokens from headlines/bodies to prevent overfitting."""
    entities: set[str] = set()
    common_sentence_starters = {
        "the", "this", "that", "these", "those", "after", "before", "amid", "over",
        "under", "with", "from", "into", "while", "when", "where", "during", "across",
        "against", "between", "through", "following", "according", "officials", "critics",
        "analysts", "players", "fans", "producers", "directors", "ministers", "police",
        "both", "each", "many", "most", "some", "more", "first", "second", "third",
        "new", "old", "high", "low", "full", "local", "state", "national", "global",
    }
    for art in corpus.articles:
        for text in (art.title, art.body[:1200]):
            # Find capitalized words mid-sentence (not at start of title/sentence) or all-caps acronyms
            for match in re.finditer(r"(?<=[a-z,;:]\s)\b([A-Z][a-z]{2,}|[A-Z]{3,})\b", text):
                tok = strip_accents(match.group(1)).lower()
                if tok not in common_sentence_starters and len(tok) >= 4:
                    entities.add(tok)
    return entities


def rule_leaks_specific_entity(
    rule: str,
    seen_answers: set[str],
    forbidden_entities: set[str],
) -> str | None:
    """Return offending token if rule contains a round answer or article-specific entity."""
    tokens = set(re.findall(r"[a-z]{3,}", strip_accents(rule).lower()))
    for ans in seen_answers:
        ans_low = strip_accents(ans).lower()
        if ans_low in tokens or ans_low in re.sub(r"[^a-z]", "", rule.lower()):
            return ans
    overlap = tokens & forbidden_entities
    if overlap:
        return sorted(overlap)[0]
    return None


def update_helpful_harmful_counts(
    playbook: list[PlaybookBullet],
    traces: list[PersonaPlayResult],
) -> list[PlaybookBullet]:
    """Update helpful/harmful tallies based on whether personas landed in [5, 6]."""
    low, high = TARGET_SOLVE_BAND
    in_band_count = sum(1 for tr in traces if low <= tr.words_solved <= high)
    mostly_good = in_band_count >= 2

    updated: list[PlaybookBullet] = []
    for bullet in playbook:
        if mostly_good:
            updated.append(bullet.model_copy(update={"helpful": bullet.helpful + 1}))
        else:
            updated.append(bullet.model_copy(update={"harmful": bullet.harmful + 1}))
    return updated


def apply_playbook_ops(
    *,
    playbook: list[PlaybookBullet],
    ops: list[PlaybookDeltaOp],
    valid_words: set[str],
    valid_personas: set[str],
    current_round: int,
    seen_answers: set[str],
    forbidden_entities: set[str],
    max_bullets: int = 12,
    max_chars: int = 200,
) -> tuple[list[PlaybookBullet], list[dict[str, str]]]:
    """Validate and apply ACE delta operations deterministically."""
    by_id: dict[str, PlaybookBullet] = {b.id: b for b in playbook}
    order: list[str] = [b.id for b in playbook]
    applied_diff: list[dict[str, str]] = []

    for op in ops:
        if op.op == "remove":
            if op.id in by_id:
                del by_id[op.id]
                order = [bid for bid in order if bid != op.id]
                applied_diff.append({"op": "remove", "id": op.id, "status": "applied"})
            else:
                applied_diff.append({"op": "remove", "id": op.id, "status": "skipped_missing"})
            continue

        if not op.rule:
            applied_diff.append({"op": op.op, "id": op.id, "status": "rejected_empty_rule"})
            continue
        clean_rule = " ".join(op.rule.strip().split())
        if len(clean_rule) >= max_chars:
            applied_diff.append({"op": op.op, "id": op.id, "status": "rejected_too_long"})
            continue

        valid_ev = [
            ev
            for ev in op.evidence
            if 1 <= ev.round <= current_round
            and ev.word in valid_words
            and ev.persona in valid_personas
        ]
        if not valid_ev:
            applied_diff.append({"op": op.op, "id": op.id, "status": "rejected_invalid_evidence"})
            continue

        leak = rule_leaks_specific_entity(clean_rule, seen_answers, forbidden_entities)
        if leak is not None:
            applied_diff.append(
                {"op": op.op, "id": op.id, "status": f"rejected_entity_leak:{leak}"}
            )
            continue

        if op.op == "add":
            if op.id in by_id:
                applied_diff.append({"op": "add", "id": op.id, "status": "rejected_duplicate_id"})
                continue
            if len(by_id) >= max_bullets:
                applied_diff.append({"op": "add", "id": op.id, "status": "rejected_max_bullets"})
                continue
            by_id[op.id] = PlaybookBullet(
                id=op.id, rule=clean_rule, evidence=valid_ev, helpful=0, harmful=0
            )
            order.append(op.id)
            applied_diff.append({"op": "add", "id": op.id, "rule": clean_rule, "status": "applied"})
        elif op.op == "update":
            if op.id not in by_id:
                applied_diff.append({"op": "update", "id": op.id, "status": "rejected_missing"})
                continue
            prev = by_id[op.id]
            by_id[op.id] = PlaybookBullet(
                id=op.id,
                rule=clean_rule,
                evidence=prev.evidence + valid_ev,
                helpful=prev.helpful,
                harmful=prev.harmful,
            )
            applied_diff.append({"op": "update", "id": op.id, "rule": clean_rule, "status": "applied"})

    return [by_id[bid] for bid in order if bid in by_id], applied_diff


def reflect_on_round(
    *,
    round_num: int,
    entries: list[PublicEntry],
    answers: dict[str, str],
    tiers: dict[str, int],
    traces: list[PersonaPlayResult],
    predictions_summary: str,
    current_playbook: list[PlaybookBullet],
    seen_answers: set[str],
    corpus: DayCorpus,
    llm: LLMClient,
    max_bullets: int = 12,
    max_chars: int = 200,
) -> tuple[list[PlaybookBullet], list[dict[str, str]]]:
    """Run ACE reflector LLM on round traces and apply validated delta ops."""
    updated_counts = update_helpful_harmful_counts(current_playbook, traces)

    clue_lines = [
        f"- {e.id} | ans={answers[e.id]} | tier={tiers[e.id]} | len={e.length} | clue={e.clue}"
        for e in entries
    ]
    trace_lines: list[str] = []
    for tr in traces:
        att_str = ", ".join(
            f"{a.word}:{a.guess or '<EMPTY>'}({'OK' if a.correct else 'X'}@{a.confidence:.2f})"
            for a in tr.attempts
        )
        trace_lines.append(
            f"- {tr.persona}: solved={tr.words_solved}/8 gave_up={tr.gave_up} "
            f"streak={tr.final_streak} | attempts=[{att_str}]"
        )
    pb_lines = [
        f"- {b.id} (helpful={b.helpful}, harmful={b.harmful}): {b.rule}"
        for b in updated_counts
    ] or ["(empty)"]

    prompt = (
        f"ROUND {round_num} SUMMARY\n"
        f"PRE-PLAY PREDICTIONS: {predictions_summary}\n\n"
        f"PUZZLE CLUES:\n" + "\n".join(clue_lines) + "\n\n"
        f"PLAYER TRACES:\n" + "\n".join(trace_lines) + "\n\n"
        f"CURRENT PLAYBOOK ({len(updated_counts)}/{max_bullets} bullets):\n" + "\n".join(pb_lines) + "\n\n"
        "Emit JSON delta ops (`add`, `update`, `remove`) only if warranted."
    )
    resp = llm.generate_structured(
        role="creator",
        system_instruction=_REFLECT_SYSTEM,
        prompt=prompt,
        response_model=ReflectorDeltaResponse,
        task_tag=f"creator:reflect:round-{round_num}",
    )

    valid_words = {e.id for e in entries}
    answer_to_id = {ans.upper(): eid for eid, ans in answers.items()}
    valid_personas = {tr.persona for tr in traces}
    forbidden_entities = extract_proper_noun_entities(corpus)

    # Normalize LLM evidence citations if the model cited the answer string instead of grid ID
    normalized_ops: list[PlaybookDeltaOp] = []
    for op in resp.ops:
        norm_ev = []
        for ev in op.evidence:
            w_key = ev.word.strip().upper()
            mapped_w = w_key if w_key in valid_words else answer_to_id.get(w_key, ev.word)
            p_key = ev.persona.strip().lower().replace(" ", "_")
            norm_ev.append(ev.model_copy(update={"word": mapped_w, "persona": p_key}))
        normalized_ops.append(op.model_copy(update={"evidence": norm_ev}))

    return apply_playbook_ops(
        playbook=updated_counts,
        ops=normalized_ops,
        valid_words=valid_words,
        valid_personas=valid_personas,
        current_round=round_num,
        seen_answers=seen_answers | set(answers.values()),
        forbidden_entities=forbidden_entities,
        max_bullets=max_bullets,
        max_chars=max_chars,
    )
