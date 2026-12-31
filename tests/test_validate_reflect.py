"""Tests for Creator extraction/validation gates and ACE playbook delta guardrails."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

from xword.config import load_config
from xword.creator.extract import ClueDraftResponse, DraftedClueItem, RawExtractedItem, TopicExtractionResponse, extract_and_draft_candidates
from xword.creator.reflect import (
    apply_playbook_ops,
    extract_proper_noun_entities,
)
from xword.creator.validate import (
    ClueFairnessScore,
    FairnessVerificationResponse,
    deterministic_validate_candidate,
    has_stem_overlap,
    validate_candidates,
)
from xword.llm import LLMClient
from xword.models import (
    Article,
    Candidate,
    DayCorpus,
    PlaybookDeltaOp,
    PlaybookEvidence,
)
from xword.news.sources import MockNewsSource


def _mock_article() -> Article:
    return Article(
        id="art1",
        topic="sports",
        title="India Clinch Dramatic Test Victory Against Australia in Adelaide",
        url="https://example.com/adelaide-test",
        published_date="2026-12-31",
        body=(
            "Cricket fans celebrated at the Adelaide Oval after pacer Jasprit Bumrah delivered "
            "a blistering late spell to seal a memorable five-wicket victory. Officials confirmed "
            "that the squad will travel to Brisbane for twilight conditioning sessions."
        ),
    )


def test_deterministic_validation_catches_leakage_stem_and_bad_evidence() -> None:
    art = _mock_article()
    assert has_stem_overlap("CRICKET", "Veteran cricketer stars in Adelaide")
    assert not has_stem_overlap("BUMRAH", "Pace spearhead seals Adelaide triumph")

    bad_clue_leak = Candidate(
        answer="BUMRAH",
        article_id="art1",
        topic="sports",
        evidence_span="pacer Jasprit Bumrah delivered a blistering late spell",
        clues={
            1: "Jasprit B.u.m.r.a.h leads bowling attack",  # leaks answer across punctuation
            2: "Pace spearhead who sealed Adelaide win",
        },
    )
    res = deterministic_validate_candidate(bad_clue_leak, art)
    assert res is not None
    assert 1 not in res.clues
    assert 2 in res.clues

    bad_evidence = Candidate(
        answer="BUMRAH",
        article_id="art1",
        topic="sports",
        evidence_span="fabricated quote not in article body",
        clues={1: "Pace spearhead who sealed Adelaide win"},
    )
    assert deterministic_validate_candidate(bad_evidence, art) is None


def test_extract_and_fairness_verifier_pipeline(tmp_path: Path) -> None:
    cfg = load_config(Path("config.yaml"))
    cfg.run.cache_dir = tmp_path / "cache"
    cfg.llm.mode = "mock"
    src = MockNewsSource()
    arts = []
    for t in ("sports", "entertainment", "current_affairs"):
        arts.extend(src.fetch_topic("2026-12-31", t)[:2])  # type: ignore[arg-type]
    corpus = DayCorpus(news_date="2026-12-31", source="mock", articles=arts)

    anchors = {
        arts[0].id: ("BUMRAH", "pacer Jasprit Bumrah delivered a blistering late spell", "Indian pace star in Adelaide", "Fast bowler leading tourists", "Traveler heading for Brisbane camp"),
        arts[1].id: ("SAKA", "winger Bukayo Saka curled home a decisive second-half strike", "Arsenal winger at the Emirates", "North London wide attacker", "Squad wore emerald training bibs"),
        arts[2].id: ("RAJAMOULI", "filmmaker SS Rajamouli drew thunderous applause in Hyderabad", "Epic drama teaser director", "Director of four-continent adventure", "Built harbor with volcanic plaster"),
        arts[3].id: ("RAHMAN", "composer AR Rahman released a new seven-movement orchestral album", "Oscar composer's folk symphony", "Maestro mixing ragas and ensembles", "Mastered on Swiss analog console"),
        arts[4].id: ("INFLATION", "cautious vigilance over seasonal food inflation pressures", "Price surge watched by central bank", "Monetary committee's seasonal concern", "Discussed in Mint Road boardroom"),
        arts[5].id: ("PRIVACY", "debate on an updated digital privacy framework", "Parliament's citizen data bill", "Proposed consent and audit rules", "Drafts carried saffron bookmarks"),
    }

    def handler(task_tag: str, prompt: str, model_cls: type[BaseModel]) -> BaseModel:
        if task_tag.startswith("creator:extract:"):
            topic = task_tag.split(":")[-1]
            items = []
            for a in arts:
                if a.topic == topic and a.id in anchors:
                    ans, ev, *_ = anchors[a.id]
                    items.append(RawExtractedItem(article_id=a.id, answer=ans, evidence_span=ev))
            return TopicExtractionResponse(items=items)
        if task_tag.startswith("creator:clues:"):
            topic = task_tag.split(":")[-1]
            clues = []
            for a in arts:
                if a.topic == topic and a.id in anchors:
                    ans, _ev, t1, t2, t3 = anchors[a.id]
                    clues.append(DraftedClueItem(article_id=a.id, answer=ans, tier1=t1, tier2=t2, tier3=t3))
            return ClueDraftResponse(clues=clues)
        if task_tag.startswith("creator:verify:"):
            judgments = []
            for aid, (ans, *_rest) in anchors.items():
                score = 3.0 if ans == "SAKA" else 4.5  # Drop SAKA (< 4.0)
                judgments.append(ClueFairnessScore(article_id=aid, answer=ans, score=score))
            return FairnessVerificationResponse(judgments=judgments)
        raise AssertionError(f"Unexpected task_tag: {task_tag}")

    llm = LLMClient(cfg, mock_handler=handler)
    drafted = extract_and_draft_candidates(corpus=corpus, llm=llm, playbook=[])
    assert len(drafted) == 6
    verified = validate_candidates(candidates=drafted, corpus=corpus, llm=llm, min_verifier_score=4.0)
    assert len(verified) == 5
    assert all(c.answer != "SAKA" for c in verified)


def test_ace_playbook_guards_and_entity_rejection() -> None:
    src = MockNewsSource()
    corpus = DayCorpus(
        news_date="2026-12-31",
        source="mock",
        articles=src.fetch_topic("2026-12-31", "sports")[:2],
    )
    entities = extract_proper_noun_entities(corpus)
    assert "bumrah" in entities or "adelaide" in entities

    ops = [
        PlaybookDeltaOp(
            op="add",
            id="r1",
            rule="Prefer Tier 2 paraphrases when the headline topic is outside the persona's specialty.",
            evidence=[PlaybookEvidence(round=1, word="1A", persona="sports_fan")],
        ),
        PlaybookDeltaOp(
            op="add",
            id="r_leak_ans",
            rule="Always avoid clues about BUMRAH in round two.",
            evidence=[PlaybookEvidence(round=1, word="1A", persona="sports_fan")],
        ),
        PlaybookDeltaOp(
            op="add",
            id="r_leak_entity",
            rule="Avoid Adelaide venues in future sports clues.",
            evidence=[PlaybookEvidence(round=1, word="1A", persona="sports_fan")],
        ),
        PlaybookDeltaOp(
            op="add",
            id="r_bad_ev",
            rule="Use crisp active verbs in Tier 1 clues.",
            evidence=[PlaybookEvidence(round=1, word="99Z", persona="sports_fan")],
        ),
        PlaybookDeltaOp(
            op="add",
            id="r_too_long",
            rule="x" * 205,
            evidence=[PlaybookEvidence(round=1, word="1A", persona="sports_fan")],
        ),
    ]

    pb, diff = apply_playbook_ops(
        playbook=[],
        ops=ops,
        valid_words={"1A", "2D"},
        valid_personas={"sports_fan", "entertainment_fan"},
        current_round=1,
        seen_answers={"BUMRAH"},
        forbidden_entities=entities,
        max_bullets=12,
        max_chars=200,
    )
    assert len(pb) == 1
    assert pb[0].id == "r1"
    statuses = {d["id"]: d["status"] for d in diff}
    assert statuses["r1"] == "applied"
    assert statuses["r_leak_ans"].startswith("rejected_entity_leak")
    assert statuses["r_leak_entity"].startswith("rejected_entity_leak")
    assert statuses["r_bad_ev"] == "rejected_invalid_evidence"
    assert statuses["r_too_long"] == "rejected_too_long"


def test_reflect_normalizes_answer_word_evidence_to_grid_id(tmp_path: Path) -> None:
    """reflect_on_round maps answer-word citations (e.g. BUMRAH) to canonical grid IDs (1A)."""
    from xword.creator.reflect import ReflectorDeltaResponse, reflect_on_round
    from xword.models import AttemptTrace, PersonaPlayResult, PublicEntry

    cfg = load_config(Path("config.yaml"))
    cfg.run.cache_dir = tmp_path / "cache"
    cfg.llm.mode = "mock"
    src = MockNewsSource()
    corpus = DayCorpus(
        news_date="2026-12-31",
        source="mock",
        articles=src.fetch_topic("2026-12-31", "sports")[:2],
    )

    def handler(task_tag: str, prompt: str, model_cls: type[BaseModel]) -> BaseModel:
        return ReflectorDeltaResponse(
            ops=[
                PlaybookDeltaOp(
                    op="add",
                    id="cross_topic_paraphrase",
                    rule="Favor crisp paraphrase clues when an answer sits outside a persona's specialty.",
                    evidence=[PlaybookEvidence(round=1, word="BUMRAH", persona="Sports fan")],
                )
            ]
        )

    llm = LLMClient(cfg, mock_handler=handler)
    entries = [
        PublicEntry(id="1A", direction="across", row=1, col=1, length=6, clue="Pace ace"),
    ]
    traces = [
        PersonaPlayResult(
            persona="sports_fan",
            words_solved=1,
            gave_up=False,
            final_streak=0,
            attempts=[
                AttemptTrace(
                    word="1A",
                    guess="BUMRAH",
                    correct=True,
                    pattern_before="______",
                    confidence=0.9,
                    turn=1,
                )
            ],
        )
    ]
    pb, diff = reflect_on_round(
        round_num=1,
        entries=entries,
        answers={"1A": "BUMRAH"},
        tiers={"1A": 2},
        traces=traces,
        predictions_summary="sports_fan: E=5.5",
        current_playbook=[],
        seen_answers=set(),
        corpus=corpus,
        llm=llm,
    )
    assert len(pb) == 1
    assert pb[0].evidence[0].word == "1A"
    assert pb[0].evidence[0].persona == "sports_fan"
    assert diff[0]["status"] == "applied"
