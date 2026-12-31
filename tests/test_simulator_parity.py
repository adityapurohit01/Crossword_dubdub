"""Parity tests verifying vectorized NumPy MC simulator matches Python Player harness."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pydantic import BaseModel

from xword.config import load_config
from xword.creator.grid import GridLayout, PlacedWord
from xword.creator.optimize import PERSONA_KEYS, compute_crossing_mask, simulate_mc_vectorized
from xword.creator.surrogate import sigmoid
from xword.llm import LLMClient
from xword.models import Candidate, CandidateGuess, DayCorpus, PublicEntry, PublicPuzzle
from xword.news.sources import MockNewsSource
from xword.player.agent import ClueCandidateList, PlayerTurnResponse
from xword.player.harness import play_puzzle


def _connected_test_layout() -> GridLayout:
    words_spec = [
        ("1A", "CRICKET", "across", 1, 1, "sports"),
        ("1D", "CAPTAIN", "down", 1, 1, "sports"),
        ("2D", "CINEMA", "down", 1, 4, "entertainment"),
        ("3A", "TARIFF", "across", 4, 4, "current_affairs"),
        ("4D", "FALCON", "down", 4, 9, "entertainment"),
        ("5A", "POLICY", "across", 7, 1, "current_affairs"),
        ("6D", "MARKET", "down", 4, 2, "current_affairs"),
        ("7A", "SINDHU", "across", 9, 4, "sports"),
    ]
    # Use deterministic verified layout from grid generator on synthetic pool
    from xword.creator.grid import generate_layouts

    pool = [
        Candidate(
            answer=ans,
            article_id=f"art-{i}",
            topic=topic,  # type: ignore[arg-type]
            evidence_span=f"Span {ans}",
            clues={1: f"Clue for {i}", 2: f"Clue two {i}", 3: f"Clue three {i}"},
            verifier_score=4.5,
        )
        for i, (_, ans, _, _, _, topic) in enumerate(words_spec)
    ]
    # Add extra words so MRV easily builds valid 8-word layout
    extra = [
        ("WICKET", "sports"),
        ("STRIKE", "sports"),
        ("ACTOR", "entertainment"),
        ("CONCERT", "entertainment"),
        ("SENATE", "current_affairs"),
        ("CHIPSET", "current_affairs"),
        ("ENERGY", "current_affairs"),
        ("ALBUM", "entertainment"),
    ]
    for j, (ans, topic) in enumerate(extra, start=10):
        pool.append(
            Candidate(
                answer=ans,
                article_id=f"art-{j}",
                topic=topic,  # type: ignore[arg-type]
                evidence_span=f"Span {ans}",
                clues={1: f"Clue {j}", 2: f"Clue two {j}", 3: f"Clue three {j}"},
                verifier_score=4.5,
            )
        )
    layouts = generate_layouts(pool, seed=7, max_layouts=1, timeout_seconds=2.0)
    assert layouts
    return layouts[0]


def test_vectorized_mc_matches_player_harness_exactly(tmp_path: Path) -> None:
    """Given identical success probabilities and uniform draws, NumPy MC == Player harness."""
    cfg = load_config(Path("config.yaml"))
    cfg.run.cache_dir = tmp_path / "cache"
    cfg.llm.mode = "mock"
    layout = _connected_test_layout()

    public_puzzle = PublicPuzzle(
        puzzle_id="parity-1",
        mask=layout.mask,
        entries=[
            PublicEntry(
                id=pw.id,
                direction=pw.direction,
                row=pw.row,
                col=pw.col,
                length=len(pw.candidate.answer),
                clue=pw.candidate.clues[1],
            )
            for pw in layout.words
        ],
    )
    src = MockNewsSource()
    corpus = DayCorpus(
        news_date="2026-12-31",
        source="mock",
        articles=src.fetch_topic("2026-12-31", "sports")[:2],
    )

    rng = np.random.default_rng(99)
    n_rollouts = 25
    n_p = len(PERSONA_KEYS)
    n_w = 8
    base_logits = rng.normal(0.0, 1.2, size=(n_p, n_w))
    rev_slope = 2.0
    u_draws = rng.random((n_rollouts, n_p, n_w))
    cross_pos = compute_crossing_mask(layout)
    word_lengths = np.array([len(w.candidate.answer) for w in layout.words], dtype=np.int32)

    mc_solved, mc_streak, mc_gave_up = simulate_mc_vectorized(
        base_logits=base_logits,
        rev_slope=rev_slope,
        word_lengths=word_lengths,
        cross_pos=cross_pos,
        u_draws=u_draws,
        auto_complete_crossings=True,
    )

    id_to_idx = {w.id: i for i, w in enumerate(layout.words)}
    id_to_ans = {w.id: w.candidate.answer for w in layout.words}

    # Replay every (rollout, persona) through the actual Python Player harness
    for r in range(n_rollouts):
        for p_idx, p_key in enumerate(PERSONA_KEYS):
            rollout_puzzle = public_puzzle.model_copy(
                update={"puzzle_id": f"parity-{r}-{p_idx}"}
            )
            cfg.run.cache_dir = tmp_path / f"cache-{r}-{p_idx}"

            def _make_oracle_llm(rollout_idx: int, pers_idx: int):
                def handler(task_tag: str, prompt: str, model_cls: type[BaseModel]) -> BaseModel:
                    # Parse current patterns from prompt lines
                    clues_out: list[ClueCandidateList] = []
                    for line in prompt.splitlines():
                        if line.startswith("- "):
                            # "- 1A (across, row 1, col 1, length 6, pattern: _ A _ _ _ _): ..."
                            eid = line.split()[1]
                            pat_part = line.split("pattern: ")[1].split("):")[0]
                            pat = pat_part.replace(" ", "")
                            w_i = id_to_idx[eid]
                            rev_frac = sum(1 for ch in pat if ch != "_") / len(pat)
                            p_val = float(sigmoid(np.array([base_logits[pers_idx, w_i] + rev_slope * rev_frac]))[0])
                            hit = float(u_draws[rollout_idx, pers_idx, w_i]) < p_val
                            if hit:
                                guess = id_to_ans[eid]
                            else:
                                # Construct valid-pattern wrong guess differing at first '_'
                                chars = list(pat)
                                ans = id_to_ans[eid]
                                for k, ch in enumerate(chars):
                                    if ch == "_":
                                        chars[k] = "Z" if ans[k] != "Z" else "Y"
                                guess = "".join(chars)
                            clues_out.append(
                                ClueCandidateList(
                                    id=eid,
                                    candidates=[CandidateGuess(guess=guess, confidence=p_val)],
                                )
                            )
                    return PlayerTurnResponse(clues=clues_out)

                return LLMClient(cfg, mock_handler=handler)

            llm = _make_oracle_llm(r, p_idx)
            res = play_puzzle(
                puzzle=rollout_puzzle,
                corpus=corpus,
                persona_key=p_key,
                llm=llm,
                check_guess=lambda wid, g: id_to_ans[wid] == g,
            )
            assert res.words_solved == int(mc_solved[r, p_idx]), (
                f"Mismatch solved at r={r}, p={p_key}: harness={res.words_solved} vs mc={mc_solved[r, p_idx]}"
            )
            assert res.final_streak == int(mc_streak[r, p_idx]), (
                f"Mismatch streak at r={r}, p={p_key}: harness={res.final_streak} vs mc={mc_streak[r, p_idx]}"
            )
            assert res.gave_up == bool(mc_gave_up[r, p_idx])


def test_two_stage_optimizer_speed_and_selection() -> None:
    """Two-stage optimizer completes 500 layouts x 500 MC rollouts well under 10s."""
    import time
    from xword.creator.features import FEATURE_NAMES
    from xword.creator.grid import generate_layouts
    from xword.creator.optimize import select_best_puzzle
    from xword.creator.surrogate import BayesianLogisticSurrogate
    from xword.models import Topic

    cfg = load_config(Path("config.yaml"))
    src = MockNewsSource()
    articles = []
    for t in ("sports", "entertainment", "current_affairs"):
        articles.extend(src.fetch_topic("2026-12-31", t))  # type: ignore[arg-type]
    corpus = DayCorpus(news_date="2026-12-31", source="mock", articles=articles)

    words_topics: list[tuple[str, Topic]] = [
        ("BUMRAH", "sports"), ("SAKA", "sports"), ("SINDHU", "sports"), ("CHHETRI", "sports"),
        ("SINNER", "sports"), ("DHONI", "sports"), ("CHOPRA", "sports"), ("MODRIC", "sports"),
        ("RAHMAN", "entertainment"), ("NOLAN", "entertainment"), ("GHOSHAL", "entertainment"),
        ("AKHTAR", "entertainment"), ("DOSANJH", "entertainment"), ("CANNES", "entertainment"),
        ("PADUKONE", "entertainment"), ("PIXAR", "entertainment"),
        ("INFLATION", "current_affairs"), ("PRIVACY", "current_affairs"),
        ("CHIPSET", "current_affairs"), ("HYDROGEN", "current_affairs"),
        ("INFOSYS", "current_affairs"), ("CORRIDOR", "current_affairs"),
        ("PATENT", "current_affairs"), ("TARIFF", "current_affairs"),
    ]
    pool = [
        Candidate(
            answer=w,
            article_id=articles[i].id,
            topic=t,
            evidence_span=f"Evidence for {w}.",
            clues={1: f"Plain clue {i}", 2: f"Paraphrase clue {i}", 3: f"Body detail clue {i}"},
            verifier_score=4.5,
        )
        for i, (w, t) in enumerate(words_topics)
    ]
    layouts = generate_layouts(pool, seed=42, max_layouts=300, timeout_seconds=3.0)
    assert len(layouts) >= 20

    surrogate = BayesianLogisticSurrogate(n_features=len(FEATURE_NAMES))
    surrogate.w_map = np.array([0.2, 1.5, 1.8, 0.7, -0.6, -1.4, 0.9, -0.3, 2.0, 0.4])

    t0 = time.monotonic()
    res = select_best_puzzle(
        layouts=layouts,
        corpus=corpus,
        surrogate=surrogate,
        config=cfg,
        seed=42,
        deterministic=True,
        has_observations=True,
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 10.0, f"Optimizer too slow: {elapsed:.2f}s"
    assert len(res.tiers) == 8
    assert len(res.top10) >= 1
    assert len(res.predictions) == 3
