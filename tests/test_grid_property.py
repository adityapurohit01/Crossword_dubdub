"""Property tests over 50+ seeds verifying grid invariants, connectivity, and speed."""

from __future__ import annotations

import time

from xword.creator.grid import _extract_runs, _is_single_connected_component, generate_layouts
from xword.models import Candidate, Topic


def _synthetic_candidate_pool() -> list[Candidate]:
    words_and_topics: list[tuple[str, Topic]] = [
        ("CRICKET", "sports"),
        ("WICKET", "sports"),
        ("STRIKE", "sports"),
        ("CAPTAIN", "sports"),
        ("ARSENAL", "sports"),
        ("SINDHU", "sports"),
        ("MEDAL", "sports"),
        ("DERBY", "sports"),
        ("TENNIS", "sports"),
        ("CHOPRA", "sports"),
        ("CINEMA", "entertainment"),
        ("ACTOR", "entertainment"),
        ("MUSIC", "entertainment"),
        ("CONCERT", "entertainment"),
        ("SCREEN", "entertainment"),
        ("DRAMA", "entertainment"),
        ("SINGER", "entertainment"),
        ("ALBUM", "entertainment"),
        ("STAGE", "entertainment"),
        ("FESTIVAL", "entertainment"),
        ("TARIFF", "current_affairs"),
        ("SENATE", "current_affairs"),
        ("CHIPSET", "current_affairs"),
        ("MINISTER", "current_affairs"),
        ("PATENT", "current_affairs"),
        ("CORRIDOR", "current_affairs"),
        ("ENERGY", "current_affairs"),
        ("MARKET", "current_affairs"),
        ("POLICY", "current_affairs"),
        ("REFORM", "current_affairs"),
    ]
    return [
        Candidate(
            answer=word,
            article_id=f"art-{i}",
            topic=topic,
            evidence_span=f"Sample span mentioning {word.lower()}.",
            clues={1: f"Tier1 {i}", 2: f"Tier2 {i}", 3: f"Tier3 {i}"},
            verifier_score=4.5,
        )
        for i, (word, topic) in enumerate(words_and_topics)
    ]


def test_grid_property_over_55_seeds() -> None:
    """55 random seeds produce valid 9x9 connected 8-word layouts with zero illegal runs."""
    pool = _synthetic_candidate_pool()
    for seed in range(55):
        t0 = time.monotonic()
        layouts = generate_layouts(
            pool,
            seed=seed,
            max_layouts=20,
            timeout_seconds=2.0,
        )
        elapsed = time.monotonic() - t0
        assert elapsed < 2.5
        assert layouts, f"No layouts found for seed={seed}"

        for layout in layouts:
            assert len(layout.words) == 8
            answers = [w.candidate.answer for w in layout.words]
            articles = [w.candidate.article_id for w in layout.words]
            assert len(set(answers)) == 8
            assert len(set(articles)) == 8

            topic_counts: dict[str, int] = {}
            for w in layout.words:
                topic_counts[w.candidate.topic] = topic_counts.get(w.candidate.topic, 0) + 1
            assert set(topic_counts.keys()) == {"sports", "entertainment", "current_affairs"}
            assert all(1 <= cnt <= 4 for cnt in topic_counts.values())

            board = [list(row) for row in layout.filled_grid]
            assert _is_single_connected_component(board)
            runs = _extract_runs(board)
            expected = {(w.direction, w.row, w.col, w.candidate.answer) for w in layout.words}
            assert runs == expected
            assert layout.crossings >= 7
