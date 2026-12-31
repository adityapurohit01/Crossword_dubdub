"""Tests for news filtering, deduplication, safety exclusion, and corpus persistence."""

from __future__ import annotations

from pathlib import Path

import pytest

from xword.config import load_config
from xword.models import Article
from xword.news.corpus import load_corpus, load_manifest, save_corpus_and_manifest
from xword.news.fetch import fetch_and_cache_day
from xword.news.filter import InsufficientArticlesError, assemble_corpus
from xword.news.sources import MockNewsSource, _to_ist_date


def _long_body(seed_text: str, words: int = 170) -> str:
    base = f"{seed_text} " + " ".join(f"word{i}" for i in range(words))
    return base.strip()


def test_ist_date_conversion() -> None:
    """UTC late-evening timestamp maps to next IST calendar date."""
    # 2026-12-30 20:00 UTC == 2026-12-31 01:30 IST
    assert _to_ist_date("2026-12-30T20:00:00Z") == "2026-12-31"
    assert _to_ist_date("2026-12-31T10:00:00+05:30") == "2026-12-31"


def test_safety_dedupe_short_and_deterministic_order() -> None:
    """Filter drops short, wrong-date, duplicate, and safety-flagged stories deterministically."""
    source = MockNewsSource()
    raw = []
    for topic in ("sports", "entertainment", "current_affairs"):
        raw.extend(source.fetch_topic("2026-12-31", topic))  # type: ignore[arg-type]

    # Inject bad articles across categories
    raw.append(
        Article(
            id="short1",
            topic="sports",
            title="Brief Cricket Update",
            url="https://example.com/short1",
            published_date="2026-12-31",
            body="Too short body only ten words.",
        )
    )
    raw.append(
        Article(
            id="wrongdate1",
            topic="sports",
            title="Old Match Report",
            url="https://example.com/wrongdate1",
            published_date="2026-12-30",
            body=_long_body("Old cricket report"),
        )
    )
    raw.append(
        Article(
            id="safety1",
            topic="current_affairs",
            title="Fatal Earthquake Strikes Coast",
            url="https://example.com/safety1",
            published_date="2026-12-31",
            body=_long_body("Massive earthquake and fatalities reported overnight."),
        )
    )
    raw.append(
        Article(
            id="dup1",
            topic="entertainment",
            title="Nolan Announces IMAX Reissue of Classic Sci-Fi Thriller Across Indian Cities!",
            url="https://example.com/dup1-very-early-url",
            published_date="2026-12-31",
            body=_long_body("Duplicate Nolan IMAX story"),
        )
    )

    corpus1, manifest1 = assemble_corpus(
        news_date="2026-12-31",
        source_name="mock",
        raw_articles=raw,
    )
    corpus2, manifest2 = assemble_corpus(
        news_date="2026-12-31",
        source_name="mock",
        raw_articles=list(reversed(raw)),
    )

    assert [a.id for a in corpus1.articles] == [a.id for a in corpus2.articles]
    assert manifest1.manifest_sha256 == manifest2.manifest_sha256
    assert corpus1.dropped_counts["too_short"] == 1
    assert corpus1.dropped_counts["wrong_date"] == 1
    assert corpus1.dropped_counts.get("safety_deaths", 0) + corpus1.dropped_counts.get("safety_disasters", 0) == 1
    assert corpus1.dropped_counts["duplicate_title"] == 1
    assert all("body" not in e.model_dump() for e in manifest1.articles)


def test_insufficient_articles_fails_loudly() -> None:
    """Fewer than min_per_topic articles raises InsufficientArticlesError."""
    source = MockNewsSource()
    raw = source.fetch_topic("2026-12-31", "sports")[:4]
    with pytest.raises(InsufficientArticlesError):
        assemble_corpus(
            news_date="2026-12-31",
            source_name="mock",
            raw_articles=raw,
            min_per_topic=6,
        )


def test_fetch_and_persist_roundtrip(tmp_path: Path) -> None:
    """Mock fetch caches DayCorpus in data/ and lightweight manifest in runs/."""
    cfg = load_config(Path("config.yaml"))
    cfg.run.data_dir = tmp_path / "data"
    cfg.run.runs_dir = tmp_path / "runs"

    corpus, manifest = fetch_and_cache_day("2026-12-31", cfg, source_override="mock")
    assert len(corpus.articles) == 27
    assert len(manifest.articles) == 27

    loaded_corpus = load_corpus("2026-12-31", cfg.run.data_dir)
    loaded_manifest = load_manifest("2026-12-31", cfg.run.runs_dir)
    assert loaded_corpus.articles[0].title == corpus.articles[0].title
    assert loaded_manifest.manifest_sha256 == manifest.manifest_sha256
