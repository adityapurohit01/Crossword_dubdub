"""Snapshot and backfill logic for daily news corpora."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import typer

from xword.config import AppConfig, load_config
from xword.models import Article, CorpusManifest, DayCorpus, Topic
from xword.news.corpus import corpus_path, load_corpus, load_manifest, manifest_path, save_corpus_and_manifest
from xword.news.filter import InsufficientArticlesError, assemble_corpus
from xword.news.sources import (
    GdeltSource,
    IndianExpressArchiveSource,
    IndianRssSource,
    MockNewsSource,
    NewsApiAiSource,
    NewsSource,
)


def build_source(source_name: str) -> NewsSource:
    """Instantiate a NewsSource by name."""
    if source_name == "newsapi_ai":
        return NewsApiAiSource()
    if source_name == "indian_express_archive":
        return IndianExpressArchiveSource()
    if source_name == "gdelt":
        return GdeltSource()
    if source_name == "indian_rss":
        return IndianRssSource()
    if source_name == "mock":
        return MockNewsSource()
    raise ValueError(f"Unknown news source: {source_name!r}")


def fetch_and_cache_day(
    news_date: str,
    config: AppConfig,
    source_override: str | None = None,
    force: bool = False,
) -> tuple[DayCorpus, CorpusManifest]:
    """Fetch one day's corpus or return cached version if already present."""
    c_path = corpus_path(news_date, config.run.data_dir)
    m_path = manifest_path(news_date, config.run.runs_dir)
    if not force and c_path.exists() and m_path.exists() and source_override is None:
        return load_corpus(news_date, config.run.data_dir), load_manifest(news_date, config.run.runs_dir)

    source_name = source_override or config.news.primary_source
    source = build_source(source_name)

    raw_articles: list[Article] = []
    for topic in config.news.topics:
        t = cast(Topic, topic)
        raw_articles.extend(source.fetch_topic(news_date=news_date, topic=t))

    try:
        corpus, manifest = assemble_corpus(
            news_date=news_date,
            source_name=source.name,
            raw_articles=raw_articles,
            min_per_topic=config.news.min_articles_per_topic,
            target_per_topic=config.news.target_articles_per_topic,
            min_word_count=config.news.min_word_count,
        )
    except InsufficientArticlesError:
        if source_override is None and config.news.fallback_source != source_name:
            fb_source = build_source(config.news.fallback_source)
            fb_articles: list[Article] = []
            for topic in config.news.topics:
                t = cast(Topic, topic)
                fb_articles.extend(fb_source.fetch_topic(news_date=news_date, topic=t))
            corpus, manifest = assemble_corpus(
                news_date=news_date,
                source_name=f"{source.name}+{fb_source.name}",
                raw_articles=raw_articles + fb_articles,
                min_per_topic=config.news.min_articles_per_topic,
                target_per_topic=config.news.target_articles_per_topic,
                min_word_count=config.news.min_word_count,
            )
        else:
            raise

    save_corpus_and_manifest(
        corpus=corpus,
        manifest=manifest,
        data_dir=config.run.data_dir,
        runs_dir=config.run.runs_dir,
    )
    return corpus, manifest


def fetch_day(
    date: str, config_path: Path, source_override: str | None = None, force: bool = False
) -> None:
    """CLI handler for `xword fetch`."""
    config = load_config(config_path)
    corpus, manifest = fetch_and_cache_day(
        news_date=date, config=config, source_override=source_override, force=force
    )
    counts: dict[str, int] = {}
    for art in corpus.articles:
        counts[art.topic] = counts.get(art.topic, 0) + 1
    typer.echo(
        f"Fetched {len(corpus.articles)} articles for {date} "
        f"(source={corpus.source}, counts={counts}, dropped={manifest.dropped_counts}, "
        f"manifest_sha256={manifest.manifest_sha256[:12]})"
    )
