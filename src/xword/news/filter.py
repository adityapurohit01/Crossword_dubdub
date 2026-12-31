"""Deduplication, editorial safety filter, and deterministic corpus assembly."""

from __future__ import annotations

import hashlib
import re
from typing import Iterable

from xword.models import Article, CorpusManifest, CorpusManifestEntry, DayCorpus, Topic
from xword.rules import TOPICS

STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "in",
        "on",
        "at",
        "to",
        "for",
        "of",
        "and",
        "or",
        "with",
        "by",
        "from",
        "as",
        "is",
        "are",
        "was",
        "were",
        "after",
        "amid",
        "over",
        "new",
    }
)

# Editorial safety filter patterns (excluding deaths, violent crime, disasters,
# sexual offences, and suicide before Creator or Player ever sees the corpus).
SAFETY_PATTERNS: dict[str, re.Pattern[str]] = {
    "deaths": re.compile(
        r"\b(died|dies|dead|death toll|fatalities|passed away|obituary|funeral|cremated|mourns)\b",
        re.IGNORECASE,
    ),
    "violent_crime": re.compile(
        r"\b(murder|murdered|homicide|manslaughter|stabbed|stabbing|shot dead|shooting|"
        r"terrorist attack|bombing|kidnapped|kidnapping|lynched|lynching|massacre|tortured)\b",
        re.IGNORECASE,
    ),
    "disasters": re.compile(
        r"\b(earthquake|tsunami|landslide|plane crash|train derailment|building collapse|"
        r"devastating flood|wildfire|cyclone toll|volcanic eruption)\b",
        re.IGNORECASE,
    ),
    "sexual_offences": re.compile(
        r"\b(rape|raped|sexual assault|sexual abuse|molestation|molested|child abuse|trafficking)\b",
        re.IGNORECASE,
    ),
    "suicide": re.compile(
        r"\b(suicide|suicidal|self-harm|took his own life|took her own life|took their own life)\b",
        re.IGNORECASE,
    ),
}

SPORTS_SUBGENRE_PATTERNS: dict[str, re.Pattern[str]] = {
    "cricket": re.compile(r"\b(cricket|ipl|bcci|test match|odi|t20|wicket|bowler|batter)\b", re.I),
    "football": re.compile(r"\b(football|soccer|premier league|champions league|fifa|isl|goal)\b", re.I),
}


class InsufficientArticlesError(RuntimeError):
    """Raised when a topic has fewer than min_articles_per_topic usable articles."""


def normalize_title_tokens(title: str) -> set[str]:
    """Extract normalized non-stopword tokens from a headline."""
    tokens = re.findall(r"[a-z0-9]+", title.lower())
    filtered = {tok for tok in tokens if tok not in STOPWORDS and len(tok) > 1}
    return filtered or set(tokens)


def title_similarity(title_a: str, title_b: str) -> float:
    """Compute Jaccard similarity between normalized headline token sets."""
    ta = normalize_title_tokens(title_a)
    tb = normalize_title_tokens(title_b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def detect_safety_category(article: Article) -> str | None:
    """Return matching safety category if article violates editorial exclusions."""
    combined = f"{article.title}\n{article.body}"
    for category, pattern in SAFETY_PATTERNS.items():
        if pattern.search(combined):
            return category
    return None


def _url_hash(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()


def _body_hash(body: str) -> str:
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _select_sports_mix(articles: list[Article], target_count: int) -> list[Article]:
    """Interleave cricket, football, and other sports deterministically."""
    buckets: dict[str, list[Article]] = {"cricket": [], "football": [], "other": []}
    for art in articles:
        text = f"{art.title} {art.body[:400]}"
        if SPORTS_SUBGENRE_PATTERNS["cricket"].search(text):
            buckets["cricket"].append(art)
        elif SPORTS_SUBGENRE_PATTERNS["football"].search(text):
            buckets["football"].append(art)
        else:
            buckets["other"].append(art)

    selected: list[Article] = []
    order = ("cricket", "football", "other")
    while len(selected) < target_count and any(buckets.values()):
        for key in order:
            if buckets[key] and len(selected) < target_count:
                selected.append(buckets[key].pop(0))
    return selected


def assemble_corpus(
    *,
    news_date: str,
    source_name: str,
    raw_articles: Iterable[Article],
    min_per_topic: int = 6,
    target_per_topic: int = 9,
    min_word_count: int = 150,
    dedupe_threshold: float = 0.70,
) -> tuple[DayCorpus, CorpusManifest]:
    """Filter, dedupe, order deterministically, and validate daily topic counts."""
    dropped: dict[str, int] = {}

    def _bump(reason: str) -> None:
        dropped[reason] = dropped.get(reason, 0) + 1

    per_topic: dict[Topic, list[Article]] = {t: [] for t in TOPICS}  # type: ignore[misc]
    seen_urls: set[str] = set()
    kept_titles: list[str] = []

    # Sort deterministically by URL hash before deduplication so selection is order-invariant.
    sorted_raw = sorted(raw_articles, key=lambda a: (_url_hash(a.url), a.id))

    for art in sorted_raw:
        if art.published_date != news_date:
            _bump("wrong_date")
            continue
        if art.url in seen_urls:
            _bump("duplicate_url")
            continue
        if len(art.body.split()) < min_word_count:
            _bump("too_short")
            continue
        safety_cat = detect_safety_category(art)
        if safety_cat is not None:
            _bump(f"safety_{safety_cat}")
            continue
        if any(title_similarity(art.title, prev) >= dedupe_threshold for prev in kept_titles):
            _bump("duplicate_title")
            continue

        seen_urls.add(art.url)
        kept_titles.append(art.title)
        per_topic[art.topic].append(art)

    selected: list[Article] = []
    for topic in TOPICS:
        pool = per_topic[topic]  # type: ignore[index]
        if len(pool) < min_per_topic:
            raise InsufficientArticlesError(
                f"{news_date} topic={topic!r} has only {len(pool)} usable articles "
                f"(minimum required: {min_per_topic}). Dropped counts: {dropped}"
            )
        if topic == "sports":
            chosen = _select_sports_mix(pool, target_per_topic)
        else:
            chosen = pool[:target_per_topic]
        selected.extend(chosen)

    # Canonical deterministic ordering across the corpus
    selected.sort(key=lambda a: (TOPICS.index(a.topic), _url_hash(a.url)))

    corpus = DayCorpus(
        news_date=news_date,
        source=source_name,
        articles=selected,
        dropped_counts=dropped,
    )

    manifest_entries = [
        CorpusManifestEntry(
            id=art.id,
            topic=art.topic,
            title=art.title,
            url=art.url,
            published_date=art.published_date,
            body_sha256=_body_hash(art.body),
        )
        for art in selected
    ]
    manifest_payload = "".join(
        f"{e.id}:{e.topic}:{e.url}:{e.published_date}:{e.body_sha256}\n"
        for e in manifest_entries
    )
    manifest = CorpusManifest(
        news_date=news_date,
        source=source_name,
        articles=manifest_entries,
        dropped_counts=dropped,
        manifest_sha256=hashlib.sha256(manifest_payload.encode("utf-8")).hexdigest(),
    )
    return corpus, manifest
