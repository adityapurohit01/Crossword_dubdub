"""NewsSource interface and concrete providers (NewsAPI.ai, Indian RSS, Mock)."""

from __future__ import annotations

import hashlib
import html
import os
import re
import time
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Protocol
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser
from zoneinfo import ZoneInfo

import feedparser
import httpx
import trafilatura

from xword.models import Article, Topic

IST = ZoneInfo("Asia/Kolkata")

# Broad topic queries for NewsAPI.ai (1 token per query, high recall, sorted by sourceImportance).
NEWSAPI_TOPIC_KEYWORDS: dict[Topic, list[str]] = {
    "sports": [
        "cricket",
        "football",
        "tennis",
        "badminton",
        "premier league",
        "championship",
        "tournament",
        "Test match",
        "ODI",
        "athletics",
    ],
    "entertainment": [
        "film",
        "movie",
        "cinema",
        "Bollywood",
        "Hollywood",
        "music",
        "album",
        "concert",
        "actor",
        "actress",
        "box office",
        "television",
    ],
    "current_affairs": [
        "government",
        "parliament",
        "minister",
        "economy",
        "inflation",
        "central bank",
        "technology",
        "artificial intelligence",
        "startup",
        "election",
        "policy",
        "market",
    ],
}

GDELT_TOPIC_QUERIES: dict[Topic, str] = {
    "sports": '(cricket OR football OR tennis OR badminton OR "premier league" OR championship) sourcelang:eng',
    "entertainment": "(film OR movie OR cinema OR bollywood OR music OR album OR concert OR actor) sourcelang:eng",
    "current_affairs": '(parliament OR minister OR economy OR inflation OR technology OR "artificial intelligence" OR startup OR market) sourcelang:eng',
}

PAYWALLED_DOMAINS: frozenset[str] = frozenset(
    {
        "wsj.com",
        "ft.com",
        "nytimes.com",
        "bloomberg.com",
        "economist.com",
        "washingtonpost.com",
        "thetimes.co.uk",
        "telegraph.co.uk",
    }
)

# Indian English RSS feeds for optional live-day fallback.
INDIAN_RSS_FEEDS: dict[Topic, list[str]] = {
    "sports": [
        "https://www.thehindu.com/sport/feeder/default.rss",
        "https://indianexpress.com/section/sports/feed/",
    ],
    "entertainment": [
        "https://www.thehindu.com/entertainment/feeder/default.rss",
        "https://indianexpress.com/section/entertainment/feed/",
    ],
    "current_affairs": [
        "https://www.thehindu.com/news/national/feeder/default.rss",
        "https://www.thehindu.com/business/feeder/default.rss",
        "https://indianexpress.com/section/india/feed/",
        "https://indianexpress.com/section/technology/feed/",
    ],
}


class NewsSource(Protocol):
    """Protocol implemented by all daily news providers."""

    name: str

    def fetch_topic(self, news_date: str, topic: Topic, articles_count: int = 100) -> list[Article]:
        """Fetch raw articles for a given IST calendar date and topic."""


def _make_article_id(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]


def _to_ist_date(raw_dt: str | None) -> str | None:
    """Convert an ISO or RFC-2822 timestamp string to YYYY-MM-DD in IST."""
    if not raw_dt:
        return None
    text = raw_dt.strip()
    dt: datetime | None = None
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        try:
            dt = parsedate_to_datetime(text)
        except Exception:  # noqa: BLE001
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(IST).strftime("%Y-%m-%d")


class NewsApiAiSource:
    """Primary news provider using NewsAPI.ai (Event Registry) getArticles."""

    name = "newsapi_ai"
    endpoint = "https://eventregistry.org/api/v1/article/getArticles"

    def __init__(self, api_key: str | None = None, timeout: float = 30.0) -> None:
        self.api_key = api_key or os.getenv("NEWSAPI_AI_KEY", "")
        if not self.api_key:
            raise RuntimeError("NEWSAPI_AI_KEY is not set.")
        self.timeout = timeout

    def fetch_topic(
        self, news_date: str, topic: Topic, articles_count: int = 20
    ) -> list[Article]:
        """Fetch English news articles matching IST calendar date for one topic."""
        # Query news_date (and allow UTC day boundary check on IST conversion).
        target_dt = datetime.strptime(news_date, "%Y-%m-%d")
        prev_utc_day = (target_dt - timedelta(days=1)).strftime("%Y-%m-%d")

        payload = {
            "action": "getArticles",
            "apiKey": self.api_key,
            "resultType": "articles",
            "dataType": ["news"],
            "lang": "eng",
            "keyword": NEWSAPI_TOPIC_KEYWORDS[topic],
            "keywordOper": "or",
            "dateStart": prev_utc_day,
            "dateEnd": news_date,
            "articlesPage": 1,
            "articlesCount": min(max(articles_count, 10), 100),
            "articlesSortBy": "sourceImportance",
            "articlesSortByAsc": False,
            "articleBodyLen": -1,
            "includeArticleBody": True,
        }

        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(self.endpoint, json=payload)
            resp.raise_for_status()
            data = resp.json()

        results = data.get("articles", {}).get("results", [])
        articles: list[Article] = []
        for item in results:
            url = (item.get("url") or "").strip()
            title = (item.get("title") or "").strip()
            body = (item.get("body") or "").strip()
            if not url.startswith(("http://", "https://")) or not title or not body:
                continue

            raw_dt = item.get("dateTimePub") or item.get("dateTime")
            ist_date = _to_ist_date(raw_dt)
            if ist_date is None and item.get("date"):
                ist_date = str(item["date"])[:10]
            if ist_date != news_date:
                continue

            articles.append(
                Article(
                    id=_make_article_id(url),
                    topic=topic,
                    title=title,
                    url=url,
                    published_date=ist_date,
                    body=body,
                )
            )
        return articles


class IndianRssSource:
    """Live-day RSS + trafilatura fallback respecting robots.txt and rate limits."""

    name = "indian_rss"

    def __init__(
        self,
        feeds: dict[Topic, list[str]] | None = None,
        min_delay_seconds: float = 0.4,
        timeout: float = 10.0,
    ) -> None:
        self.feeds = feeds or INDIAN_RSS_FEEDS
        self.min_delay_seconds = min_delay_seconds
        self.timeout = timeout
        self._robots_cache: dict[str, RobotFileParser] = {}
        self._last_host_fetch: dict[str, float] = {}
        self._last_gdelt_call: float = 0.0

    def _allowed_by_robots(self, client: httpx.Client, url: str) -> bool:
        parsed = urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        rp = self._robots_cache.get(origin)
        if rp is None:
            rp = RobotFileParser()
            robots_url = f"{origin}/robots.txt"
            try:
                resp = client.get(robots_url)
                if resp.status_code == 200:
                    rp.parse(resp.text.splitlines())
                else:
                    rp.allow_all = True
            except Exception:  # noqa: BLE001
                rp.allow_all = True
            self._robots_cache[origin] = rp
        return rp.can_fetch("*", url)

    def _polite_get(self, client: httpx.Client, url: str) -> httpx.Response | None:
        host = urlparse(url).netloc
        last = self._last_host_fetch.get(host, 0.0)
        wait = self.min_delay_seconds - (time.monotonic() - last)
        if wait > 0:
            time.sleep(wait)
        self._last_host_fetch[host] = time.monotonic()
        try:
            resp = client.get(url, follow_redirects=True)
            resp.raise_for_status()
            return resp
        except Exception:  # noqa: BLE001
            return None

    def fetch_topic(
        self, news_date: str, topic: Topic, articles_count: int = 20
    ) -> list[Article]:
        """Fetch and extract articles from curated Indian English RSS feeds."""
        articles: list[Article] = []
        seen_urls: set[str] = set()

        with httpx.Client(
            timeout=self.timeout,
            headers={"User-Agent": "dubdub-xword-bot/0.1 (+respectful-rss-reader)"},
        ) as client:
            for feed_url in self.feeds.get(topic, []):
                feed_resp = self._polite_get(client, feed_url)
                if feed_resp is None:
                    continue
                feed = feedparser.parse(feed_resp.text)
                for entry in feed.entries:
                    if len(articles) >= articles_count:
                        break
                    url = (entry.get("link") or "").strip()
                    title = (entry.get("title") or "").strip()
                    if not url.startswith(("http://", "https://")) or not title or url in seen_urls:
                        continue
                    seen_urls.add(url)

                    pub_raw = entry.get("published") or entry.get("updated")
                    ist_date = _to_ist_date(pub_raw)
                    if ist_date != news_date:
                        continue
                    if not self._allowed_by_robots(client, url):
                        continue

                    resp = self._polite_get(client, url)
                    if resp is None:
                        continue
                    body = trafilatura.extract(resp.text, include_comments=False) or ""
                    body = body.strip()
                    if not body:
                        continue

                    articles.append(
                        Article(
                            id=_make_article_id(url),
                            topic=topic,
                            title=title,
                            url=url,
                            published_date=ist_date,
                            body=body,
                        )
                    )
        return articles


class IndianExpressArchiveSource:
    """Keyless, robots-compliant Indian English daily archive via Indian Express."""

    name = "indian_express_archive"
    base_url = "https://indianexpress.com"

    def __init__(self, min_delay_seconds: float = 0.25, timeout: float = 12.0) -> None:
        self.min_delay_seconds = min_delay_seconds
        self.timeout = timeout
        self._archive_cache: dict[str, dict[Topic, list[str]]] = {}
        self._robots_checked = False
        self._robots_parser = RobotFileParser()

    def _ensure_robots(self, client: httpx.Client) -> None:
        if self._robots_checked:
            return
        try:
            resp = client.get(f"{self.base_url}/robots.txt", timeout=6.0)
            if resp.status_code == 200:
                self._robots_parser.parse(resp.text.splitlines())
            else:
                self._robots_parser.allow_all = True
        except Exception:  # noqa: BLE001
            self._robots_parser.allow_all = True
        self._robots_checked = True

    def _collect_archive_urls(self, client: httpx.Client, news_date: str) -> dict[Topic, list[str]]:
        if news_date in self._archive_cache:
            return self._archive_cache[news_date]

        self._ensure_robots(client)
        yyyy, mm, dd = news_date.split("-")
        by_topic: dict[Topic, list[str]] = {
            "sports": [],
            "entertainment": [],
            "current_affairs": [],
        }
        ca_buckets: dict[str, list[str]] = {
            "business/": [],
            "technology/": [],
            "india/": [],
            "world/": [],
        }
        seen: set[str] = set()

        for page_num in range(1, 8):
            archive_url = (
                f"{self.base_url}/archive/{yyyy}/{mm}/{dd}/"
                if page_num == 1
                else f"{self.base_url}/archive/{yyyy}/{mm}/{dd}/page/{page_num}/"
            )
            if not self._robots_parser.can_fetch("*", archive_url):
                break
            time.sleep(self.min_delay_seconds)
            try:
                resp = client.get(archive_url, follow_redirects=True)
                if resp.status_code == 404:
                    break
                resp.raise_for_status()
            except Exception:  # noqa: BLE001
                break

            links = re.findall(
                r"https://indianexpress\.com/article/([a-zA-Z0-9_./-]+)", resp.text
            )
            for slug in links:
                if "sponsored" in slug:
                    continue
                full_url = f"{self.base_url}/article/{slug}"
                if full_url in seen:
                    continue
                if slug.startswith("sports/"):
                    seen.add(full_url)
                    by_topic["sports"].append(full_url)
                elif slug.startswith("entertainment/"):
                    seen.add(full_url)
                    by_topic["entertainment"].append(full_url)
                else:
                    for prefix in ("business/", "technology/", "india/", "world/"):
                        if slug.startswith(prefix):
                            seen.add(full_url)
                            ca_buckets[prefix].append(full_url)
                            break

            total_ca = sum(len(v) for v in ca_buckets.values())
            if len(by_topic["sports"]) >= 18 and len(by_topic["entertainment"]) >= 18 and total_ca >= 24:
                break

        # Interleave business, tech, india, world for balanced current_affairs with fewer crime stories
        ca_mixed: list[str] = []
        while any(ca_buckets.values()):
            for prefix in ("business/", "technology/", "india/", "world/"):
                if ca_buckets[prefix]:
                    ca_mixed.append(ca_buckets[prefix].pop(0))
        by_topic["current_affairs"] = ca_mixed

        self._archive_cache[news_date] = by_topic
        return by_topic

    def fetch_topic(
        self, news_date: str, topic: Topic, articles_count: int = 24
    ) -> list[Article]:
        """Fetch clean full-text articles for a date and topic from Indian Express archive."""
        articles: list[Article] = []
        with httpx.Client(
            timeout=self.timeout,
            headers={"User-Agent": "dubdub-xword-bot/0.1 (+respectful-news-reader)"},
        ) as client:
            by_topic = self._collect_archive_urls(client, news_date)
            urls = by_topic.get(topic, [])[: max(articles_count, 24)]

            for url in urls:
                if len(articles) >= 15:
                    break
                if not self._robots_parser.can_fetch("*", url):
                    continue
                time.sleep(self.min_delay_seconds)
                try:
                    resp = client.get(url, follow_redirects=True)
                    resp.raise_for_status()
                except Exception:  # noqa: BLE001
                    continue

                raw_html = resp.text
                m_title = re.search(
                    r'property=["\']og:title["\'][^>]*content=["\']([^"\']+)["\']',
                    raw_html,
                )
                if not m_title:
                    m_title = re.search(r"<title>([^<]+)</title>", raw_html)
                if not m_title:
                    continue
                title = html.unescape(m_title.group(1)).strip()
                title = re.sub(r"\s*\|\s*The Indian Express$", "", title).strip()

                m_pub = re.search(
                    r'article:published_time["\'][^>]*content=["\']([^"\']+)["\']',
                    raw_html,
                )
                ist_date = _to_ist_date(m_pub.group(1)) if m_pub else news_date
                if ist_date != news_date:
                    continue

                body = (trafilatura.extract(raw_html, include_comments=False) or "").strip()
                if len(body.split()) < 150:
                    continue

                articles.append(
                    Article(
                        id=_make_article_id(url),
                        topic=topic,
                        title=title,
                        url=url,
                        published_date=news_date,
                        body=body,
                    )
                )
        return articles


class GdeltSource:
    """Keyless historical/live news provider using GDELT DOC 2.0 API + trafilatura."""

    name = "gdelt"
    endpoint = "https://api.gdeltproject.org/api/v2/doc/doc"

    def __init__(
        self,
        min_delay_seconds: float = 0.4,
        timeout: float = 6.0,
        max_fetch_per_topic: int = 30,
        max_workers: int = 6,
    ) -> None:
        self.min_delay_seconds = min_delay_seconds
        self.timeout = timeout
        self.max_fetch_per_topic = max_fetch_per_topic
        self.max_workers = max_workers
        self._robots_cache: dict[str, RobotFileParser] = {}
        self._last_host_fetch: dict[str, float] = {}
        self._last_gdelt_call: float = 0.0

    def _allowed_by_robots(self, client: httpx.Client, url: str) -> bool:
        parsed = urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        rp = self._robots_cache.get(origin)
        if rp is None:
            rp = RobotFileParser()
            try:
                resp = client.get(f"{origin}/robots.txt", timeout=3.0)
                if resp.status_code == 200:
                    rp.parse(resp.text.splitlines())
                else:
                    rp.allow_all = True
            except Exception:  # noqa: BLE001
                rp.allow_all = True
            self._robots_cache[origin] = rp
        return rp.can_fetch("*", url)

    def fetch_topic(
        self, news_date: str, topic: Topic, articles_count: int = 75
    ) -> list[Article]:
        """Query GDELT DOC 2.0 in exact IST UTC bounds and extract clean article bodies."""
        import threading
        from concurrent.futures import ThreadPoolExecutor, as_completed

        ist_start = datetime.strptime(news_date, "%Y-%m-%d").replace(tzinfo=IST)
        ist_end = ist_start + timedelta(hours=23, minutes=59, seconds=59)
        utc_start = ist_start.astimezone(timezone.utc).strftime("%Y%m%d%H%M%S")
        utc_end = ist_end.astimezone(timezone.utc).strftime("%Y%m%d%H%M%S")

        params = {
            "query": GDELT_TOPIC_QUERIES[topic],
            "mode": "ArtList",
            "maxrecords": min(max(articles_count, 25), 100),
            "format": "json",
            "startdatetime": utc_start,
            "enddatetime": utc_end,
        }

        lock = threading.Lock()
        # GDELT DOC 2.0 enforces ~5s cooldown between API queries
        since_last = time.monotonic() - self._last_gdelt_call
        if since_last < 5.5:
            time.sleep(5.5 - since_last)

        raw_list: list[dict] = []
        with httpx.Client(
            timeout=20.0,
            headers={"User-Agent": "dubdub-xword-bot/0.1 (+respectful-news-reader)"},
        ) as gdelt_client:
            for attempt in range(4):
                self._last_gdelt_call = time.monotonic()
                try:
                    resp = gdelt_client.get(self.endpoint, params=params)
                    if resp.status_code == 429:
                        time.sleep(5.5 * (attempt + 1))
                        continue
                    resp.raise_for_status()
                    raw_list = resp.json().get("articles", [])
                    break
                except (httpx.HTTPError, ValueError):
                    if attempt >= 3:
                        raise
                    time.sleep(5.5 * (attempt + 1))

        candidates: list[tuple[str, str]] = []
        seen_urls: set[str] = set()
        seen_hosts: dict[str, int] = {}

        for item in raw_list:
            if len(candidates) >= self.max_fetch_per_topic:
                break
            url = (item.get("url") or "").strip()
            title = (item.get("title") or "").strip()
            if not url.startswith(("http://", "https://")) or not title or url in seen_urls:
                continue
            host = urlparse(url).netloc.lower()
            if any(host == d or host.endswith("." + d) for d in PAYWALLED_DOMAINS):
                continue
            if seen_hosts.get(host, 0) >= 2:
                continue
            seendate = (item.get("seendate") or "").strip()
            ist_date = _to_ist_date(seendate) if seendate else news_date
            if ist_date != news_date:
                continue
            seen_urls.add(url)
            seen_hosts[host] = seen_hosts.get(host, 0) + 1
            candidates.append((url, title))

        def _fetch_one(url: str, title: str) -> Article | None:
            host = urlparse(url).netloc.lower()
            with httpx.Client(
                timeout=self.timeout,
                headers={"User-Agent": "dubdub-xword-bot/0.1 (+respectful-news-reader)"},
            ) as c:
                with lock:
                    allowed = self._allowed_by_robots(c, url)
                    last = self._last_host_fetch.get(host, 0.0)
                    wait = self.min_delay_seconds - (time.monotonic() - last)
                    self._last_host_fetch[host] = time.monotonic() + max(0.0, wait)
                if not allowed:
                    return None
                if wait > 0:
                    time.sleep(wait)
                try:
                    page = c.get(url, follow_redirects=True, timeout=self.timeout)
                    page.raise_for_status()
                except Exception:  # noqa: BLE001
                    return None
            body = (trafilatura.extract(page.text, include_comments=False) or "").strip()
            if len(body.split()) < 150:
                return None
            return Article(
                id=_make_article_id(url),
                topic=topic,
                title=title,
                url=url,
                published_date=news_date,
                body=body,
            )

        articles: list[Article] = []
        pool = ThreadPoolExecutor(max_workers=self.max_workers)
        try:
            futures = [pool.submit(_fetch_one, u, t) for u, t in candidates]
            for fut in as_completed(futures, timeout=35.0):
                try:
                    art = fut.result()
                except Exception:  # noqa: BLE001
                    art = None
                if art is not None:
                    articles.append(art)
                    if len(articles) >= 12:
                        break
        except TimeoutError:
            pass
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        return articles


# Curated synthetic templates with crisp headline entities AND distinct body-only facts
# so offline tests exercise Tier 1/2/3 clues and reading-set visibility realistically.
_MOCK_TEMPLATES: dict[Topic, list[tuple[str, str, str]]] = {
    "sports": [
        (
            "India Clinch Dramatic Test Victory Against Australia in Adelaide",
            "BUMRAH",
            "Cricket fans celebrated at the Adelaide Oval after pacer Jasprit Bumrah delivered a blistering late spell to seal a memorable five-wicket victory on the final afternoon. The tourists chased down the tricky fourth-innings target thanks to disciplined partnerships in the middle order and crisp running between the wickets. Selectors praised the bowling unit for maintaining relentless pressure with the older red ball on a deteriorating pitch that offered sharp reverse swing. During the post-match presentation, officials confirmed that the squad will travel to Brisbane for a brief conditioning camp featuring simulated twilight sessions under floodlights before the next fixture begins.",
        ),
        (
            "Arsenal Edge Chelsea in Thrilling Premier League Derby at Emirates",
            "SAKA",
            "Premier League title contenders Arsenal secured three vital points in North London after winger Bukayo Saka curled home a decisive second-half strike past a diving goalkeeper. Chelsea had dominated early possession through patient midfield build-up, hitting the woodwork twice before the interval and forcing several acrobatic saves. Tactical adjustments from the home dugout turned the tide after halftime, pushing wingbacks higher up the touchline to stretch the visitors. Club analysts noted that the squad wore commemorative emerald training bibs during warmups to honor former academy youth coordinator Arthur Bellamy.",
        ),
        (
            "Sindhu Advances to Malaysia Open Badminton Semifinals With Straight-Games Win",
            "SINDHU",
            "Two-time Olympic medallist PV Sindhu powered into the badminton semifinals in Kuala Lumpur with a clinical straight-games victory over her Japanese opponent in forty-two minutes. Mixing steep crosscourt smashes with delicate net tumbles, Sindhu controlled the rally tempo from the opening serve and rarely yielded easy lifts. Her coaching staff emphasized footwork efficiency and sharper defensive recovery along the backhand sideline following an intense offseason block in Hyderabad. Tournament referees mentioned that the match used newly tested feathered shuttlecocks manufactured from recycled bamboo cork bases in Sarawak.",
        ),
        (
            "Mumbai City FC Rally Past Bengaluru in Indian Super League Clash",
            "CHHETRI",
            "Football supporters witnessed a spirited comeback in Mumbai as the hosts overturned a first-half deficit created by veteran striker Sunil Chhetri to defeat Bengaluru three goals to two. Rapid wing play and incisive through balls unlocked a compact defensive block during a frantic fifteen-minute spell after the break. Both managers praised the intensity of the domestic league schedule and highlighted rising attendance numbers across regional stadiums this winter. Groundkeepers revealed that the turf had been freshly aerated using coastal quartz sand imported from Ratnagiri.",
        ),
        (
            "Sinner Captures Hardcourt Masters Title With Dominant Serve Display",
            "SINNER",
            "Top-seeded tennis star Jannik Sinner lifted the hardcourt Masters trophy after dropping just five games in a commanding straight-sets performance under a closed stadium roof. His first-serve percentage hovered above seventy-six percent throughout the contest, neutralizing aggressive return positioning and shortening baseline exchanges. Commentators lauded his calm demeanor on break points and steady tactical execution during pivotal service games late in the second set. Tournament organizers presented the champion with a hand-engraved silver platter crafted by artisans from nearby Brescia.",
        ),
        (
            "Chennai Super Kings Unveil Youth Scouting Program Across Tamil Nadu",
            "DHONI",
            "Cricket franchise Chennai Super Kings announced an expanded grassroots scouting network inspired by veteran wicketkeeper MS Dhoni to identify emerging fast bowlers and finishers in smaller districts. Regional trials will run across twelve municipal grounds with biomechanics specialists tracking bowling workload and throwing accuracy for under-nineteen players. Franchise executives emphasized affordable equipment access and scholarship support for rural academies seeking quality turf wickets. The opening clinic was hosted inside the historic Chepauk pavilion using vintage cedarwood practice stumps.",
        ),
        (
            "Neeraj Chopra Opens Athletics Season With Eighty-Nine Meter Javelin Throw",
            "CHOPRA",
            "Olympic javelin champion Neeraj Chopra opened his competitive athletics calendar with an impressive eighty-nine meter effort on a breezy evening in Doha. Smooth runway acceleration and a clean block on his front leg generated high release velocity despite humid track conditions. His biomechanics coach remarked that subtle adjustments to his shoulder angle during the crossover steps helped preserve energy across all six attempts. Spectators received miniature brass whistles distributed by local heritage clubs to celebrate the opening meet.",
        ),
        (
            "Real Madrid Secure Away Champions League Draw Through Late Header",
            "MODRIC",
            "European football giants Real Madrid rescued a crucial Champions League point in Milan after veteran midfielder Luka Modric floated a pinpoint corner kick for an eighty-eighth-minute equalizer. The Italian hosts had defended compactly for much of the match, springing rapid counterattacks down the left flank whenever possession turned over in central areas. Post-match statistics highlighted Madrid's superior passing accuracy under high press in the closing quarter-hour. Traveling staff stayed in a restored monastery hotel overlooking Lake Como.",
        ),
        (
            "Gukesh Holds World Chess Champion to Tactical Draw in Rapid Tiebreak",
            "GUKESH",
            "Teenage grandmaster D Gukesh navigated complex endgame tactics to hold the reigning world chess champion to a draw in the opening rapid round in Singapore. Sacrificing a central pawn early for active rook files, Gukesh neutralized white's kingside initiative and steered the position into a theoretical rook-and-bishop fortress. Grandmaster commentators praised his calculation speed when both players dropped below two minutes on the digital clock. Arbiters inspected custom boxwood chessmen weighted with brass inserts before the ceremonial first move.",
        ),
    ],
    "entertainment": [
        (
            "Rajamouli Unveils Teaser for Epic Adventure Drama at Hyderabad Event",
            "RAJAMOULI",
            "Acclaimed filmmaker SS Rajamouli drew thunderous applause in Hyderabad after unveiling the first teaser for his upcoming historical adventure drama before thousands of cinema fans. The brief preview showcased sweeping desert cinematography, practical stunt choreography, and a rousing orchestral theme composed for traditional percussion and strings. Producers confirmed that principal photography spanned four continents and utilized custom anamorphic lenses tailored for large-format projection screens. Set designers built a full-scale sandstone harbor inside Ramoji Film City using volcanic plaster.",
        ),
        (
            "Rahman Composes Multilingual Symphony Album Celebrating Coastal Folk Traditions",
            "RAHMAN",
            "Oscar-winning composer AR Rahman released a new seven-movement orchestral album blending classical ragas with coastal percussion ensembles recorded across Kerala and Goa. Critics praised the warm acoustic arrangements and seamless vocal harmonies featuring independent folk singers discovered during community workshops. Rahman noted in an interview that recording live in natural wooden halls preserved subtle overtones lost in heavily compressed studio tracks. Mastering engineers used a rare vintage Swiss analog tape console stored in Chennai.",
        ),
        (
            "Nolan Announces IMAX Reissue of Classic Sci-Fi Thriller Across Indian Cities",
            "NOLAN",
            "Director Christopher Nolan's acclaimed space-exploration thriller is returning to giant IMAX auditoriums across Mumbai, Bengaluru, and Delhi for a special ten-day theatrical run. Exhibitors reported brisk advance bookings as younger cinephiles sought the tactile experience of seventy-millimeter celluloid prints projected at full aspect ratio. Film preservationists emphasized the enduring appeal of practical miniature spacecraft models over purely digital visual effects. Projectionists received custom calibration reels packaged in anodized cobalt canisters.",
        ),
        (
            "Shreya Ghoshal Headlines Sold-Out Classical Fusion Concert in Kolkata",
            "GHOSHAL",
            "Playback singer Shreya Ghoshal captivated a sold-out auditorium in Kolkata during a three-hour musical showcase spanning Bengali folk ballads and contemporary film melodies. Backed by an eighteen-piece acoustic ensemble featuring sitar, flute, and cello, she delivered effortless vocal runs that earned multiple standing ovations. Organizers highlighted crisp hall acoustics and intimate stage lighting designed without distracting LED backdrops. Audience programs were printed on fragrant handmade cotton paper dyed with marigold petals.",
        ),
        (
            "Zoya Akhtar Directs Coming-of-Age Ensemble Series Filmed in Darjeeling",
            "AKHTAR",
            "Filmmaker Zoya Akhtar wrapped principal photography on a nostalgic eight-episode drama series set amid misty tea estates and boarding schools in Darjeeling. Early production stills reveal warm autumn color palettes, vintage railway carriages, and an ensemble cast of theatre newcomers alongside seasoned screen veterans. Screenwriters spent six months interviewing retired schoolteachers and local bakers to capture authentic hillside dialects and customs. Catering crews served steaming cardamom cinnamon buns between dawn mountain shoots.",
        ),
        (
            "Diljit Dosanjh Wraps Record-Breaking Arena Music Tour in Chandigarh",
            "DOSANJH",
            "Punjabi pop star Diljit Dosanjh closed his landmark arena tour before a roaring hometown crowd in Chandigarh, blending high-energy bhangra anthems with stripped-back acoustic ballads. Production crews erected a rotating circular stage with synchronized pyrotechnics and live dhol ensembles visible from every tier of the stadium. Music industry trackers noted unprecedented merchandise demand and multilingual singalongs across twelve cities. Backstage hospitality featured copper vessels filled with chilled rosewater lassi.",
        ),
        (
            "Cannes Jury Honors Independent Marathi Cinema Debut With Standing Ovation",
            "CANNES",
            "An independent Marathi feature directed by a first-time filmmaker earned a six-minute standing ovation and special jury mention at the Cannes Film Festival showcase. Shot on a modest budget in rural Konkan villages using natural monsoon light, the drama follows two sisters restoring an abandoned lighthouse library. Festival programmers praised its patient pacing, understated humor, and lyrical soundscape of rain and coastal winds. Copies of the screenplay were bound in hand-woven khadi linen for distribution.",
        ),
        (
            "Padukone Launches Design Fellowship Supporting Young Costume Artisans",
            "PADUKONE",
            "Screen actor Deepika Padukone unveiled a national creative fellowship aimed at mentoring young costume designers, handloom weavers, and theatrical prop makers across India. Twenty selected fellows will receive stipends to apprentice inside regional textile clusters and historical cinema workshops over nine months. Cultural commentators welcomed the initiative as a timely bridge between heritage craftsmanship and contemporary screen storytelling. Each studio toolkit includes brass embroidery needles crafted in Jaipur.",
        ),
        (
            "Pixar Animators Host Storytelling Masterclass at Mumbai Film Festival",
            "PIXAR",
            "Veteran animators from Pixar Animation Studios led a packed storytelling workshop during the Mumbai Film Festival, breaking down early charcoal storyboards and character arcs. Speakers demonstrated how subtle eyebrow movement and silhouette clarity communicate emotion before a single line of dialogue is recorded. Local independent studios presented short animated folk tales inspired by regional puppetry traditions. Attendees sketched concepts inside pocket notebooks stamped with an origami crane emblem.",
        ),
    ],
    "current_affairs": [
        (
            "Reserve Bank Holds Benchmark Interest Rate Steady Amid Resilient Growth",
            "INFLATION",
            "The central bank monetary policy committee voted to keep the benchmark repo rate unchanged while signaling cautious vigilance over seasonal food inflation pressures. Governor remarks emphasized steady domestic manufacturing expansion, healthy banking liquidity, and resilient urban service demand across the current fiscal quarter. Bond yields eased slightly following the announcement as economists revised full-year growth projections upward by twenty basis points. Policy briefings took place inside the teak-paneled Mint Road boardroom.",
        ),
        (
            "Parliament Debates Landmark Digital Privacy and Data Governance Bill",
            "PRIVACY",
            "Lawmakers in Parliament opened detailed clause-by-clause debate on an updated digital privacy framework aimed at strengthening citizen consent and corporate data accountability. Committee members proposed clearer breach notification timelines and independent technical audits for large cloud platforms handling health or financial records. Industry associations welcomed uniform compliance rules while requesting reasonable transition periods for smaller startups. Printed legislative drafts carried embossed saffron bookmarks for committee chairs.",
        ),
        (
            "Bengaluru Semiconductor Startup Raises Capital for Edge AI Chips",
            "CHIPSET",
            "A Bengaluru-based hardware startup secured fresh venture financing to manufacture energy-efficient edge silicon tailored for agricultural sensors and factory robotics. Founders demonstrated a prototype microcontroller capable of running local speech and vision models while drawing less power than a wristwatch. Global foundry partners agreed to allocate pilot wafer capacity for commercial sampling early next year. Engineers celebrated the milestone by gifting miniature ceramic wafers baked in Indiranagar.",
        ),
        (
            "New Delhi Hosts Clean Hydrogen Summit With European Energy Ministers",
            "HYDROGEN",
            "Energy ministers from twelve nations gathered in New Delhi to sign joint research corridors focused on green hydrogen production and port bunkering infrastructure. Delegates toured modular electrolyzer facilities powered by desert solar arrays and discussed standardized safety certifications for maritime export terminals. Policy analysts noted that lower renewable tariffs could make industrial steel decarbonization commercially viable within five years. Conference badges were woven from biodegradable banana fiber.",
        ),
        (
            "Infosys Expands Sovereign Cloud Engineering Centers Across Tier-Two Cities",
            "INFOSYS",
            "Technology services leader Infosys announced plans to open three sovereign cloud engineering hubs in Coimbatore, Jaipur, and Bhubaneswar over the next eighteen months. Executives cited strong local engineering talent and lower urban congestion as key drivers for decentralizing advanced cybersecurity and enterprise software teams. Municipal authorities pledged upgraded metro links and green campus zoning to support incoming graduates. Newly commissioned campuses feature rainwater granite courtyards.",
        ),
        (
            "Railways Introduce High-Speed Freight Corridor Linking Western Ports",
            "CORRIDOR",
            "Indian Railways inaugurated an electrified double-stack freight corridor connecting inland manufacturing clusters with deepwater container terminals along the western coast. Logistics operators reported that transit times for textile and automotive exports fell by nearly forty percent during initial trial runs. Transport planners emphasized lower diesel consumption and automated signaling upgrades that allow heavier trains to run at higher frequencies. Inaugural locomotive cabs carried garlands of jasmine blossoms.",
        ),
        (
            "Startup Policy Simplifies Patent Filing for University Research Labs",
            "PATENT",
            "The commerce ministry unveiled streamlined intellectual property rules cutting patent examination fees by half for university incubators and deep-tech student founders. Examiners will offer fast-track technical feedback within ninety days for filings covering medical diagnostics, battery chemistry, and water desalination. Academic directors predicted stronger commercialization of public laboratory breakthroughs across regional engineering institutes. Application portals adopted an emerald verification seal.",
        ),
        (
            "Solar Grid Storage Auction Achieves Record Low Tariff in Rajasthan",
            "TARIFF",
            "State utility regulators awarded contracts for four gigawatts of solar-plus-battery storage in western Rajasthan at a record low peak-power tariff. Project developers will deploy lithium-iron-phosphate battery containers alongside utility-scale inverters to supply evening electricity after sunset. Energy economists noted that falling cell prices now make dispatchable renewable capacity cheaper than new imported coal plants. Substation engineers celebrated with warm saffron milk.",
        ),
        (
            "Supreme Court Directs States to Standardize Municipal Air Quality Sensors",
            "SENSORS",
            "The Supreme Court ordered metropolitan pollution boards to calibrate and publish real-time hourly readings from standardized air quality sensors across major industrial corridors. Justices emphasized transparent public dashboards so schools and municipal clinics can issue timely health advisories during winter inversion episodes. Environmental scientists welcomed uniform reference instrumentation to eliminate gaps between neighboring monitoring stations. Hearing transcripts referenced brass calibration cylinders.",
        ),
    ],
}


class MockNewsSource:
    """Deterministic multi-day offline news provider for CI and dry runs."""

    name = "mock"

    def fetch_topic(
        self, news_date: str, topic: Topic, articles_count: int = 20
    ) -> list[Article]:
        templates = _MOCK_TEMPLATES[topic]
        date_tag = hashlib.sha256(news_date.encode("utf-8")).hexdigest()[:6]
        topic_context = {
            "sports": (
                "Regional sports federations and broadcasters noted strong fan engagement throughout "
                "the afternoon session, with analytics teams tracking player workload, tactical "
                "formations, and fitness recovery metrics ahead of the upcoming knockout calendar. "
                "Ticket counters reported brisk demand across metropolitan venues as supporters "
                "queued early to catch live training drills and pre-match interviews with senior coaches. "
                "Organizers also confirmed upgraded floodlight arrays, expanded youth training clinics, "
                "and standardized match-ball telemetry across participating stadiums for the remainder of the season."
            ),
            "entertainment": (
                "Cultural critics and independent exhibitors highlighted growing audience appetite for "
                "regional storytelling, restored theatrical formats, and acoustic live performances "
                "across major Indian cities this season. Production houses confirmed wider subtitle "
                "releases alongside archival behind-the-scenes documentaries showcasing craftspeople, "
                "sound designers, and costume researchers working behind major studio productions. "
                "Festival curators added extra late-evening screenings and panel discussions to accommodate "
                "sold-out student passes and visiting international programmers throughout the weekend. "
                "Streaming platforms and regional theater chains also announced collaborative restoration "
                "grants aimed at preserving classic celluloid reels, folk music recordings, and oral "
                "histories from veteran technicians across Mumbai, Chennai, Kolkata, and Hyderabad."
            ),
            "current_affairs": (
                "Policy researchers and industry chambers emphasized steady execution timelines, "
                "transparent public reporting, and coordinated investments between state agencies and "
                "domestic engineering firms during the quarterly review. Analysts added that regional "
                "supply chains and digital infrastructure upgrades remain central priorities for "
                "sustained productivity gains across manufacturing and public services over the coming year. "
                "State officials scheduled follow-up technical consultations with municipal planners, "
                "export councils, and academic laboratories to publish open quarterly compliance benchmarks. "
                "Parliamentary briefing notes further underscored long-term capital allocation toward "
                "clean energy grids, semiconductor fabrication talent, and resilient urban logistics "
                "corridors linking port terminals with inland industrial parks."
            ),
        }[topic]
        articles: list[Article] = []
        for idx, (title, _anchor, body) in enumerate(templates[:articles_count]):
            url = f"https://mocknews.example/{news_date}/{topic}/{idx}-{date_tag}"
            full_body = f"{body} {topic_context} (Dispatch {news_date} ref {date_tag}-{idx})."
            articles.append(
                Article(
                    id=_make_article_id(url),
                    topic=topic,
                    title=title,
                    url=url,
                    published_date=news_date,
                    body=full_body,
                )
            )
        return articles
