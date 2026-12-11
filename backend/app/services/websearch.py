import asyncio
import hashlib
import json
import logging
import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from app.config import settings
from app.redis_client import get_redis

logger = logging.getLogger(__name__)

# ---------------- official sources for legal / regulatory questions ----------------
_LEGAL = re.compile(
    r"\b(act|acts|regulation|regulations|directive|law|laws|legislation|legal|statute|bill|ordinance|"
    r"compliance|obligations?|prohibitions?|ban|enforcement|regulator\w*|gazette|official journal|"
    r"executive order|rulemaking|gdpr|dsa|dma|nis2|dora|court|ruling|judgment|official statistics?)\b",
    re.IGNORECASE,
)

# Checked in order; the first jurisdiction whose pattern matches supplies the official domains.
# Each jurisdiction has tiers: the legal text and the executive come first; the next tier is only
# searched when the first finds fewer than MIN_OFFICIAL results.
OFFICIAL_DOMAINS: list[tuple[re.Pattern, list[list[str]]]] = [
    (
        re.compile(r"\b(eu|e\.u\.|european|europe|commission|eur-lex|brussels|gdpr|dsa|dma|nis2|dora|ai act)\b", re.I),
        [
            ["eur-lex.europa.eu", "commission.europa.eu", "digital-strategy.ec.europa.eu", "ec.europa.eu"],
            ["europarl.europa.eu", "consilium.europa.eu"],
        ],
    ),
    (re.compile(r"\b(uk|united kingdom|britain|british|england|scotland|wales)\b", re.I),
     [["legislation.gov.uk", "gov.uk"], ["parliament.uk"]]),
    # Case-sensitive "US", so the pronoun "us" does not count.
    (re.compile(r"\b(US|U\.S\.|USA)\b|\b(?i:united states|federal|congress)\b"),
     [["federalregister.gov", "ecfr.gov", "whitehouse.gov"], ["congress.gov"]]),
    (re.compile(r"\b(india|indian)\b", re.I),
     [["egazette.gov.in", "indiacode.nic.in", "meity.gov.in"], ["pib.gov.in"]]),
]
MIN_OFFICIAL = 2

# Instructions the planner sometimes appends to a task ("Please check official sources ...") hurt search.
_INSTRUCTION = re.compile(r"(?:^|(?<=[.?!]))\s*(please|make sure|be sure|use|check|include|focus on)\b[^.?!]*[.?!]?", re.I)


def official_tiers(text: str) -> list[list[str]]:
    """Tiers of official domains for a legal or regulatory question; empty for anything else."""
    if not _LEGAL.search(text):
        return []
    return next((tiers for rx, tiers in OFFICIAL_DOMAINS if rx.search(text)), [])


def official_domains(text: str) -> list[str]:
    return [d for tier in official_tiers(text) for d in tier]


def is_official(url: str, domains: list[str] | None = None) -> bool:
    host = (urlsplit(url).hostname or "").lower()
    pool = domains if domains is not None else [d for _, tiers in OFFICIAL_DOMAINS for t in tiers for d in t]
    return any(host == d or host.endswith("." + d) for d in pool)


def search_query(text: str) -> str:
    """Drop instruction sentences, keeping the question itself."""
    cleaned = _INSTRUCTION.sub(" ", text).strip()
    return re.sub(r"\s+", " ", cleaned) or text


def normalize_url(url: str) -> str:
    """Drop cache-busting and tracking parameters, so the same page is not cited twice."""
    parts = urlsplit(url)
    query = [(k, v) for k, v in parse_qsl(parts.query) if not (k == "_cb" or k.startswith("utm_"))]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), ""))


# ---------------- providers ----------------
def _ddg_search(query: str, max_results: int) -> list[dict]:
    try:
        from ddgs import DDGS  # current package name
    except ImportError:
        from duckduckgo_search import DDGS  # legacy name

    with DDGS() as d:
        return list(d.text(query, max_results=max_results))


async def _tavily(query: str, max_results: int, domains: list[str] | None = None) -> list[dict]:
    from tavily import AsyncTavilyClient

    client = AsyncTavilyClient(api_key=settings.tavily_api_key)
    kwargs = {"include_domains": domains} if domains else {}
    res = await client.search(query=query, max_results=max_results, search_depth="basic", **kwargs)
    return [
        {"title": x.get("title", ""), "url": x.get("url", ""), "content": x.get("content", "")}
        for x in res.get("results", [])
    ]


async def _ddg(query: str, max_results: int, domains: list[str] | None = None) -> list[dict]:
    if domains:
        query = f"{query} (" + " OR ".join(f"site:{d}" for d in domains) + ")"
    raw = await asyncio.to_thread(_ddg_search, query, max_results)
    return [
        {"title": x.get("title", ""), "url": x.get("href", ""), "content": x.get("body", "")}
        for x in raw
    ]


async def _search(query: str, max_results: int, domains: list[str] | None = None) -> list[dict]:
    """One search: Tavily first (if configured), DuckDuckGo as fallback. Cached in Redis per provider."""
    providers = (["tavily"] if settings.tavily_api_key else []) + ["ddg"]
    r = get_redis()
    scope = ",".join(domains or [])

    for provider in providers:
        key = f"search:{provider}:" + hashlib.sha1(f"{query}|{max_results}|{scope}".encode()).hexdigest()
        cached = await r.get(key)
        if cached:
            logger.info("Web search cache hit (%s): %r", provider, query)
            return json.loads(cached)

        try:
            items = await (_tavily if provider == "tavily" else _ddg)(query, max_results, domains)
        except Exception:
            logger.exception("Web search failed for %r (%s)", query, provider)
            continue

        if domains:  # a provider may ignore the restriction; keep only pages that really are official
            items = [it for it in items if is_official(it.get("url", ""), domains)]
        logger.debug("Web search [%s%s] %r -> %d results", provider, " official" if domains else "", query, len(items))
        if items:
            await r.set(key, json.dumps(items), ex=settings.web_search_cache_ttl)
            return items
        logger.warning("Web search [%s] returned no results for %r", provider, query)

    return []


async def web_search(query: str, max_results: int = 5, context: str = "") -> list[dict]:
    """Returns [{title, url, content, official}].

    For legal or regulatory questions (judged on the query plus `context`, the user's original question)
    a second search restricted to official domains (EUR-Lex, the Commission, ...) runs too, using the
    user's own wording, which is usually shorter and more precise than the planner's task text.
    Official results come first. Duplicate pages (same URL apart from tracking parameters) are dropped.
    """
    query = search_query(query)
    tiers = official_tiers(f"{context} {query}")

    async def official() -> list[dict]:
        found: list[dict] = []
        for tier in tiers:
            found += await _search(search_query(context or query), max_results, tier)
            if len(found) >= MIN_OFFICIAL:
                break
        return found

    searches = [official(), _search(query, max_results)] if tiers else [_search(query, max_results)]
    batches = await asyncio.gather(*searches, return_exceptions=True)

    out, seen = [], set()
    for batch in batches:
        if isinstance(batch, BaseException):
            logger.warning("Web search failed for %r: %r", query, batch)
            continue
        for it in batch:
            url = normalize_url(it.get("url", ""))
            if not url or url in seen:
                continue
            seen.add(url)
            out.append({**it, "url": url, "official": is_official(url)})
    return out
