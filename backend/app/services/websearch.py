import asyncio
import hashlib
import json
import logging

from app.config import settings
from app.redis_client import get_redis

logger = logging.getLogger(__name__)


def _ddg_search(query: str, max_results: int) -> list[dict]:
    try:
        from ddgs import DDGS  # newer package name
    except ImportError:
        from duckduckgo_search import DDGS  # legacy name

    with DDGS() as d:
        return list(d.text(query, max_results=max_results))


async def web_search(query: str, max_results: int = 5) -> list[dict]:
    """Returns [{title, url, content}]. Cached in Redis (per provider)."""
    provider = "tavily" if settings.tavily_api_key else "ddg"
    r = get_redis()
    key = f"search:{provider}:" + hashlib.sha1(f"{query}|{max_results}".encode()).hexdigest()
    cached = await r.get(key)
    if cached:
        logger.info("Web search cache hit (%s): %r", provider, query)
        return json.loads(cached)

    items: list[dict] = []
    try:
        if provider == "tavily":
            from tavily import AsyncTavilyClient

            client = AsyncTavilyClient(api_key=settings.tavily_api_key)
            res = await client.search(query=query, max_results=max_results, search_depth="basic")
            items = [
                {"title": x.get("title", ""), "url": x.get("url", ""), "content": x.get("content", "")}
                for x in res.get("results", [])
            ]
        else:
            raw = await asyncio.to_thread(_ddg_search, query, max_results)
            items = [
                {"title": x.get("title", ""), "url": x.get("href", ""), "content": x.get("body", "")}
                for x in raw
            ]
    except Exception:
        logger.exception("Web search failed for %r (%s)", query, provider)
        return []

    print(f"WEBSEARCH [{provider}] {query!r} -> {len(items)} results")
    for it in items:
        print("   -", it["title"][:60], "|", it["url"][:70])

    if items:
        await r.set(key, json.dumps(items), ex=settings.web_search_cache_ttl)
    return items