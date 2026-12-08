"""Small, bounded SerpApi Google search client for public web information."""

import json
import logging
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen

from config import SERPAPI_API_KEY

logger = logging.getLogger(__name__)


class WebSearchError(RuntimeError):
    """Raised when SerpApi cannot complete a web search."""


class SerpApiWebSearchService:
    """Search public web results without fetching arbitrary pages."""

    ENDPOINT = "https://serpapi.com/search.json"
    MAX_QUERY_CHARS = 400
    DEFAULT_RESULT_COUNT = 5

    def __init__(self, api_key: str | None = None, result_count: int = DEFAULT_RESULT_COUNT):
        self.api_key = (api_key if api_key is not None else SERPAPI_API_KEY).strip()
        self.result_count = max(1, min(int(result_count), 5))

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def search(self, query: str) -> list[dict[str, str]]:
        """Return a few ranked results with title, URL, snippet and date if present."""
        if not self.configured:
            logger.warning("SerpApi search skipped: API key is not configured")
            print("[SerpApi] Search skipped: SERPAPI_API_KEY is not configured.")
            raise WebSearchError("SerpApi is not configured. Set SERPAPI_API_KEY in .env.")
        query = " ".join(str(query).split())[:self.MAX_QUERY_CHARS]
        if not query:
            logger.info("SerpApi search skipped: query is empty")
            print("[SerpApi] Search skipped: query is empty.")
            return []

        # The key is deliberately excluded from all log/print messages.
        logger.info("SerpApi request: engine=google, query=%r, max_results=%d", query, self.result_count)
        print(f"[SerpApi] Search query: {query}")
        print(f"[SerpApi] Requesting up to {self.result_count} Google results.")

        params = urlencode({
            "engine": "google",
            "q": query,
            "api_key": self.api_key,
            "num": self.result_count,
        })
        request = Request(
            f"{self.ENDPOINT}?{params}",
            headers={"Accept": "application/json", "User-Agent": "HybridRAGChatbot/1.0"},
        )
        try:
            with urlopen(request, timeout=12) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            # Do not expose the request URL because it contains the API key.
            logger.warning("SerpApi request failed with HTTP status %d", exc.code)
            print(f"[SerpApi] Request failed with HTTP status {exc.code}.")
            raise WebSearchError(f"SerpApi returned HTTP {exc.code}.") from exc
        except (URLError, TimeoutError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            logger.warning("SerpApi request/network response failed: %s", type(exc).__name__)
            print(f"[SerpApi] Request failed: {type(exc).__name__}.")
            raise WebSearchError("SerpApi could not be reached or returned invalid data.") from exc

        if not isinstance(payload, dict):
            logger.warning("SerpApi returned an unexpected JSON payload type: %s", type(payload).__name__)
            print("[SerpApi] Response was not a JSON object.")
            raise WebSearchError("SerpApi returned an unexpected response format.")

        if payload.get("error"):
            # SerpApi errors may contain request details; never include credentials.
            logger.warning("SerpApi returned an API error")
            print("[SerpApi] API returned an error (check key, quota, and request settings).")
            raise WebSearchError("SerpApi reported a search error or quota/configuration issue.")

        organic_results = payload.get("organic_results", [])
        if not isinstance(organic_results, list):
            organic_results = []
        logger.info("SerpApi returned %d organic result(s)", len(organic_results))
        print(f"[SerpApi] Received {len(organic_results)} organic result(s).")
        results = []
        for item in organic_results[:self.result_count]:
            if not isinstance(item, dict):
                continue
            url = str(item.get("link", "")).strip()
            title = str(item.get("title", "")).strip()
            if (
                not url
                or urlparse(url).scheme.casefold() not in {"http", "https"}
                or not urlparse(url).netloc
                or not title
            ):
                continue
            results.append({
                "title": title[:300],
                "url": url[:2000],
                "snippet": str(item.get("snippet", "")).strip()[:2000],
                "date": str(item.get("date") or item.get("date_utc") or "").strip()[:100],
            })
        logger.info("SerpApi accepted %d result(s) with valid HTTP(S) URLs", len(results))
        for index, item in enumerate(results, start=1):
            snippet = item["snippet"] or "(no snippet provided)"
            print(
                f"[SerpApi] Result {index}: {item['title']}\n"
                f"  URL: {item['url']}\n"
                f"  Date: {item['date'] or 'not provided'}\n"
                f"  Snippet: {snippet[:600]}"
            )
            logger.debug(
                "SerpApi result %d: title=%r, url=%s, date=%r, snippet=%r",
                index, item["title"], item["url"], item["date"], item["snippet"][:600],
            )
        return results
