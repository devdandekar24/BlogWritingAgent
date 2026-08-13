from __future__ import annotations

import os
from datetime import date
from typing import List, Optional
from langchain_community.tools.tavily_search import TavilySearchResults

def tavily_search(query: str, max_results: int = 5) -> List[dict]:
    """Execute a web search using TavilySearchResults."""
    if not os.getenv("TAVILY_API_KEY"):
        return []
    try:
        tool = TavilySearchResults(max_results=max_results)
        results = tool.invoke({"query": query})

        normalized: List[dict] = []
        for r in results or []:
            normalized.append(
                {
                    "title": r.get("title") or "",
                    "url": r.get("url") or "",
                    "snippet": r.get("content") or r.get("snippet") or "",
                    "published_at": r.get("published_date") or r.get("published_at"),
                    "source": r.get("source"),
                }
            )
        return normalized
    except Exception:
        return []

def iso_to_date(s: Optional[str]) -> Optional[date]:
    """Parse an ISO date string to a date object safely."""
    if not s:
        return None
    try:
        return date.fromisoformat(s[:10])
    except Exception:
        return None
