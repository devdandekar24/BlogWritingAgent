from __future__ import annotations

from datetime import date, timedelta
from typing import List
from langchain_core.messages import SystemMessage, HumanMessage

from schemas.blog import EvidencePack, EvidenceItem
from schemas.state import State
from services.llm_factory import safe_structured_invoke
from services.research_service import tavily_search, iso_to_date
from services.rag_service import RAGService

RESEARCH_SYSTEM = """You are a research synthesizer for technical writing.

Given raw web search results, produce a deduplicated list of EvidenceItem objects.

Rules:
- Only include items with a non-empty url.
- Prefer relevant + authoritative sources (company blogs, docs, reputable outlets).
- If a published date is explicitly present in the result payload, keep it as YYYY-MM-DD.
  If missing or unclear, set published_at=null. Do NOT guess.
- Keep snippets short.
- Deduplicate by URL.
"""

def research_node(state: State) -> dict:
    topic = state.get("topic", "")
    queries = (state.get("queries") or [])[:3]
    user_id = state.get("user_id")
    conversation_id = state.get("conversation_id")
    has_user_documents = state.get("has_user_documents", False)
    requires_doc_rag = state.get("requires_doc_rag", False)
    mode = state.get("mode", "hybrid")
    max_results = 3

    # 1. Fetch Current Chat Document Knowledge via ChromaDB + TF-IDF RAG
    local_evidence: List[EvidenceItem] = []
    if conversation_id or user_id:
        try:
            # Query-based RAG search scoped to current chat / user
            rag_query = f"{topic} " + " ".join(queries[:2])
            kb_items = RAGService.query_knowledge_base(rag_query, user_id=user_id, conversation_id=conversation_id, top_k=6)
            local_evidence.extend(kb_items)

            # Document Overview Fallback: Inject document summary/overview of docs attached to THIS conversation
            user_docs = RAGService.list_documents(user_id=user_id, conversation_id=conversation_id)
            if user_docs:
                for doc in user_docs[:3]:
                    already_present = any(doc['filename'] in e.title for e in local_evidence)
                    if not already_present:
                        overview_snippet = doc["content"][:1200]
                        local_evidence.append(
                            EvidenceItem(
                                title=f"[User Doc] {doc['filename']}",
                                url=f"file://knowledge_base/{doc['filename']}",
                                snippet=overview_snippet,
                                source="user_document",
                            )
                        )
        except Exception as e:
            print(f"RAG Retrieval Notice: {e}")

    # 2. Fetch External Web Search Evidence via Tavily (only if topic requires web facts and isn't purely personal doc RAG)
    web_evidence: List[EvidenceItem] = []
    should_search_web = (mode in ("open_book", "hybrid")) and (not requires_doc_rag or len(local_evidence) == 0)

    if should_search_web and queries:
        raw_results: List[dict] = []
        for q in queries:
            res = tavily_search(q, max_results=max_results)
            for item in res:
                if isinstance(item, dict):
                    content = item.get("snippet") or item.get("content") or ""
                    item["snippet"] = content[:250]
                    raw_results.append(item)

        if raw_results:
            try:
                pack = safe_structured_invoke(
                    "research",
                    EvidencePack,
                    [
                        SystemMessage(content=RESEARCH_SYSTEM),
                        HumanMessage(
                            content=(
                                f"Topic: {topic}\n\n"
                                f"Raw Search Results:\n{raw_results}"
                            )
                        ),
                    ],
                )
                web_evidence = pack.evidence if hasattr(pack, "evidence") else []
            except Exception:
                web_evidence = []

    # Combine current chat document evidence (prioritized first) + external web evidence
    combined_evidence = local_evidence + web_evidence
    return {"evidence": combined_evidence}
