from __future__ import annotations

import re
from typing import List, Optional
from langchain_core.messages import SystemMessage, HumanMessage

from schemas.blog import RouterDecision
from schemas.state import State
from services.llm_factory import safe_structured_invoke
from services.rag_service import RAGService

ROUTER_SYSTEM = """You are an intent and research router for an AI technical blog engine.

Analyze the user's blog topic/request and decide:

1. mode:
   - closed_book: Evergreen technical concepts (e.g., "What is a binary tree", "Why clean code matters", "How Docker works").
   - hybrid: Evergreen but benefits from real-world tools, models, or fresh examples.
   - open_book: Volatile recent events, weekly roundups, rankings, pricing, policy.

2. needs_research:
   - true if external web search is helpful/required for up-to-date facts.
   - false if the topic is purely conceptual closed_book with zero web dependency.

3. queries:
   - Output 2-5 high-signal search queries.

Rules:
- If the prompt mentions "me", "my resume", "my experience", "my projects", "attached", "uploaded", or a book title, ensure needs_research=true.
"""

def router_node(state: State) -> dict:
    topic = state.get("topic", "")
    user_id = state.get("user_id")
    conversation_id = state.get("conversation_id")

    # 1. Check if user has uploaded documents for this current conversation
    user_docs = []
    try:
        if conversation_id:
            user_docs = RAGService.list_documents(conversation_id=conversation_id)
        elif user_id:
            user_docs = RAGService.list_documents(user_id=user_id)
    except Exception:
        user_docs = []

    has_user_documents = len(user_docs) > 0

    # 2. Check for document/resume intent in prompt
    topic_lower = topic.lower()
    doc_keywords = ["resume", "cv", "about me", "my experience", "my projects", "attached", "uploaded", "my background", "my bio", "my skills", "document", "pdf", "book", "my work", "nice guy", "mars", "venus", "attention is all you need"]
    has_doc_keyword = any(kw in topic_lower for kw in doc_keywords)
    doc_filename_match = any(doc['filename'].lower().replace('.pdf', '').replace('.txt', '') in topic_lower for doc in user_docs)

    requires_doc_rag = has_user_documents and (has_doc_keyword or doc_filename_match)

    # 3. LLM Router Decision
    decision = safe_structured_invoke(
        "router",
        RouterDecision,
        [
            SystemMessage(content=ROUTER_SYSTEM),
            HumanMessage(content=f"Topic: {topic}\nUser Documents Attached to Chat: {has_user_documents}"),
        ],
    )

    mode = decision.mode if hasattr(decision, "mode") else "hybrid"
    if mode == "open_book":
        recency_days = 7
    elif mode == "hybrid":
        recency_days = 45
    else:
        recency_days = 3650

    # Web search is required if mode is open_book or decision.needs_research is True
    needs_web = (mode in ("open_book", "hybrid")) and (decision.needs_research if hasattr(decision, "needs_research") else True)
    
    # RAG/Web research node runs ONLY if web research or document RAG is actually required
    needs_research = needs_web or requires_doc_rag

    queries = decision.queries if hasattr(decision, "queries") and decision.queries else [topic]

    return {
        "user_id": user_id,
        "conversation_id": conversation_id,
        "has_user_documents": has_user_documents,
        "requires_doc_rag": requires_doc_rag,
        "needs_research": needs_research,
        "mode": mode,
        "queries": queries,
        "recency_days": recency_days,
    }

def route_next(state: State) -> str:
    if state.get("needs_research", False) or state.get("requires_doc_rag", False):
        return "research"
    return "orchestrator"
