from __future__ import annotations

import operator
from typing import TypedDict, List, Optional, Annotated
from schemas.blog import Plan, EvidenceItem

class State(TypedDict):
    topic: str
    user_id: Optional[str]
    conversation_id: Optional[str]
    has_user_documents: Optional[bool]

    # routing / research
    mode: str
    needs_research: bool
    requires_doc_rag: bool
    queries: List[str]
    evidence: List[EvidenceItem]
    plan: Optional[Plan]

    # recency
    as_of: str
    recency_days: int

    # workers
    sections: Annotated[List[tuple[int, str]], operator.add]  # (task_id, section_md)

    # reducer/image
    merged_md: str
    md_with_placeholders: str
    image_specs: List[dict]

    final: str
