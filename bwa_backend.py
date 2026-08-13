from __future__ import annotations

import os
import sys

# Auto-inject project virtualenv site-packages if running from global python environment
_v_site = os.path.join(os.path.dirname(os.path.abspath(__file__)), "myenv", "Lib", "site-packages")
if os.path.exists(_v_site) and _v_site not in sys.path:
    sys.path.insert(0, _v_site)

"""
Blog Writer Backend - Main Entry Point
Modularized & Refactored
"""

from schemas import (
    Task,
    Plan,
    EvidenceItem,
    RouterDecision,
    EvidencePack,
    ImageSpec,
    ImageOnlyPlan,
    VisualSpec,
    VisualPlan,
    EditIntent,
    SectionEditPayload,
    State,
)
from services import (
    get_rotated_llm,
    safe_invoke,
    safe_structured_invoke,
    stream_invoke,
    tavily_search,
    generate_image_bytes,
    format_mermaid_markdown,
    clean_mermaid_code,
    DatabaseService,
    RAGService,
)
from agents import (
    router_node,
    research_node,
    orchestrator_node,
    plan_approval_node,
    fanout,
    worker_node,
    reducer_subgraph,
    process_blog_edit as run_edit,
    stream_edit,
)
from graph import app, run_initial, resume_with_approved_plan

__all__ = [
    "app",
    "run_initial",
    "resume_with_approved_plan",
    "run_edit",
    "stream_edit",
    "DatabaseService",
    "RAGService",
    "clean_mermaid_code",
]
