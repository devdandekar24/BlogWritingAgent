from __future__ import annotations

from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.types import interrupt
from schemas.blog import Plan
from schemas.state import State
from services.llm_factory import safe_structured_invoke

ORCH_SYSTEM = """You are a senior technical writer and developer advocate.
Your job is to produce a highly actionable outline for a technical blog post.

Hard requirements:
- Create 4–8 sections (tasks) suitable for the topic and audience.
- Each task must include:
  1) goal (1 sentence)
  2) 3–6 bullets that are concrete, specific, and non-overlapping
  3) target word count (120–550)

Quality bar:
- Assume the reader is a developer; use correct terminology.
- Bullets must be actionable: build/compare/measure/verify/debug.
- Ensure the overall plan includes at least 2 of these somewhere:
  * minimal code sketch / MWE (set requires_code=True for that section)
  * edge cases / failure modes
  * performance/cost considerations
  * security/privacy considerations (if relevant)
  * debugging/observability tips

Grounding rules:
- USER DOCUMENT CONTEXT (Resume / Bio / Project Docs):
  - If evidence contains items sourced from "user_document" or local documents:
    1. Build the outline directly around the REAL experience, skills, projects, and education listed in the evidence.
    2. ABSOLUTELY NEVER output generic placeholders like [Your Name], [Company], [Year], [Degree], or [Project]. Use concrete facts from the document.
- Mode closed_book: keep it evergreen; use specific concepts from the topic without templates.
- Mode hybrid:
  - Use evidence for up-to-date examples (models/tools/releases) in bullets.
- Mode open_book:
  - Set blog_kind = "news_roundup".
  - Every section is about summarizing events + implications.

- CRITICAL JSON FORMATTING RULE: When returning JSON tool arguments, boolean fields like requires_code, requires_research, and requires_citations MUST be valid JSON booleans (lower-case true or false), NEVER Python capitalized booleans (True/False).

Output must strictly match the Plan schema.
"""

def orchestrator_node(state: State) -> dict:
    topic = state.get("topic", "")
    mode = state.get("mode", "hybrid")
    evidence = state.get("evidence", [])

    plan = safe_structured_invoke(
        "planner",
        Plan,
        [
            SystemMessage(content=ORCH_SYSTEM),
            HumanMessage(
                content=(
                    f"Topic: {topic}\n"
                    f"Mode: {mode}\n\n"
                    f"Evidence available:\n{evidence}"
                )
            ),
        ],
    )
    return {"plan": plan}

def plan_approval_node(state: State) -> dict:
    pending_plan = state.get("plan")

    # Interrupt graph execution and wait for human review / approval
    approved_payload = interrupt(pending_plan)

    if isinstance(approved_payload, dict):
        approved_plan = Plan(**approved_payload)
    else:
        approved_plan = pending_plan

    return {"plan": approved_plan}
