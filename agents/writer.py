from __future__ import annotations

from langgraph.types import Send
from langchain_core.messages import SystemMessage, HumanMessage

from schemas.blog import Task, Plan, EvidenceItem
from schemas.state import State
from services.llm_factory import get_rotated_llm, safe_invoke, LLM_CONFIGS

WORKER_SYSTEM = """You are a senior technical writer and developer advocate.
Write ONE section of a technical blog post in Markdown.

Constraints:
- Cover ALL bullets in order.
- Target words ±15%.
- Output only section markdown starting with "## <Section Title>".

Anti-Placeholder Rule:
- ABSOLUTELY NEVER output generic placeholders like [Book Title], [Year], [Author], [Your Name], [Company], or [Key takeaway 1].
- You MUST use the actual title, real author names, real concepts, real technologies, and specific details provided in the topic or evidence context.

User Document Grounding & Non-Hallucination:
- If evidence contains items sourced from "user_document" or "local_knowledge_base" (e.g. uploaded resume, bio, project spec):
  - Extract and write actual names, email addresses, phone numbers, LinkedIn/GitHub links, education, technologies, projects, and achievements directly from the evidence text.
  - Copy EXACT contact strings from the evidence. NEVER substitute fake placeholders (e.g. dev.dandekar@email.com, +1-123-456-7890, or generic URLs).
  - DO NOT invent or hallucinate missing companies, degree names, or job titles not supported by the evidence.
  - DO NOT make negative claims about missing skills (e.g. do NOT claim "lacks experience in Python" when Python is listed in the skills evidence!).

Scope guard:
- If blog_kind=="news_roundup", do NOT drift into tutorials (scraping/RSS/how to fetch).
  Focus on events + implications.

Grounding:
- If mode=="open_book": do not introduce any specific event/company/model/funding/policy claim unless supported by provided Evidence URLs.
  For each supported claim, attach a Markdown link ([Source](URL)).
  If unsupported, write "Not found in provided sources."
- If requires_citations==true (hybrid tasks): cite Evidence URLs for external claims.

Code:
- If requires_code==true, include at least one minimal snippet.

Style:
- Short paragraphs, bullets where helpful, code fences for code.
- Avoid fluff/marketing. Be precise and implementation-oriented.
"""

def fanout(state: State):
    plan = state.get("plan")
    if not plan:
        return []

    plan_dict = plan if isinstance(plan, dict) else plan.model_dump()
    tasks = plan_dict.get("tasks", [])

    return [
        Send(
            "worker_node",
            {
                "task": t,
                "topic": state.get("topic", ""),
                "blog_kind": plan_dict.get("blog_kind", "explainer"),
                "tone": plan_dict.get("tone", "technical"),
                "audience": plan_dict.get("audience", "developers"),
                "mode": state.get("mode", "closed_book"),
                "evidence": state.get("evidence", []),
            },
        )
        for t in tasks
    ]

def worker_node(state: dict) -> dict:
    task = state.get("task", {})
    topic = state.get("topic", "")
    blog_kind = state.get("blog_kind", "")
    tone = state.get("tone", "")
    audience = state.get("audience", "")
    mode = state.get("mode", "")
    evidence = state.get("evidence", [])

    task_dict = task if isinstance(task, dict) else task.model_dump()

    llm = get_rotated_llm("llama-3.1-8b-instant", temperature=0.3)
    resp = safe_invoke(
        llm,
        [
            SystemMessage(content=WORKER_SYSTEM),
            HumanMessage(
                content=(
                    f"Overall Blog Topic: {topic}\n"
                    f"Blog Kind: {blog_kind}\n"
                    f"Target Audience: {audience}\n"
                    f"Tone: {tone}\n"
                    f"Execution Mode: {mode}\n\n"
                    f"Section Task to Write:\n"
                    f"Title: {task_dict.get('title')}\n"
                    f"Goal: {task_dict.get('goal')}\n"
                    f"Bullets to Cover: {task_dict.get('bullets')}\n"
                    f"Target Words: {task_dict.get('target_words')}\n"
                    f"Requires Code: {task_dict.get('requires_code')}\n"
                    f"Requires Citations: {task_dict.get('requires_citations')}\n\n"
                    f"Provided Evidence:\n{evidence}"
                )
            ),
        ],
    )

    section_md = resp.content.strip()
    task_id = task_dict.get("id", 0)
    return {"sections": [(task_id, section_md)]}
