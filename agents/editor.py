from __future__ import annotations

import re
from typing import Tuple, List, Iterator, Optional
from langchain_core.messages import SystemMessage, HumanMessage

from schemas.blog import EditIntent
from services.llm_factory import safe_structured_invoke, get_rotated_llm, safe_invoke, stream_invoke, LLM_CONFIGS

CLASSIFY_INTENT_SYSTEM = """You are an intelligent technical blog editor.
Your task is to analyze a user's edit request on an existing blog draft and determine:
1) The scope of edit required:
   - 'section': Modifying, adding code to, or expanding a single specific section.
   - 'multi_section': Modifying 2 or 3 specific sections.
   - 'global': Changing the tone, target audience, formatting, overall length, or writing style across the entire blog.
   - 'full_regeneration': The user wants a completely new topic or total rewrite from scratch.
2) The exact ## section headings targeted (if applicable).
3) A clear summary of edit instructions.

Be precise. Inspect the existing section headings provided.
"""

SECTION_EDITOR_SYSTEM = """You are a senior technical editor.
Your task is to edit ONE specific section of a blog post based on user instructions.

Rules:
- Preserve the exact section title structure starting with ## <Title>.
- Keep technical depth, citations, and code snippets intact unless explicitly asked to change them.
- Output ONLY the updated section markdown (starting with ## <Title>).
- Do not output preamble or conversational filler.
"""

GLOBAL_EDITOR_SYSTEM = """You are a master technical writer and editor-in-chief.
Your task is to rewrite or refine an entire blog post based on global user instructions (e.g. change tone, simplify audience, reformat).

Rules:
- Retain all core technical accuracy, structure, code snippets, and citations.
- Output the COMPLETE updated markdown document starting with # <Blog Title>.
- Do not output preamble or conversational filler.
"""

def _extract_section(markdown: str, target_heading: str) -> Tuple[str, str, str]:
    """Splits markdown into (before_section, target_section_markdown, after_section)."""
    lines = markdown.splitlines()
    target_start = None
    target_end = None

    clean_target = target_heading.strip().lstrip("#").strip().lower()

    for idx, line in enumerate(lines):
        if line.strip().startswith("## "):
            h_text = line.strip().lstrip("#").strip().lower()
            if clean_target in h_text or h_text in clean_target:
                target_start = idx
                break

    if target_start is None:
        return "", "", markdown

    for idx in range(target_start + 1, len(lines)):
        if lines[idx].strip().startswith("## ") or lines[idx].strip().startswith("# "):
            target_end = idx
            break

    if target_end is None:
        target_end = len(lines)

    before = "\n".join(lines[:target_start]).strip()
    target = "\n".join(lines[target_start:target_end]).strip()
    after = "\n".join(lines[target_end:]).strip()

    return before, target, after

def classify_edit_intent(full_markdown: str, user_instruction: str) -> EditIntent:
    headings = [line.strip() for line in full_markdown.splitlines() if line.strip().startswith("## ")]
    headings_text = "\n".join(headings)

    return safe_structured_invoke(
        "editor",
        EditIntent,
        [
            SystemMessage(content=CLASSIFY_INTENT_SYSTEM),
            HumanMessage(
                content=(
                    f"Existing Section Headings:\n{headings_text}\n\n"
                    f"User Edit Request: {user_instruction}\n\n"
                    f"Blog Snippet:\n{full_markdown[:1500]}"
                )
            ),
        ],
    )

def edit_section(full_markdown: str, target_heading: str, user_instruction: str) -> str:
    before_text, section_text, after_text = _extract_section(full_markdown, target_heading)
    if not section_text:
        return edit_full_blog(full_markdown, user_instruction)

    resp = safe_invoke(
        get_rotated_llm("llama-3.1-8b-instant", temperature=0.3),
        [
            SystemMessage(content=SECTION_EDITOR_SYSTEM),
            HumanMessage(
                content=(
                    f"User Edit Request: {user_instruction}\n\n"
                    f"Section to Edit:\n{section_text}"
                )
            ),
        ],
    )

    updated_section_md = resp.content.strip()
    parts = []
    if before_text:
        parts.append(before_text)
    parts.append(updated_section_md)
    if after_text:
        parts.append(after_text)

    return "\n\n".join(parts).strip()

def edit_full_blog(full_markdown: str, user_instruction: str) -> str:
    resp = safe_invoke(
        get_rotated_llm("llama-3.1-8b-instant", temperature=0.3),
        [
            SystemMessage(content=GLOBAL_EDITOR_SYSTEM),
            HumanMessage(
                content=(
                    f"User Edit Request: {user_instruction}\n\n"
                    f"Existing Blog Markdown:\n{full_markdown}"
                )
            ),
        ],
    )
    return resp.content.strip()

def stream_blog_edit_tokens(full_markdown: str, user_instruction: str, intent: Optional[EditIntent] = None) -> Iterator[str]:
    """Yields token chunks for the blog edit."""
    if intent is None:
        intent = classify_edit_intent(full_markdown, user_instruction)

    if intent.scope in ("section", "multi_section") and intent.target_section_headings:
        current_md = full_markdown
        for heading in intent.target_section_headings:
            before_text, section_text, after_text = _extract_section(current_md, heading)
            if not section_text:
                for chunk in stream_invoke("writer", [SystemMessage(content=GLOBAL_EDITOR_SYSTEM), HumanMessage(content=f"User Edit Request: {user_instruction}\n\nExisting Blog Markdown:\n{current_md}")]):
                    yield chunk
                return

            updated_tokens = []
            for chunk in stream_invoke("writer", [SystemMessage(content=SECTION_EDITOR_SYSTEM), HumanMessage(content=f"User Edit Request: {user_instruction}\n\nSection to Edit:\n{section_text}")]):
                updated_tokens.append(chunk)
                yield chunk
            updated_section_md = "".join(updated_tokens).strip()

            parts = []
            if before_text:
                parts.append(before_text)
            parts.append(updated_section_md)
            if after_text:
                parts.append(after_text)
            current_md = "\n\n".join(parts).strip()
    else:
        for chunk in stream_invoke("writer", [SystemMessage(content=GLOBAL_EDITOR_SYSTEM), HumanMessage(content=f"User Edit Request: {user_instruction}\n\nExisting Blog Markdown:\n{full_markdown}")]):
            yield chunk

def stream_edit(full_markdown: str, user_instruction: str) -> Tuple[EditIntent, Iterator[str]]:
    """Classifies intent and returns (intent, token_generator) for frontend chat UI."""
    intent = classify_edit_intent(full_markdown, user_instruction)
    generator = stream_blog_edit_tokens(full_markdown, user_instruction, intent)
    return intent, generator

def process_blog_edit(full_markdown: str, user_instruction: str) -> Tuple[str, str, EditIntent]:
    intent = classify_edit_intent(full_markdown, user_instruction)

    if intent.scope in ("section", "multi_section") and intent.target_section_headings:
        updated_md = full_markdown
        for heading in intent.target_section_headings:
            updated_md = edit_section(updated_md, heading, user_instruction)
        change_desc = f"Edited section(s): {', '.join(intent.target_section_headings)}"
        return updated_md, change_desc, intent
    elif intent.scope == "global":
        updated_md = edit_full_blog(full_markdown, user_instruction)
        change_desc = f"Global edit: {user_instruction[:60]}"
        return updated_md, change_desc, intent
    else:
        updated_md = edit_full_blog(full_markdown, user_instruction)
        change_desc = f"Refined blog: {user_instruction[:60]}"
        return updated_md, change_desc, intent
