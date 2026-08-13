from __future__ import annotations

import re

def clean_mermaid_code(code: str) -> str:
    """
    Cleans and formats LLM-generated Mermaid code blocks.
    Strips backticks, ```mermaid markers, and leading/trailing whitespace.
    """
    lines = code.splitlines()
    cleaned_lines = []
    for line in lines:
        stripped = line.strip().lower()
        if stripped.startswith("```") or stripped == "mermaid" or stripped == "`mermaid":
            continue
        cleaned_lines.append(line)
    
    result = "\n".join(cleaned_lines).strip()
    
    valid_starts = (
        "graph",
        "flowchart",
        "sequenceDiagram",
        "classDiagram",
        "stateDiagram",
        "erDiagram",
        "gantt",
        "pie",
        "mindmap",
        "architecture",
    )

    non_empty = [l.strip() for l in result.splitlines() if l.strip()]
    if non_empty and not any(non_empty[0].lower().startswith(vs.lower()) for vs in valid_starts):
        result = "graph TD\n  " + result

    return result

def format_mermaid_markdown(mermaid_code: str, caption: str = "") -> str:
    cleaned = clean_mermaid_code(mermaid_code)
    md = f"```mermaid\n{cleaned}\n```"
    if caption:
        md += f"\n*{caption}*"
    return md
