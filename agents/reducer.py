from __future__ import annotations

import uuid
from pathlib import Path
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END

from schemas.blog import VisualPlan, VisualSpec
from schemas.state import State
from services.llm_factory import safe_structured_invoke
from services.image_service import generate_image_bytes, safe_slug
from services.diagram_service import format_mermaid_markdown

DECIDE_VISUALS_SYSTEM = """You are an expert technical editor and visual designer.
Decide what visual assets (diagrams vs images) are needed for THIS technical blog.

Rules:
- Max 3 visuals total.
- CRITICAL CHOICE OF TYPE:
  - Use visual_type='mermaid' for architecture diagrams, component interactions, sequence flows, state machines, and workflows. Provide valid Mermaid syntax in prompt_or_code (e.g. 'graph TD\n  A[Client] --> B[Server]').
  - Use visual_type='image' ONLY for conceptual hero images, visual representations, or illustrations. Provide a Stable Diffusion prompt in prompt_or_code.
- For each visual, specify place_after_heading with the exact ## heading text it should follow.
- Use placeholders [[VISUAL_1]], [[VISUAL_2]], [[VISUAL_3]].

Return strictly VisualPlan.
"""

def _insert_placeholder_after_heading(md: str, heading: str, placeholder: str) -> str:
    lines = md.split("\n")
    heading_idx = None

    for i, line in enumerate(lines):
        if line.strip().startswith("## ") and heading.lower() in line.lower():
            heading_idx = i
            break

    if heading_idx is None:
        lines.append("")
        lines.append(placeholder)
        return "\n".join(lines)

    insert_idx = len(lines)
    for j in range(heading_idx + 1, len(lines)):
        if lines[j].strip().startswith("## ") or lines[j].strip().startswith("# "):
            insert_idx = j
            break

    lines.insert(insert_idx, "")
    lines.insert(insert_idx + 1, placeholder)
    lines.insert(insert_idx + 2, "")
    return "\n".join(lines)

def merge_content(state: State) -> dict:
    plan = state.get("plan")
    title = plan.get("blog_title", "Technical Blog") if isinstance(plan, dict) else getattr(plan, "blog_title", "Technical Blog")

    sections = state.get("sections") or []
    ordered_sections = [md for _, md in sorted(sections, key=lambda x: x[0])]
    body = "\n\n".join(ordered_sections).strip()
    merged_md = f"# {title}\n\n{body}\n"
    return {"merged_md": merged_md}

def decide_images(state: State) -> dict:
    merged_md = state.get("merged_md", "")
    plan = state.get("plan")
    
    headings = [line.strip() for line in merged_md.split("\n") if line.strip().startswith("## ")]
    headings_text = "\n".join(headings)

    title = plan.get("blog_title", "") if isinstance(plan, dict) else getattr(plan, "blog_title", "")
    kind = plan.get("blog_kind", "") if isinstance(plan, dict) else getattr(plan, "blog_kind", "")

    visual_plan = safe_structured_invoke(
        "image_planner",
        VisualPlan,
        [
            SystemMessage(content=DECIDE_VISUALS_SYSTEM),
            HumanMessage(
                content=(
                    f"Blog title: {title}\n"
                    f"Blog kind: {kind}\n\n"
                    f"Headings in order:\n{headings_text}\n\n"
                    f"Full article text:\n{merged_md[:2000]}"
                )
            ),
        ],
    )

    visuals = visual_plan.visuals[:3] if hasattr(visual_plan, "visuals") else []

    md_with_placeholders = merged_md
    specs_out = []

    for i, vis in enumerate(visuals, start=1):
        ph = f"[[VISUAL_{i}]]"
        md_with_placeholders = _insert_placeholder_after_heading(
            md_with_placeholders, vis.place_after_heading, ph
        )

        filename = f"visual_{i}.png" if vis.visual_type == "image" else ""
        specs_out.append(
            {
                "placeholder": ph,
                "visual_type": vis.visual_type,
                "caption": vis.caption,
                "prompt_or_code": vis.prompt_or_code,
                "place_after_heading": vis.place_after_heading,
                "filename": filename,
            }
        )

    return {
        "merged_md": md_with_placeholders,
        "image_specs": specs_out,
    }

def generate_and_place_images(state: State) -> dict:
    merged_md = state.get("merged_md", "")
    image_specs = state.get("image_specs", [])
    topic = state.get("topic", "blog")

    out_dir = Path("images")
    out_dir.mkdir(exist_ok=True)

    slug = safe_slug(topic)
    final_md = merged_md

    for i, spec in enumerate(image_specs, start=1):
        ph = spec["placeholder"]
        v_type = spec.get("visual_type", "image")
        caption = spec.get("caption", f"Visual {i}")
        prompt_or_code = spec.get("prompt_or_code", "")

        if v_type == "mermaid":
            formatted_diagram = format_mermaid_markdown(prompt_or_code, caption)
            final_md = final_md.replace(ph, formatted_diagram)

        elif v_type == "image":
            fn = f"{slug}_v{i}_{uuid.uuid4().hex[:6]}.png"
            spec["filename"] = fn
            spec["filename_or_id"] = fn

            img_bytes = generate_image_bytes(prompt_or_code)
            if img_bytes:
                (out_dir / fn).write_bytes(img_bytes)
                md_img = f"![{caption}](./images/{fn})\n*{caption}*"
            else:
                md_img = f"*[Image generation failed for: {caption}]*"

            final_md = final_md.replace(ph, md_img)

    return {"final": final_md, "image_specs": image_specs}

# Build Reducer Subgraph
reducer_graph = StateGraph(State)
reducer_graph.add_node("merge_content", merge_content)
reducer_graph.add_node("decide_images", decide_images)
reducer_graph.add_node("generate_and_place_images", generate_and_place_images)

reducer_graph.add_edge(START, "merge_content")
reducer_graph.add_edge("merge_content", "decide_images")
reducer_graph.add_edge("decide_images", "generate_and_place_images")
reducer_graph.add_edge("generate_and_place_images", END)

reducer_subgraph = reducer_graph.compile()
