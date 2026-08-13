from __future__ import annotations

from typing import List, Optional, Literal
from pydantic import BaseModel, Field, field_validator, AliasChoices

class Task(BaseModel):
    id: int
    title: str
    goal: str = Field(
        ...,
        description="One sentence describing what the reader should be able to do/understand after this section.",
    )
    bullets: List[str] = Field(
        ...,
        min_length=3,
        max_length=6,
        description="3–6 concrete, non-overlapping subpoints to cover in this section.",
    )
    target_words: int = Field(..., description="Target word count for this section (120–550).")
    
    tags: List[str] = Field(default_factory=list)
    requires_research: bool = False
    requires_citations: bool = False
    requires_code: bool = False

    @field_validator("requires_research", "requires_citations", "requires_code", mode="before")
    @classmethod
    def parse_task_bools(cls, v):
        if isinstance(v, str):
            return v.lower() in ("true", "1", "t", "yes")
        return bool(v) if v is not None else False

class Plan(BaseModel):
    blog_title: str = Field(default="Technical Blog", validation_alias=AliasChoices("blog_title", "name", "title"))
    audience: str = Field(default="Developers")
    tone: str = Field(default="Technical")
    blog_kind: str = "explainer"
    constraints: List[str] = Field(default_factory=list)
    tasks: List[Task]

    @field_validator("blog_title", mode="before")
    @classmethod
    def parse_title(cls, v):
        if isinstance(v, dict):
            return v.get("blog_title") or v.get("name") or v.get("title") or "Technical Blog"
        return str(v) if v else "Technical Blog"

class EvidenceItem(BaseModel):
    title: str
    url: str
    published_at: Optional[str] = None
    snippet: Optional[str] = None
    source: Optional[str] = None

class RouterDecision(BaseModel):
    needs_research: bool
    mode: Literal["closed_book", "hybrid", "open_book"]
    queries: List[str] = Field(default_factory=list)

    @field_validator("needs_research", mode="before")
    @classmethod
    def parse_bool(cls, v):
        if isinstance(v, str):
            return v.lower() in ("true", "1", "t", "yes")
        return bool(v)

class EvidencePack(BaseModel):
    evidence: List[EvidenceItem] = Field(default_factory=list)

class ImageSpec(BaseModel):
    placeholder: str = Field(..., description="e.g. [[IMAGE_1]]")
    filename: str = Field(..., description="e.g. qkv_flow.png")
    alt: str
    caption: str
    prompt: str = Field(..., description="Prompt to send to the image model.")
    place_after_heading: str = Field(..., description="The ## section heading this image should appear after.")
    size: Literal["1024x1024", "1024x1536", "1536x1024"] = "1024x1024"
    quality: Literal["low", "medium", "high"] = "medium"

class ImageOnlyPlan(BaseModel):
    images: List[ImageSpec] = Field(default_factory=list, max_length=3)

class VisualSpec(BaseModel):
    placeholder: str = Field(..., description="e.g. [[VISUAL_1]]")
    visual_type: Literal["mermaid", "image"] = Field(
        ...,
        description="Use 'mermaid' for architecture diagrams, system flows, sequence flows, and DB schemas. Use 'image' ONLY for conceptual hero images."
    )
    filename_or_id: str = Field(..., description="e.g. architecture_flow.png or diagram_1")
    alt: str
    caption: str
    prompt_or_code: str = Field(
        ...,
        description="If visual_type=='image': Stable Diffusion prompt. If visual_type=='mermaid': Valid Mermaid diagram syntax (e.g., 'graph TD\n  A[Input] --> B[Output]')."
    )
    place_after_heading: str = Field(..., description="The ## section heading this visual should appear after.")

class VisualPlan(BaseModel):
    visuals: List[VisualSpec] = Field(default_factory=list, max_length=4)

class EditIntent(BaseModel):
    scope: Literal["section", "multi_section", "global", "full_regeneration"] = Field(
        ...,
        description="Scope of requested edits. Use 'section' if edit targets a specific section; 'global' for tone/length/style; 'full_regeneration' if topic changed completely."
    )
    target_section_headings: List[str] = Field(
        default_factory=list,
        description="List of exact ## section headings to modify if scope is section or multi_section."
    )
    edit_instructions: str = Field(..., description="Summary of specific instructions for the editor agent.")

class SectionEditPayload(BaseModel):
    section_heading: str
    updated_markdown: str = Field(..., description="The complete modified markdown content for this section, starting with ## heading.")
