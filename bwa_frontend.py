from __future__ import annotations

import os
import sys

# Auto-inject project virtualenv site-packages if running from global python environment
_v_site = os.path.join(os.path.dirname(os.path.abspath(__file__)), "myenv", "Lib", "site-packages")
if os.path.exists(_v_site) and _v_site not in sys.path:
    sys.path.insert(0, _v_site)

import json
import re
import uuid
import zipfile
from datetime import date
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Optional, List, Iterator, Tuple

import pandas as pd
import streamlit as st

# -----------------------------
# Import compiled LangGraph app, editor, and services
# -----------------------------
from bwa_backend import app, run_initial, resume_with_approved_plan, run_edit, stream_edit
from services import DatabaseService, RAGService, clean_mermaid_code


# -----------------------------
# Helpers & Utilities
# -----------------------------
def safe_slug(title: str) -> str:
    s = title.strip().lower()
    s = re.sub(r"[^a-z0-9 _-]+", "", s)
    s = re.sub(r"\s+", "_", s).strip("_")
    return s or "blog"


def extract_title_from_md(md: str, fallback: str) -> str:
    for line in md.splitlines():
        if line.startswith("# "):
            t = line[2:].strip()
            return t or fallback
    return fallback


# -----------------------------
# Hybrid Markdown Renderer
# -----------------------------
_MD_IMG_RE = re.compile(r"!\[(?P<alt>[^\]]*)\]\((?P<src>[^)]+)\)")
_CAPTION_LINE_RE = re.compile(r"^\*(?P<cap>.+)\*$")


def _resolve_image_path(src: str) -> Path:
    src = src.strip().lstrip("./")
    return Path(src).resolve()


def render_markdown_with_local_images(md: str):
    matches = list(_MD_IMG_RE.finditer(md))
    if not matches:
        st.markdown(md, unsafe_allow_html=False)
        return

    parts: List[Tuple[str, str]] = []
    last = 0
    for m in matches:
        before = md[last : m.start()]
        if before:
            parts.append(("md", before))

        alt = (m.group("alt") or "").strip()
        src = (m.group("src") or "").strip()
        parts.append(("img", f"{alt}|||{src}"))
        last = m.end()

    tail = md[last:]
    if tail:
        parts.append(("md", tail))

    i = 0
    while i < len(parts):
        kind, payload = parts[i]

        if kind == "md":
            st.markdown(payload, unsafe_allow_html=False)
            i += 1
            continue

        alt, src = payload.split("|||", 1)

        caption = None
        if i + 1 < len(parts) and parts[i + 1][0] == "md":
            nxt = parts[i + 1][1].lstrip()
            if nxt.strip():
                first_line = nxt.splitlines()[0].strip()
                mcap = _CAPTION_LINE_RE.match(first_line)
                if mcap:
                    caption = mcap.group("cap").strip()
                    rest = "\n".join(nxt.splitlines()[1:])
                    parts[i + 1] = ("md", rest)

        if src.startswith("http://") or src.startswith("https://"):
            st.image(src, caption=caption or (alt or None), use_container_width=True)
        else:
            img_path = _resolve_image_path(src)
            if img_path.exists():
                st.image(str(img_path), caption=caption or (alt or None), use_container_width=True)
            else:
                st.warning(f"Image not found: `{src}` (looked for `{img_path}`)")

        i += 1


# -----------------------------
# Database & Session Initialization
# -----------------------------
st.set_page_config(
    page_title="AI Writing Platform",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling (CSS)
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.0rem;
        font-weight: 700;
        margin-bottom: 0.1rem;
    }
    .sub-header {
        font-size: 1.0rem;
        color: #6c757d;
        margin-bottom: 1.0rem;
    }
    .stButton>button {
        border-radius: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

current_user = DatabaseService.get_or_create_default_user()

if "active_conversation_id" not in st.session_state:
    conversations = DatabaseService.list_conversations(current_user.id)
    if conversations:
        st.session_state["active_conversation_id"] = conversations[0].id
    else:
        new_c = DatabaseService.create_conversation(current_user.id, title="New Conversation")
        st.session_state["active_conversation_id"] = new_c.id

if "last_out" not in st.session_state:
    st.session_state["last_out"] = None

if "pending_hitl_thread_id" not in st.session_state:
    st.session_state["pending_hitl_thread_id"] = None

if "pending_plan" not in st.session_state:
    st.session_state["pending_plan"] = None

if "topic_input" not in st.session_state:
    st.session_state["topic_input"] = ""

# Auto-load latest blog version for active conversation if last_out is empty
if st.session_state["active_conversation_id"] and st.session_state["last_out"] is None:
    latest_version = DatabaseService.get_latest_blog_version(st.session_state["active_conversation_id"])
    if latest_version:
        st.session_state["last_out"] = {
            "plan": json.loads(latest_version.plan_json) if latest_version.plan_json else None,
            "evidence": json.loads(latest_version.evidence_json) if latest_version.evidence_json else [],
            "image_specs": json.loads(latest_version.image_specs_json) if latest_version.image_specs_json else [],
            "final": latest_version.content,
        }

# -----------------------------
# SIDEBAR: Conversations List
# -----------------------------
with st.sidebar:
    st.markdown("### 💬 Conversations")

    if st.button("➕ New Conversation", type="primary", use_container_width=True):
        new_conv = DatabaseService.create_conversation(current_user.id, title="New Conversation")
        st.session_state["active_conversation_id"] = new_conv.id
        st.session_state["last_out"] = None
        st.session_state["pending_plan"] = None
        st.session_state["topic_input"] = ""
        st.rerun()

    st.divider()

    conversations = DatabaseService.list_conversations(current_user.id)

    if not conversations:
        st.caption("No conversations found.")
    else:
        for c in conversations:
            is_active = (c.id == st.session_state["active_conversation_id"])
            
            with st.container():
                col_btn, col_edit, col_del = st.columns([0.65, 0.17, 0.18])
                button_label = f"📌 {c.title}" if is_active else f"📄 {c.title}"
                
                if col_btn.button(button_label, key=f"open_conv_{c.id}", use_container_width=True, type="primary" if is_active else "secondary"):
                    if not is_active:
                        st.session_state["active_conversation_id"] = c.id
                        st.session_state["pending_plan"] = None
                        latest_version = DatabaseService.get_latest_blog_version(c.id)
                        if latest_version:
                            st.session_state["last_out"] = {
                                "plan": json.loads(latest_version.plan_json) if latest_version.plan_json else None,
                                "evidence": json.loads(latest_version.evidence_json) if latest_version.evidence_json else [],
                                "image_specs": json.loads(latest_version.image_specs_json) if latest_version.image_specs_json else [],
                                "final": latest_version.content,
                            }
                        else:
                            st.session_state["last_out"] = None
                        st.rerun()

                with col_edit.popover("✏️"):
                    st.caption("Rename Conversation")
                    new_name = st.text_input("Title", value=c.title, key=f"rename_input_{c.id}")
                    if st.button("Save", key=f"save_rename_{c.id}"):
                        if new_name.strip():
                            DatabaseService.update_conversation_title(c.id, new_name.strip())
                            st.rerun()

                if col_del.button("🗑️", key=f"del_conv_{c.id}"):
                    DatabaseService.delete_conversation(c.id)
                    if st.session_state["active_conversation_id"] == c.id:
                        remaining = DatabaseService.list_conversations(current_user.id)
                        st.session_state["active_conversation_id"] = remaining[0].id if remaining else None
                        st.session_state["last_out"] = None
                    st.rerun()


# -----------------------------
# MAIN WORKSPACE: Clean Header & Integrated Hero Prompt with Multi-Tenant PDF Attachment
# -----------------------------
st.markdown('<div class="main-header">✍️ AI Blog Writing Platform</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Multi-Agent Generation • ChromaDB Hybrid Vector RAG • PDF Context Ingestion • AI Chat Editor</div>', unsafe_allow_html=True)

active_conv = DatabaseService.get_conversation(st.session_state["active_conversation_id"]) if st.session_state["active_conversation_id"] else None
conv_title_str = active_conv.title if active_conv else "New Conversation"

# Hero Prompt & Document Attachment Container
with st.expander(f"🚀 Start New Blog Run — Active Conversation: '{conv_title_str}'", expanded=True):
    col_input, col_action = st.columns([0.75, 0.25])
    
    topic_val = col_input.text_area(
        "Blog Topic / Prompt Keyword",
        value=st.session_state.get("topic_input", ""),
        placeholder="e.g. 'Building Production RAG Pipelines with Vector Databases and LangChain'",
        height=70,
        key="topic_text_area"
    )
    
    # Integrated Reference Document Uploader (Scoped to active chat)
    ref_files = col_input.file_uploader(
        "📎 Attach Reference Documents for THIS Chat (PDF, MD, TXT, Code) — scoped to current run",
        type=["pdf", "md", "txt", "json", "py", "js"],
        accept_multiple_files=True,
        key="ref_doc_uploader"
    )

    generate_outline_btn = col_action.button("🚀 Generate Blog Outline", type="primary", use_container_width=True)

if generate_outline_btn:
    if not topic_val.strip():
        st.warning("Please enter a blog topic.")
    else:
        conv_id = st.session_state["active_conversation_id"]
        if not conv_id:
            new_conv = DatabaseService.create_conversation(current_user.id, title=topic_val.strip()[:40])
            conv_id = new_conv.id
            st.session_state["active_conversation_id"] = conv_id

        # Ingest attached reference documents directly for THIS specific conversation
        if ref_files:
            for uf in ref_files:
                if uf.name.lower().endswith(".pdf"):
                    raw_bytes = uf.read()
                    RAGService.ingest_document(uf.name, raw_bytes, user_id=current_user.id, conversation_id=conv_id)
                else:
                    file_content = uf.read().decode("utf-8", errors="ignore")
                    RAGService.ingest_document(uf.name, file_content, user_id=current_user.id, conversation_id=conv_id)
            st.toast(f"Ingested {len(ref_files)} document(s) for active conversation!")

        # Auto-name conversation to topic
        c_obj = DatabaseService.get_conversation(conv_id)
        if c_obj and (c_obj.title in ("New Conversation", "New Blog Conversation") or len(c_obj.title) < 5):
            DatabaseService.update_conversation_title(conv_id, topic_val.strip()[:40])

        DatabaseService.add_message(conv_id, role="user", content=f"Generate blog: {topic_val.strip()}")

        thread_id = str(uuid.uuid4())
        st.session_state["pending_hitl_thread_id"] = thread_id

        # Animated Progress Bar & Interactive Status Tracker
        status_box = st.status("🚀 Multi-Agent Workflow Running...", expanded=True)
        progress_bar = st.progress(0, text="Initializing workflow...")
        
        status_box.write("🔍 **Step 1/3: Intent Router** — Analyzing prompt & checking chat reference documents...")
        progress_bar.progress(25, text="🔍 Step 1/3: Intent & Document Analysis...")
        
        status_box.write("📚 **Step 2/3: Research Synthesizer** — Performing ChromaDB Vector RAG & Tavily Web Search...")
        progress_bar.progress(55, text="📚 Step 2/3: Hybrid RAG & Research...")

        initial_out = run_initial(topic_val.strip(), thread_id, user_id=current_user.id, conversation_id=conv_id, as_of=date.today().isoformat())
        st.session_state["last_out"] = initial_out
        
        status_box.write("🧠 **Step 3/3: Orchestrator Planner** — Generating structured section tasks & word count allocations...")
        progress_bar.progress(100, text="✅ Step 3/3: Outline generated successfully!")
        
        status_box.update(label="✅ Outline Generated Successfully!", state="complete", expanded=False)

        plan_obj = initial_out.get("plan")
        plan_dict = plan_obj.model_dump() if hasattr(plan_obj, "model_dump") else (plan_obj if isinstance(plan_obj, dict) else {})
        st.session_state["pending_plan"] = plan_dict
        
        st.success("Outline generated! Switch to **🤝 Outline Review** below to approve.")


# -----------------------------
# CORE WORKSPACE TABS (Clean 3 Core Tabs)
# -----------------------------
tab_writing_studio, tab_hitl, tab_history = st.tabs(
    [
        "📝 Writing Studio & AI Chat Editor",
        "🤝 Outline Review",
        "⚙️ History, Evidence & Reference Docs",
    ]
)

out = st.session_state.get("last_out")

# --- TAB 1: Unified Writing Studio ---
with tab_writing_studio:
    if not out or not out.get("final"):
        st.info("No blog loaded yet. Enter a topic above and click **🚀 Generate Blog Outline**!")
    else:
        col_doc, col_chat = st.columns([0.60, 0.40])
        
        # Left Side: Blog Content & Renderer
        with col_doc:
            st.subheader("📄 Blog Draft")
            final_md = out.get("final", "")
            render_markdown_with_local_images(final_md)
            
            plan_obj = out.get("plan")
            title_fallback = extract_title_from_md(final_md, "blog")
            title_str = plan_obj.get("blog_title") if isinstance(plan_obj, dict) else getattr(plan_obj, "blog_title", title_fallback)
            
            st.divider()
            st.download_button(
                "⬇️ Download Markdown (.md)",
                data=final_md.encode("utf-8"),
                file_name=f"{safe_slug(title_str)}.md",
                mime="text/markdown",
            )

        # Right Side: AI Conversational Editor Chat
        with col_chat:
            st.subheader("💬 AI Chat Editor")
            st.caption("Request edits to specific sections or global tone.")
            
            conv_id = st.session_state["active_conversation_id"]
            messages = DatabaseService.get_messages(conv_id) if conv_id else []

            chat_container = st.container(height=380)
            with chat_container:
                for msg in messages:
                    with st.chat_message(msg.role):
                        st.write(msg.content)

            edit_prompt = st.chat_input("e.g. 'Make section 2 beginner friendly'")
            if edit_prompt:
                DatabaseService.add_message(conv_id, role="user", content=edit_prompt)

                with chat_container:
                    with st.chat_message("user"):
                        st.write(edit_prompt)
                    
                    with st.chat_message("assistant"):
                        current_md = out.get("final", "")
                        intent, token_generator = stream_edit(current_md, edit_prompt)
                        
                        st.info(f"Targeting: **{intent.scope.upper()}** ({', '.join(intent.target_section_headings) if intent.target_section_headings else 'Global'})")
                        
                        streamed_tokens = st.write_stream(token_generator)
                        
                        if intent.scope in ("section", "multi_section") and intent.target_section_headings:
                            full_updated_md, change_desc, _ = run_edit(current_md, edit_prompt)
                        else:
                            full_updated_md = str(streamed_tokens)
                            change_desc = f"Global edit: {edit_prompt[:60]}"

                        out["final"] = full_updated_md
                        st.session_state["last_out"] = out

                        plan_obj = out.get("plan")
                        plan_dict = plan_obj.model_dump() if hasattr(plan_obj, "model_dump") else (plan_dict if isinstance(plan_dict, dict) else {})
                        blog_title = plan_dict.get("blog_title") if plan_dict else extract_title_from_md(full_updated_md, "blog")
                        
                        version = DatabaseService.save_blog_run(
                            conversation_id=conv_id,
                            topic=blog_title,
                            title=blog_title,
                            content=full_updated_md,
                            plan_dict=plan_dict,
                            evidence_list=out.get("evidence", []),
                            image_specs=out.get("image_specs", []),
                            change_description=f"[{intent.scope.upper()}] {change_desc}"
                        )
                        
                        summary_msg = f"Saved Version {version.version_number}."
                        DatabaseService.add_message(conv_id, role="assistant", content=summary_msg)
                st.rerun()

# --- TAB 2: Outline Review (HITL) ---
with tab_hitl:
    st.subheader("🤝 Human-in-the-Loop Outline Approval")
    pending_plan = st.session_state.get("pending_plan")
    thread_id = st.session_state.get("pending_hitl_thread_id")

    if not pending_plan or not thread_id:
        st.info("No pending outline waiting for approval. Generate a blog above to review the outline here!")
    else:
        st.warning("⚠️ Review or customize section titles and word counts before writing.")
        
        edited_title = st.text_input("Blog Title", value=pending_plan.get("blog_title", ""))
        cols = st.columns(3)
        edited_audience = cols[0].text_input("Target Audience", value=pending_plan.get("audience", ""))
        edited_tone = cols[1].text_input("Writing Tone", value=pending_plan.get("tone", ""))
        edited_kind = cols[2].text_input("Blog Type", value=pending_plan.get("blog_kind", "explainer"))

        col_hdr1, col_hdr2 = st.columns([0.70, 0.30])
        col_hdr1.subheader("Section Outline Tasks")
        if col_hdr2.button("➕ Add New Section Task", type="secondary", use_container_width=True):
            existing_tasks = pending_plan.get("tasks", [])
            new_id = len(existing_tasks) + 1
            new_task = {
                "id": new_id,
                "title": f"Custom Section {new_id}",
                "goal": "Explain key concepts and practical implementation details.",
                "bullets": ["Overview of concept", "Key benefits and code examples", "Best practices and trade-offs"],
                "target_words": 300,
                "tags": [],
                "requires_research": False,
                "requires_citations": False,
                "requires_code": False,
            }
            existing_tasks.append(new_task)
            pending_plan["tasks"] = existing_tasks
            st.session_state["pending_plan"] = pending_plan
            st.rerun()

        tasks = pending_plan.get("tasks", [])
        updated_tasks = []
        task_indices_to_delete = []

        for idx, task in enumerate(tasks):
            task_dict = task.model_dump() if hasattr(task, "model_dump") else (task if isinstance(task, dict) else {})
            t_id = task_dict.get("id", idx + 1)
            t_title_val = task_dict.get("title", f"Section {t_id}")
            t_goal_val = task_dict.get("goal", "")
            t_words_val = task_dict.get("target_words", 300)
            t_code_val = task_dict.get("requires_code", False)

            with st.expander(f"Task {t_id}: {t_title_val}", expanded=True):
                col_t1, col_t2 = st.columns([0.85, 0.15])
                t_title = col_t1.text_input(f"Title (Task {t_id})", value=t_title_val, key=f"t_title_{idx}")
                if col_t2.button("🗑️ Remove", key=f"rem_task_{idx}"):
                    task_indices_to_delete.append(idx)

                t_goal = st.text_input(f"Goal (Task {t_id})", value=t_goal_val, key=f"t_goal_{idx}")
                t_words = st.number_input(f"Target Word Count", value=int(t_words_val), min_value=100, max_value=1000, key=f"t_words_{idx}")
                t_code = st.checkbox("Requires Code Snippet", value=bool(t_code_val), key=f"t_code_{idx}")
                
                updated_tasks.append({
                    "id": t_id,
                    "title": t_title,
                    "goal": t_goal,
                    "bullets": task_dict.get("bullets", []),
                    "target_words": int(t_words),
                    "tags": task_dict.get("tags", []),
                    "requires_research": task_dict.get("requires_research", False),
                    "requires_citations": task_dict.get("requires_citations", False),
                    "requires_code": t_code,
                })

        if task_indices_to_delete:
            filtered_tasks = [t for i, t in enumerate(updated_tasks) if i not in task_indices_to_delete]
            pending_plan["tasks"] = filtered_tasks
            st.session_state["pending_plan"] = pending_plan
            st.rerun()

        if st.button("✅ Approve Plan & Write Blog", type="primary", use_container_width=True):
            approved_plan_dict = {
                "blog_title": edited_title,
                "audience": edited_audience,
                "tone": edited_tone,
                "blog_kind": edited_kind,
                "constraints": pending_plan.get("constraints", []),
                "tasks": updated_tasks,
            }

            status_box = st.status("✍️ Executing Parallel Section Writers...", expanded=True)
            progress_bar = st.progress(0, text="Dispatching parallel section tasks...")
            
            status_box.write("⚡ **Step 1/2: Worker Writers** — Drafting blog sections in parallel via rotated Groq LLMs...")
            progress_bar.progress(50, text="⚡ Writing sections in parallel...")
            
            final_out = resume_with_approved_plan(thread_id, approved_plan_dict)
            st.session_state["last_out"] = final_out
            st.session_state["pending_plan"] = None
            st.session_state["pending_hitl_thread_id"] = None

            status_box.write("📊 **Step 2/2: Reducer Node** — Merging sections, formatting Markdown & generating Mermaid diagrams...")
            progress_bar.progress(100, text="🎉 Blog generation completed!")
            
            status_box.update(label="🎉 Blog Generated & Saved to SQLite History!", state="complete", expanded=False)

            conv_id = st.session_state["active_conversation_id"]
            DatabaseService.update_conversation_title(conv_id, edited_title[:40])

            version = DatabaseService.save_blog_run(
                conversation_id=conv_id,
                topic=edited_title,
                title=edited_title,
                content=final_out.get("final", ""),
                plan_dict=approved_plan_dict,
                evidence_list=final_out.get("evidence", []),
                image_specs=final_out.get("image_specs", []),
                blog_kind=edited_kind,
                change_description="Approved HITL multi-agent generation"
            )
            DatabaseService.add_message(conv_id, role="assistant", content=f"Completed blog run: {edited_title} (Version {version.version_number})")
            st.success("Blog generated! Switch to **📝 Writing Studio** to view your output.")
            st.rerun()

# --- TAB 3: History & Details ---
with tab_history:
    st.subheader("⚙️ History, Evidence & Reference Documents")
    
    with st.expander("📜 Blog Version History (SQLite)", expanded=True):
        if st.session_state["active_conversation_id"]:
            versions = DatabaseService.get_blog_versions_for_conversation(st.session_state["active_conversation_id"])
            if not versions:
                st.info("No saved versions found.")
            else:
                for v in reversed(versions):
                    col_v_info, col_v_btn = st.columns([0.80, 0.20])
                    col_v_info.write(f"**Version {v.version_number}** — {v.change_description} ({v.created_at.strftime('%Y-%m-%d %H:%M')})")
                    if col_v_btn.button(f"Restore v{v.version_number}", key=f"restore_{v.id}"):
                        st.session_state["last_out"] = {
                            "plan": json.loads(v.plan_json) if v.plan_json else None,
                            "evidence": json.loads(v.evidence_json) if v.evidence_json else [],
                            "image_specs": json.loads(v.image_specs_json) if v.image_specs_json else [],
                            "final": v.content,
                        }
                        st.rerun()

    with st.expander("📚 Ingested Knowledge Files for Active Chat (RAG)"):
        documents = RAGService.list_documents(user_id=current_user.id, conversation_id=st.session_state["active_conversation_id"])
        if not documents:
            st.info("No reference documents uploaded for this chat yet.")
        else:
            for doc in documents:
                col1, col2 = st.columns([4, 1])
                created_str = doc["created_at"].strftime('%Y-%m-%d %H:%M') if hasattr(doc["created_at"], "strftime") else str(doc["created_at"])
                col1.write(f"📄 **{doc['filename']}** — {doc['chunk_count']} chunks (Uploaded {created_str})")
                if col2.button("🗑️ Delete", key=f"del_doc_{doc['id']}"):
                    RAGService.delete_document(doc["id"])
                    st.rerun()

    with st.expander("🔎 Research Evidence Sources (Web + Local Docs)"):
        if out:
            evidence = out.get("evidence") or []
            if evidence:
                rows = [e.model_dump() if hasattr(e, "model_dump") else e for e in evidence]
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with st.expander("📊 Hybrid Visuals & Diagrams"):
        if out:
            specs = out.get("image_specs") or []
            if specs:
                for idx, spec in enumerate(specs):
                    v_type = spec.get("visual_type", "image")
                    caption = spec.get("caption", f"Visual {idx+1}")
                    st.markdown(f"**Visual {idx+1}: {v_type.upper()}** — *{caption}*")
                    if v_type == "mermaid":
                        st.code(clean_mermaid_code(spec.get("prompt_or_code", "")), language="mermaid")
                    else:
                        img_name = spec.get("filename_or_id") or spec.get("filename", "")
                        img_path = Path("images") / img_name
                        if img_path.exists():
                            st.image(str(img_path), caption=caption, use_container_width=True)
