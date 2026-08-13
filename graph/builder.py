from __future__ import annotations

from datetime import date
from typing import Optional, Tuple, Iterator, Dict, Any

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from schemas.state import State
from agents.router import router_node, route_next
from agents.researcher import research_node
from agents.planner import orchestrator_node, plan_approval_node
from agents.writer import worker_node, fanout
from agents.reducer import reducer_subgraph
from agents.editor import process_blog_edit, classify_edit_intent, stream_blog_edit_tokens, EditIntent

checkpointer = MemorySaver()

def create_blog_writing_graph():
    g = StateGraph(State)
    g.add_node("router", router_node)
    g.add_node("research", research_node)
    g.add_node("orchestrator", orchestrator_node)
    g.add_node("plan_approval", plan_approval_node)
    g.add_node("worker_node", worker_node)
    g.add_node("reducer", reducer_subgraph)

    g.add_edge(START, "router")
    g.add_conditional_edges("router", route_next, {"research": "research", "orchestrator": "orchestrator"})
    g.add_edge("research", "orchestrator")
    g.add_edge("orchestrator", "plan_approval")

    g.add_conditional_edges("plan_approval", fanout, ["worker_node"])
    g.add_edge("worker_node", "reducer")
    g.add_edge("reducer", END)

    return g.compile(checkpointer=checkpointer)

app = create_blog_writing_graph()

def run_initial(topic: str, thread_id: str, user_id: Optional[str] = None, conversation_id: Optional[str] = None, as_of: Optional[str] = None) -> Dict[str, Any]:
    """
    Executes graph up to human approval interrupt.
    """
    if as_of is None:
        as_of = date.today().isoformat()

    config = {"configurable": {"thread_id": thread_id}}
    
    inputs = {
        "topic": topic,
        "user_id": user_id,
        "conversation_id": conversation_id,
        "has_user_documents": False,
        "mode": "",
        "needs_research": False,
        "requires_doc_rag": False,
        "queries": [],
        "evidence": [],
        "plan": None,
        "as_of": as_of,
        "recency_days": 7,
        "sections": [],
        "merged_md": "",
        "md_with_placeholders": "",
        "image_specs": [],
        "final": "",
    }
    
    out = app.invoke(inputs, config=config)
    return out

def resume_with_approved_plan(thread_id: str, approved_plan_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Resumes graph execution from HITL interrupt with user-approved plan.
    """
    config = {"configurable": {"thread_id": thread_id}}
    out = app.invoke(Command(resume=approved_plan_dict), config=config)
    return out
