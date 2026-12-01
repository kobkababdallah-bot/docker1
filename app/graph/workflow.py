"""LangGraph multi-agent workflow compilation and conditional routing."""

import threading
from typing import Literal

from langgraph.graph import END, START, StateGraph

from app.agents.orchestrator import orchestrator_node
from app.agents.rag_agent import rag_agent_node
from app.agents.search_agent import search_agent_node
from app.agents.writer_agent import writer_agent_node
from app.graph.state import AgentState

_workflow_lock = threading.Lock()
_compiled_workflow = None


def _route_from_orchestrator(
    state: AgentState,
) -> Literal["rag", "search", "writer"]:
    return state["next_agent"]


def build_workflow():
    """Builds and compiles the 4-node LangGraph supervisor workflow."""
    graph = StateGraph(AgentState)

    graph.add_node("orchestrator", orchestrator_node)
    graph.add_node("rag", rag_agent_node)
    graph.add_node("search", search_agent_node)
    graph.add_node("writer", writer_agent_node)

    # Start every request at the Orchestrator
    graph.add_edge(START, "orchestrator")

    # Orchestrator dynamically selects RAG, Web Search, or Writer
    graph.add_conditional_edges(
        "orchestrator",
        _route_from_orchestrator,
        {
            "rag": "rag",
            "search": "search",
            "writer": "writer",
        },
    )

    # Research agents report back to Orchestrator for multi-step orchestration
    graph.add_edge("rag", "orchestrator")
    graph.add_edge("search", "orchestrator")

    # Writer produces the final source-attributed response and ends the run
    graph.add_edge("writer", END)

    return graph.compile()


def get_workflow():
    """Returns the compiled LangGraph singleton."""
    global _compiled_workflow
    if _compiled_workflow is not None:
        return _compiled_workflow

    with _workflow_lock:
        if _compiled_workflow is None:
            _compiled_workflow = build_workflow()
    return _compiled_workflow
