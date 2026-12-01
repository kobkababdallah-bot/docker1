"""
Writer Agent.

Synthesizes findings from the RAG Agent and/or Web Search Agent into a clean,
accurate, well-formatted final response with explicit source attribution.
"""

import logging

from app.config import invoke_llm
from app.graph.state import AgentState

logger = logging.getLogger(__name__)


def _format_sources_footer(rag_sources: list[str], search_sources: list[str]) -> str:
    """Appends deterministic, verifiable source attribution to the final answer."""
    lines: list[str] = []
    if rag_sources:
        lines.append(
            "**Sources — Internal NovaTel Telecom Docs:** "
            + ", ".join(f"`{src}`" for src in rag_sources)
        )
    if search_sources:
        web_list = "\n".join(f"- {url}" for url in search_sources)
        lines.append(f"**Sources — Live Web Search:**\n{web_list}")

    if not lines:
        return ""
    return "\n\n---\n" + "\n\n".join(lines)


def writer_agent_node(state: AgentState) -> dict:
    """Produces the final customer-ready response with clear source attribution."""
    query = state["query"]
    rag_context = state.get("rag_context", "").strip()
    search_context = state.get("search_context", "").strip()
    rag_sources = state.get("rag_sources", [])
    search_sources = state.get("search_sources", [])

    evidence_sections: list[str] = []
    if rag_context:
        evidence_sections.append(
            f"### Internal NovaTel Telecom Docs\n{rag_context}"
        )
    if search_context:
        evidence_sections.append(f"### Live Web Search Findings\n{search_context}")

    if evidence_sections:
        evidence_block = "\n\n".join(evidence_sections)
        system_prompt = (
            "You are NovaTel's Senior Customer Communications Writer. "
            "Write a clear, helpful, well-structured response answering the user's request "
            "using the gathered notes below. Clearly distinguish between NovaTel's internal "
            "offerings/policies and external web findings when both are present. "
            "Stay strictly faithful to all prices, speeds, and facts provided. "
            "Do not invent URLs or policies."
        )
        user_prompt = (
            f"User Request:\n{query}\n\n"
            f"Gathered Research:\n{evidence_block}\n\n"
            "Final Answer:"
        )
    else:
        system_prompt = (
            "You are a friendly, concise NovaTel Telecom AI assistant. "
            "Introduce your capabilities if greeted: you can answer NovaTel product, "
            "roaming, billing, and troubleshooting questions from internal docs, search "
            "the live web for up-to-date telecom info, and write combined summaries."
        )
        user_prompt = query

    draft = invoke_llm(system_prompt, user_prompt)
    footer = _format_sources_footer(rag_sources, search_sources)
    final_answer = f"{draft}{footer}"

    logger.info("Writer Agent produced final response (%d chars)", len(final_answer))
    return {
        "final_answer": final_answer,
        "steps_taken": ["writer"],
        "trace": ["Writer Agent: synthesized final response with source attribution"],
    }
