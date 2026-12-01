"""
Orchestrator (Supervisor) Agent.

Analyzes the user's query and current state, decides whether to invoke:
  - 'rag'    (internal NovaTel telecom knowledge base)
  - 'search' (keyless live DuckDuckGo web search)
  - 'writer' (final synthesis & source-attributed answer)

Designed specifically to remain reliable on small local LLMs (0.5B–3B):
  - Asks for a single plain keyword (never crashes on malformed JSON)
  - Enforces max_iterations and never repeats an agent already executed
  - Provides deterministic fallback logic if the small model outputs noisy text
"""

import logging
import re

from app.config import invoke_llm
from app.graph.state import AgentState

logger = logging.getLogger(__name__)

TELECOM_HINTS = (
    "novatel",
    "fibermax",
    "nova 5g",
    "cloudvoice",
    "fleetconnect",
    "roaming",
    "billing",
    "autopay",
    "late fee",
    "refund",
    "cancel",
    "router",
    "ont",
    "los light",
    "esim",
    "apn",
    "plan",
    "pricing",
    "price",
    "broadband",
    "voip",
    "iot sim",
    "troubleshooting",
)

WEB_HINTS = (
    "latest",
    "recent",
    "current",
    "today",
    "news",
    "trend",
    "trends",
    "2025",
    "2026",
    "compare with",
    "industry",
    "market",
    "global",
    "competitor",
    "wi-fi 7",
    "wifi 7",
    "6g",
    "5g-advanced",
    "starlink",
)


def _needs_telecom_rag(query: str) -> bool:
    q = query.lower()
    return any(hint in q for hint in TELECOM_HINTS)


def _needs_web_search(query: str) -> bool:
    q = query.lower()
    return any(hint in q for hint in WEB_HINTS)


def _parse_decision(raw_text: str, allowed: list[str]) -> str | None:
    """Robustly extracts a valid route keyword from free-form small-LLM output."""
    cleaned = raw_text.lower().strip()
    tokens = re.findall(r"[a-z_]+", cleaned)

    synonym_map = {
        "rag": "rag",
        "docs": "rag",
        "telecom": "rag",
        "search": "search",
        "web": "search",
        "web_search": "search",
        "writer": "writer",
        "write": "writer",
        "finish": "writer",
        "done": "writer",
    }

    for token in tokens[:6]:
        mapped = synonym_map.get(token)
        if mapped in allowed:
            return mapped
    return None


def orchestrator_node(state: AgentState) -> dict:
    """Supervisor node that picks the next specialist or delegates to Writer."""
    query = state["query"]
    done = state.get("steps_taken", [])
    iteration = state.get("iteration", 0) + 1
    max_iterations = state.get("max_iterations", 4)

    # Guardrail 1: Hard stop on max iterations so the graph can never loop
    if iteration > max_iterations:
        logger.warning("Max iterations (%d) reached; forcing writer.", max_iterations)
        return {
            "next_agent": "writer",
            "iteration": iteration,
            "trace": [f"Orchestrator (iter {iteration}): max iterations reached -> writer"],
        }

    available_workers = [w for w in ("rag", "search") if w not in done]

    # Guardrail 2: Both research specialists already ran -> time to write
    if not available_workers:
        return {
            "next_agent": "writer",
            "iteration": iteration,
            "trace": [f"Orchestrator (iter {iteration}): all research gathered -> writer"],
        }

    # Check clear multi-step requirements before asking the 0.5B model
    wants_rag = _needs_telecom_rag(query)
    wants_web = _needs_web_search(query)

    allowed = available_workers + ["writer"]

    system_prompt = (
        "You are a routing supervisor for a NovaTel telecom AI assistant.\n"
        "Choose ONLY ONE next step from the allowed options:\n"
        "- rag: use for NovaTel plans, prices, roaming, billing, or troubleshooting docs.\n"
        "- search: use for latest news, external industry trends, or live web facts.\n"
        "- writer: use when enough information is collected (or for simple greetings).\n"
        "Reply with ONE single word only."
    )
    user_prompt = (
        f"User Query: {query}\n"
        f"Already Completed: {done if done else 'none'}\n"
        f"Allowed Next Steps: {', '.join(allowed)}\n"
        "Next step:"
    )

    raw_output = invoke_llm(system_prompt, user_prompt, max_new_tokens=12)
    decision = _parse_decision(raw_output, allowed)

    # Smart safety net for 0.5B models on combined queries (e.g., RAG + Web Search)
    if decision is None:
        if wants_rag and "rag" in available_workers:
            decision = "rag"
        elif wants_web and "search" in available_workers:
            decision = "search"
        else:
            decision = "writer"
        reason = f"fallback from '{raw_output[:30]}'"
    elif decision == "writer":
        if wants_rag and "rag" in available_workers:
            decision = "rag"
            reason = "ensuring telecom docs are checked first"
        elif wants_web and "search" in available_workers:
            decision = "search"
            reason = "ensuring live web info is fetched first"
        else:
            reason = "LLM decision"
    else:
        reason = "LLM decision"

    logger.info("Orchestrator iter=%d -> %s (%s)", iteration, decision, reason)
    return {
        "next_agent": decision,
        "iteration": iteration,
        "trace": [f"Orchestrator (iter {iteration}): routed -> {decision} ({reason})"],
    }
