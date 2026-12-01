"""
Web Search Agent.

Fetches up-to-date external information using the keyless `ddgs` (DuckDuckGo
Search) library, with safe error handling and strict snippet truncation to stay
within small local model context windows.
"""

import logging

from ddgs import DDGS

from app.config import invoke_llm, settings
from app.graph.state import AgentState

logger = logging.getLogger(__name__)

MAX_SNIPPET_CHARS = 220
MAX_TOTAL_SEARCH_CHARS = 1200


def _build_search_query(user_query: str) -> str:
    """Uses the local LLM to distill a clean, short web search query."""
    system_prompt = (
        "Rewrite the user's request into a short 4 to 7 word web search query "
        "for up-to-date external information. Output ONLY the search query."
    )
    refined = invoke_llm(system_prompt, user_query, max_new_tokens=24)
    first_line = refined.splitlines()[0].strip(" \"'`")
    if not first_line or len(first_line) > 100:
        return user_query[:90].strip()
    return first_line


def _run_ddgs_search(query: str, max_results: int) -> tuple[str, list[str]]:
    """Executes keyless DuckDuckGo search with graceful exception handling."""
    try:
        with DDGS() as ddgs:
            results = ddgs.text(query, max_results=max_results)
    except Exception as exc:
        logger.warning("DuckDuckGo search error: %s", exc)
        return f"Live web search temporarily unavailable ({exc}).", []

    if not results:
        return "No live web search results were returned.", []

    formatted_items: list[str] = []
    urls: list[str] = []

    for idx, item in enumerate(results, start=1):
        title = str(item.get("title", "Untitled")).strip()[:100]
        body = str(item.get("body", "")).strip()[:MAX_SNIPPET_CHARS]
        href = str(item.get("href", "")).strip()
        if href:
            urls.append(href)
        formatted_items.append(f"{idx}. {title}: {body} ({href})")

    combined = "\n".join(formatted_items)[:MAX_TOTAL_SEARCH_CHARS]
    return combined, urls


def search_agent_node(state: AgentState) -> dict:
    """Runs live web search and condenses snippets for the Writer Agent."""
    user_query = state["query"]
    search_query = _build_search_query(user_query)
    raw_results, urls = _run_ddgs_search(
        search_query, max_results=settings.SEARCH_MAX_RESULTS
    )

    if urls:
        system_prompt = (
            "You are a Web Research Specialist. Summarize the key up-to-date facts "
            "from the web snippets below in 3 to 5 concise bullet points. "
            "Stick strictly to the snippets."
        )
        user_prompt = (
            f"User Query: {user_query}\n\n"
            f"Web Snippets:\n{raw_results}\n\n"
            "Concise summary:"
        )
        search_notes = invoke_llm(system_prompt, user_prompt, max_new_tokens=200)
    else:
        search_notes = raw_results

    logger.info("Search Agent query='%s' -> %d URLs", search_query, len(urls))
    return {
        "search_context": search_notes,
        "search_sources": urls,
        "steps_taken": ["search"],
        "trace": [
            f"Web Search Agent: searched '{search_query}' -> found {len(urls)} results"
        ],
    }
