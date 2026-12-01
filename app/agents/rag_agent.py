"""
Telecom RAG Agent.

Retrieves the most relevant chunks from NovaTel's local FAISS knowledge base
and extracts concise, grounded facts for the Writer Agent.
"""

import logging

from app.config import invoke_llm
from app.graph.state import AgentState
from app.rag.vectorstore import retrieve_telecom_docs

logger = logging.getLogger(__name__)

MAX_CONTEXT_CHARS = 1800


def rag_agent_node(state: AgentState) -> dict:
    """Retrieves internal telecom documents and summarizes relevant facts."""
    query = state["query"]
    docs = retrieve_telecom_docs(query)

    sources: list[str] = []
    chunks: list[str] = []

    for doc in docs:
        src = str(doc.metadata.get("source", "internal_doc"))
        if src not in sources:
            sources.append(src)
        chunks.append(f"[{src}]\n{doc.page_content.strip()}")

    raw_context = "\n\n---\n\n".join(chunks)[:MAX_CONTEXT_CHARS]

    system_prompt = (
        "You are NovaTel's Internal Telecom Specialist. "
        "Extract ONLY factual details from the provided internal documents that "
        "help answer the user's question (prices, speeds, policies, troubleshooting steps). "
        "Do NOT invent facts. Keep your notes concise and bulleted."
    )
    user_prompt = (
        f"Internal Telecom Documents:\n{raw_context}\n\n"
        f"User Query: {query}\n\n"
        "Relevant factual notes:"
    )

    rag_notes = invoke_llm(system_prompt, user_prompt, max_new_tokens=220)
    logger.info("RAG Agent retrieved %d chunks from %s", len(docs), sources)

    return {
        "rag_context": rag_notes,
        "rag_sources": sources,
        "steps_taken": ["rag"],
        "trace": [
            f"RAG Agent: retrieved {len(docs)} chunks from {', '.join(sources)}"
        ],
    }
