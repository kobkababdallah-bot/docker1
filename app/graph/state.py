"""Shared LangGraph state definition passed across all agents."""

import operator
from typing import Annotated, Literal, TypedDict


class AgentState(TypedDict):
    query: str
    next_agent: Literal["rag", "search", "writer"]
    rag_context: str
    rag_sources: list[str]
    search_context: str
    search_sources: list[str]
    final_answer: str
    steps_taken: Annotated[list[str], operator.add]
    trace: Annotated[list[str], operator.add]
    iteration: int
    max_iterations: int
