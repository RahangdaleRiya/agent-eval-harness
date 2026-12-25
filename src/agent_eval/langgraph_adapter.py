"""Turn a LangGraph run into an AgentRun the harness can score."""

from __future__ import annotations

from typing import Any

from langchain_core.documents import Document as LCDocument
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from .models import AgentRun, Document, ToolCall


def from_messages(messages: list[BaseMessage]) -> AgentRun:
    """Read tool calls, retrieved documents and the final answer from a message history.

    Documents come from tools declared with ``response_format="content_and_artifact"`` whose
    artifact is a list of LangChain documents. The id is ``document.id`` or ``metadata["id"]``.
    """
    calls: list[ToolCall] = []
    documents: list[Document] = []
    for message in messages:
        if isinstance(message, AIMessage):
            calls += [ToolCall(name=c["name"], args=c["args"]) for c in message.tool_calls]
        elif isinstance(message, ToolMessage) and isinstance(message.artifact, list):
            for item in message.artifact:
                if isinstance(item, LCDocument):
                    doc_id = item.id or item.metadata.get("id")
                    if doc_id is None:
                        raise ValueError("retrieved document has no id, cannot score retrieval")
                    documents.append(Document(id=str(doc_id), text=item.page_content))

    last = messages[-1] if messages else None
    answer = last.text if isinstance(last, AIMessage) and not last.tool_calls else ""
    return AgentRun(answer=str(answer), tool_calls=calls, documents=documents)


def run_graph(graph: Any, question: str, config: dict[str, Any] | None = None) -> AgentRun:
    """Invoke a compiled LangGraph graph that keeps its history in ``messages``."""
    state = graph.invoke({"messages": [HumanMessage(question)]}, config=config)
    return from_messages(state["messages"])
