"""A small LangGraph support agent used to demonstrate the harness.

The planning step is rule-based instead of an LLM, so the example is free and gives the same
result on every run. The graph, tools and message history are the same shape as a real agent.
"""

from __future__ import annotations

import re
from uuid import uuid4

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from agent_eval import AgentRun, run_graph

ARTICLES = {
    "returns": "Items can be returned within 30 days of delivery for a full refund.",
    "shipping": "Standard shipping takes 3 to 5 business days. Express shipping takes 1 day.",
    "warranty": "Every laptop includes a 2 year warranty covering hardware defects.",
    "password": "Reset a password from the login page using the Forgot password link.",
}
ORDERS = {"1001": "shipped", "1002": "processing"}


def _words(text: str) -> set[str]:
    return {word.rstrip("s") for word in re.findall(r"[a-z0-9]+", text.lower()) if len(word) > 3}


@tool(response_format="content_and_artifact")
def search_articles(query: str) -> tuple[str, list[Document]]:
    """Search the help centre."""
    ranked = sorted(
        ((len(_words(query) & _words(f"{key} {text}")), key) for key, text in ARTICLES.items()),
        reverse=True,
    )
    docs = [Document(id=key, page_content=ARTICLES[key]) for hits, key in ranked[:1] if hits]
    return "\n".join(doc.page_content for doc in docs) or "No article found.", docs


@tool
def get_order_status(order_id: str) -> str:
    """Look up the status of an order."""
    status = ORDERS.get(order_id)
    return f"Order {order_id} is {status}." if status else f"Order {order_id} was not found."


def plan(state: MessagesState) -> dict:
    """Choose a tool for a new question, or answer from the tool result."""
    last = state["messages"][-1]
    if isinstance(last, ToolMessage):
        return {"messages": [AIMessage(last.text)]}
    question = last.text
    order = re.search(r"\border\D*(\d+)", question, re.IGNORECASE)
    if order:
        call = {"name": "get_order_status", "args": {"order_id": order.group(1)}}
    else:
        call = {"name": "search_articles", "args": {"query": question}}
    return {"messages": [AIMessage("", tool_calls=[{**call, "id": str(uuid4())}])]}


def plan_without_tools(state: MessagesState) -> dict:
    """A deliberate regression: answers from 'memory' and never calls a tool."""
    assert isinstance(state["messages"][-1], HumanMessage)
    return {"messages": [AIMessage("You can return items within 90 days.")]}


def build_graph(planner=plan):
    def route(state: MessagesState) -> str:
        return "tools" if state["messages"][-1].tool_calls else END

    graph = StateGraph(MessagesState)
    graph.add_node("plan", planner)
    graph.add_node("tools", ToolNode([search_articles, get_order_status]))
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", route, ["tools", END])
    graph.add_edge("tools", "plan")
    return graph.compile()


def agent(question: str) -> AgentRun:
    return run_graph(build_graph(), question)


def broken_agent(question: str) -> AgentRun:
    return run_graph(build_graph(plan_without_tools), question)
