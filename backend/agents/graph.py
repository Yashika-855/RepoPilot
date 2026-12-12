"""Connect the seven agents with LangGraph. Each agent module defines run(state)."""

from langgraph.graph import END, START, StateGraph

from backend.agents import (
    bug_detector,
    explainer,
    orchestrator,
    repository,
    retrieval,
    reviewer,
    verifier,
)
from backend.agents.state import AgentState

ROUTES = {
    "qa": ["explainer"],
    "architecture": ["explainer"],
    "dependency": ["explainer"],
    "bug_scan": ["bug_detector"],
    "review": ["bug_detector", "reviewer"],
}
ANALYSTS = ["explainer", "bug_detector", "reviewer"]


def build_graph():
    g = StateGraph(AgentState)
    for module in (orchestrator, repository, retrieval, explainer, bug_detector, reviewer, verifier):
        g.add_node(module.__name__.split(".")[-1], module.run)
    g.add_edge(START, "orchestrator")
    g.add_edge("orchestrator", "repository")
    g.add_edge("repository", "retrieval")
    g.add_conditional_edges("retrieval", lambda s: ROUTES[s["task_type"]], ANALYSTS)
    for name in ANALYSTS:
        g.add_edge(name, "verifier")
    g.add_conditional_edges(
        "verifier",
        lambda s: "retrieval" if s.get("retry_needed") else END,
        ["retrieval", END],
    )
    return g.compile()
