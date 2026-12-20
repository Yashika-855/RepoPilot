"""Connect the seven agents with LangGraph. Each agent module defines run(state)."""

import json
import logging
import time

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

log = logging.getLogger("repopilot.agents")

ROUTES = {
    "qa": ["explainer"],
    "architecture": ["explainer"],
    "dependency": ["explainer"],
    "bug_scan": ["bug_detector"],
    "review": ["bug_detector", "reviewer"],
}
ANALYSTS = ["explainer", "bug_detector", "reviewer"]


def summarize(name: str, out: dict) -> str:
    """One plain-language line about what an agent produced."""
    def n(key):
        return len(out.get(key) or [])

    if name == "orchestrator":
        return f"task type: {out.get('task_type')}"
    if name == "repository":
        return f"{n('focus_files')} likely file(s)"
    if name == "retrieval":
        return f"{n('chunks')} code chunk(s) retrieved"
    if name == "explainer":
        return f"{n('explanation')} explanation step(s)"
    if name == "bug_detector":
        return f"{n('bugs')} possible bug(s)"
    if name == "reviewer":
        return f"{n('review')} suggestion(s)"
    if name == "verifier":
        text = f"{n('verified_findings')} verified, {n('unverified')} unverified"
        return text + (" - retrying with more code" if out.get("retry_needed") else "")
    return ""


def timed(name, fn):
    """Log each agent's name, duration and output size, and add a trace entry for the UI."""

    def wrapper(state):
        start = time.perf_counter()
        try:
            out = fn(state)
        except Exception:
            log.warning("agent=%s failed after %.2fs", name, time.perf_counter() - start)
            raise
        seconds = time.perf_counter() - start
        size = len(json.dumps(out, default=str))
        log.info("agent=%s seconds=%.2f output_chars=%d", name, seconds, size)
        entry = {"agent": name, "seconds": round(seconds, 2), "output_chars": size,
                 "summary": summarize(name, out)}
        return {**out, "trace": [entry]}

    return wrapper


def build_graph():
    g = StateGraph(AgentState)
    for module in (orchestrator, repository, retrieval, explainer, bug_detector, reviewer, verifier):
        name = module.__name__.split(".")[-1]
        g.add_node(name, timed(name, module.run))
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
