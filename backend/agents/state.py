"""Shared state and output shapes for all agents."""

import operator
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel

TaskType = Literal["qa", "architecture", "dependency", "bug_scan", "review"]


class Plan(BaseModel):
    task_type: TaskType


class Finding(BaseModel):
    chunk_label: str
    severity: Literal["low", "medium", "high"]
    description: str
    evidence: str  # copied exactly from the chunk
    fix: str
    confidence: float


class Findings(BaseModel):
    items: list[Finding]


class Step(BaseModel):
    text: str
    chunk_labels: list[str]
    evidence: str


class Explanation(BaseModel):
    steps: list[Step]


class AgentState(TypedDict, total=False):
    query: str
    repo_id: str
    task_type: TaskType
    focus_files: list[str]
    chunks: list[dict]
    explanation: list[dict]
    bugs: list[dict]
    review: list[dict]
    verified_findings: list[dict]
    unverified: list[dict]
    retry_count: int
    retry_needed: bool
    report: str
    trace: Annotated[list[dict], operator.add]  # one entry per agent run, for the UI
