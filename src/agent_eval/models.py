"""Data types shared by the whole harness."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    args: dict[str, Any] = Field(default_factory=dict)


class Document(BaseModel):
    id: str
    text: str


class Trajectory(BaseModel):
    """What the agent is expected to do with its tools."""

    model_config = ConfigDict(extra="forbid")

    # exact:     same calls, same order, nothing extra
    # in_order:  expected calls appear in order, extra calls allowed
    # any_order: expected calls all appear, extra calls allowed
    mode: Literal["exact", "in_order", "any_order"] = "in_order"
    calls: list[ToolCall] = Field(default_factory=list)
    forbidden: list[str] = Field(default_factory=list)
    max_calls: int | None = None


class Case(BaseModel):
    """One row of the golden dataset. Metrics without expectations are skipped."""

    model_config = ConfigDict(extra="forbid")

    id: str
    question: str
    reference: str | None = None
    relevant_docs: list[str] | None = None
    trajectory: Trajectory | None = None


class AgentRun(BaseModel):
    """What the agent actually did for one case."""

    answer: str
    tool_calls: list[ToolCall] = Field(default_factory=list)
    documents: list[Document] = Field(default_factory=list)


class Score(BaseModel):
    metric: str
    value: float = Field(ge=0, le=1)
    reason: str = ""


class CaseResult(BaseModel):
    id: str
    scores: list[Score] = Field(default_factory=list)
    latency_ms: float = 0
    error: str | None = None
    passed: bool = False


class Report(BaseModel):
    judge: str
    cases: list[CaseResult]
    means: dict[str, float]
    p95_latency_ms: float


def load_dataset(path: str | Path) -> list[Case]:
    cases = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            cases.append(Case.model_validate(json.loads(line)))
        except ValueError as exc:
            raise ValueError(f"{path}:{number}: invalid case: {exc}") from exc
    if not cases:
        raise ValueError(f"{path}: dataset is empty")
    ids = [case.id for case in cases]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"{path}: duplicate case ids: {', '.join(duplicates)}")
    return cases
