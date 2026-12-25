"""Run every case, score it, and decide whether the change may ship."""

from __future__ import annotations

import math
import time
from collections import defaultdict
from collections.abc import Callable
from statistics import fmean

from pydantic import BaseModel, ConfigDict, Field

from .judges import Judge
from .models import AgentRun, Case, CaseResult, Report, Score
from .retrieval import score_retrieval
from .trajectory import score_trajectory

Agent = Callable[[str], AgentRun]


class Gate(BaseModel):
    """Limits a run must respect."""

    model_config = ConfigDict(extra="forbid")

    min_case_score: float = Field(default=0.5, ge=0, le=1)
    min_means: dict[str, float] = Field(default_factory=dict)
    max_mean_drop: float = Field(default=0.05, ge=0, le=1)
    max_p95_latency_ms: float | None = None


def score_run(case: Case, run: AgentRun, judge: Judge) -> list[Score]:
    scores = judge.score(case, run)
    if case.relevant_docs is not None:
        scores += score_retrieval(case.relevant_docs, run.documents)
    if case.trajectory is not None:
        scores.append(score_trajectory(case.trajectory, run.tool_calls))
    return scores


def _run_case(agent: Agent, case: Case, judge: Judge, min_score: float) -> CaseResult:
    start = time.perf_counter()
    result = CaseResult(id=case.id)
    try:
        run = agent(case.question)
        result.latency_ms = (time.perf_counter() - start) * 1000
        result.scores = score_run(case, run, judge)
    except Exception as exc:  # one broken case must not hide the results of the others
        result.latency_ms = result.latency_ms or (time.perf_counter() - start) * 1000
        result.error = f"{type(exc).__name__}: {exc}"
    result.passed = result.error is None and all(s.value >= min_score for s in result.scores)
    return result


def evaluate(agent: Agent, cases: list[Case], judge: Judge, min_case_score: float = 0.5) -> Report:
    if not cases:
        raise ValueError("no cases to evaluate")
    results = [_run_case(agent, case, judge, min_case_score) for case in cases]
    by_metric: dict[str, list[float]] = defaultdict(list)
    for result in results:
        for score in result.scores:
            by_metric[score.metric].append(score.value)
    latencies = sorted(result.latency_ms for result in results)
    return Report(
        judge=judge.name,
        cases=results,
        means={metric: fmean(values) for metric, values in sorted(by_metric.items())},
        p95_latency_ms=latencies[math.ceil(0.95 * len(latencies)) - 1],
    )


def check_gate(report: Report, gate: Gate, baseline: Report | None = None) -> list[str]:
    """Return every reason the run should be blocked. An empty list means it passes."""
    problems = [f"case {c.id} errored: {c.error}" for c in report.cases if c.error]

    for metric, minimum in gate.min_means.items():
        mean = report.means.get(metric)
        if mean is None:
            problems.append(f"{metric} has a minimum but was never scored")
        elif mean < minimum:
            problems.append(f"{metric} mean {mean:.2f} is below the minimum {minimum:.2f}")

    limit = gate.max_p95_latency_ms
    if limit is not None and report.p95_latency_ms > limit:
        problems.append(f"p95 latency {report.p95_latency_ms:.0f} ms is over {limit:.0f} ms")

    if baseline is None:
        return problems

    if baseline.judge != report.judge:
        problems.append(
            f"baseline used judge '{baseline.judge}', this run used '{report.judge}': "
            "scores are not comparable, record a new baseline"
        )
        return problems

    for metric, before in baseline.means.items():
        now = report.means.get(metric)
        if now is None:
            problems.append(f"{metric} was in the baseline but is no longer scored")
        elif before - now > gate.max_mean_drop + 1e-9:
            problems.append(f"{metric} mean dropped from {before:.2f} to {now:.2f}")

    current = {case.id: case for case in report.cases}
    for old in baseline.cases:
        if not old.passed:
            continue
        case = current.get(old.id)
        if case is None:
            problems.append(f"case {old.id} passed in the baseline but was removed")
        elif not case.passed and not case.error:
            weak = [
                f"{s.metric} {s.value:.2f}" for s in case.scores if s.value < gate.min_case_score
            ]
            problems.append(f"case {old.id} used to pass and now fails: {', '.join(weak)}")
    return problems
