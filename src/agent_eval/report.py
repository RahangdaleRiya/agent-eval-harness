"""Render a report as Markdown, readable in a terminal or a GitHub job summary."""

from __future__ import annotations

from .models import Report


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def to_markdown(report: Report, problems: list[str], baseline: Report | None = None) -> str:
    passed = sum(case.passed for case in report.cases)
    lines = [
        f"# Agent evaluation: {'FAILED' if problems else 'PASSED'}",
        "",
        f"{passed}/{len(report.cases)} cases passed. Judge: `{report.judge}`. "
        f"p95 latency: {report.p95_latency_ms:.0f} ms.",
        "",
        "| Metric | Mean | Baseline |",
        "|---|---|---|",
    ]
    for metric, mean in report.means.items():
        before = baseline.means.get(metric) if baseline else None
        lines.append(f"| {metric} | {mean:.2f} | {'-' if before is None else f'{before:.2f}'} |")

    lines += ["", "| Case | Result | Lowest score |", "|---|---|---|"]
    for case in report.cases:
        if case.error:
            detail = _cell(case.error)
        elif case.scores:
            worst = min(case.scores, key=lambda s: s.value)
            detail = f"{worst.metric} {worst.value:.2f}: {_cell(worst.reason)}"
        else:
            detail = "not scored"
        lines.append(f"| {_cell(case.id)} | {'pass' if case.passed else 'FAIL'} | {detail} |")

    if problems:
        lines += ["", "## Why it was blocked", ""]
        lines += [f"- {_cell(problem)}" for problem in problems]
    return "\n".join(lines) + "\n"
