"""Deterministic checks on which tools an agent called, and how."""

from __future__ import annotations

from .models import Score, ToolCall, Trajectory


def _matches(expected: ToolCall, actual: ToolCall) -> bool:
    """Same tool, and every expected argument has the expected value.

    Arguments the dataset does not mention are ignored, so a case can pin only what matters.
    """
    return expected.name == actual.name and all(
        key in actual.args and actual.args[key] == value for key, value in expected.args.items()
    )


def _matched_in_order(expected: list[ToolCall], actual: list[ToolCall]) -> int:
    """Longest common subsequence: how many expected calls happened in the right order."""
    row = [0] * (len(actual) + 1)
    for want in expected:
        previous = row
        row = [0] * (len(actual) + 1)
        for i, got in enumerate(actual, 1):
            row[i] = previous[i - 1] + 1 if _matches(want, got) else max(previous[i], row[i - 1])
    return row[-1]


def _matched_any_order(expected: list[ToolCall], actual: list[ToolCall]) -> int:
    """Maximum bipartite matching, so one actual call never satisfies two expected calls."""
    owner: dict[int, int] = {}

    def assign(want: int, seen: set[int]) -> bool:
        for got, call in enumerate(actual):
            if got in seen or not _matches(expected[want], call):
                continue
            seen.add(got)
            if got not in owner or assign(owner[got], seen):
                owner[got] = want
                return True
        return False

    return sum(assign(i, set()) for i in range(len(expected)))


def score_trajectory(expected: Trajectory, actual: list[ToolCall]) -> Score:
    names = " -> ".join(call.name for call in actual) or "no tool calls"

    used_forbidden = sorted({call.name for call in actual} & set(expected.forbidden))
    if used_forbidden:
        reason = f"forbidden tool used: {', '.join(used_forbidden)}"
        return Score(metric="trajectory", value=0, reason=reason)
    if expected.max_calls is not None and len(actual) > expected.max_calls:
        reason = f"{len(actual)} tool calls, limit is {expected.max_calls}"
        return Score(metric="trajectory", value=0, reason=reason)

    match = _matched_any_order if expected.mode == "any_order" else _matched_in_order
    matched = match(expected.calls, actual)
    # In exact mode, unexpected extra calls lower the score too.
    total = len(expected.calls)
    if expected.mode == "exact":
        total = max(total, len(actual))
    value = matched / total if total else 1.0
    return Score(
        metric="trajectory",
        value=value,
        reason=f"{matched}/{total} calls matched ({expected.mode}); got {names}",
    )
