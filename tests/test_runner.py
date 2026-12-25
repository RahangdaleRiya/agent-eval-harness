import pytest

from agent_eval import AgentRun, Case, LexicalJudge, evaluate
from agent_eval.runner import Gate, check_gate

CASES = [
    Case(id="one", question="colour sky", reference="blue sky colour"),
    Case(id="two", question="colour grass", reference="green grass colour"),
]


def good(question):
    return AgentRun(answer="blue sky colour" if "sky" in question else "green grass colour")


def worse(question):
    return good(question) if "sky" in question else AgentRun(answer="no idea")


def crashing(question):
    if "sky" in question:
        raise RuntimeError("tool down")
    return good(question)


def report(agent):
    return evaluate(agent, CASES, LexicalJudge())


def test_unchanged_agent_passes():
    assert check_gate(report(good), Gate(min_means={"correctness": 1}), report(good)) == []


def test_regression_is_blocked_by_mean_and_by_case():
    problems = check_gate(report(worse), Gate(), report(good))
    assert "correctness mean dropped from 1.00 to 0.50" in problems
    assert any(p.startswith("case two used to pass and now fails") for p in problems)


def test_one_crash_is_reported_and_other_cases_still_run():
    result = report(crashing)
    assert [case.passed for case in result.cases] == [False, True]
    assert check_gate(result, Gate()) == ["case one errored: RuntimeError: tool down"]


def test_minimum_for_an_unscored_metric_is_a_problem():
    assert check_gate(report(good), Gate(min_means={"trajectory": 1})) == [
        "trajectory has a minimum but was never scored"
    ]


def test_latency_limit():
    result = report(good)
    result.p95_latency_ms = 900
    assert check_gate(result, Gate(max_p95_latency_ms=500)) == ["p95 latency 900 ms is over 500 ms"]


def test_removed_case_and_changed_judge_are_blocked():
    smaller = evaluate(good, CASES[:1], LexicalJudge())
    removed = "case two passed in the baseline but was removed"
    assert check_gate(smaller, Gate(), report(good)) == [removed]
    other = report(good).model_copy(update={"judge": "other"})
    assert "not comparable" in check_gate(report(good), Gate(), other)[0]


def test_empty_dataset_is_an_error():
    with pytest.raises(ValueError, match="no cases"):
        evaluate(good, [], LexicalJudge())
