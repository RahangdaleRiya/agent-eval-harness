import pytest

from agent_eval.models import Document, ToolCall, Trajectory, load_dataset
from agent_eval.retrieval import score_retrieval
from agent_eval.trajectory import score_trajectory


def calls(*names):
    return [ToolCall(name=name) for name in names]


@pytest.mark.parametrize(
    ("mode", "actual", "value"),
    [
        ("exact", ["a", "b"], 1.0),
        ("exact", ["a", "b", "c"], 2 / 3),
        ("exact", ["b", "a"], 0.5),
        ("in_order", ["a", "x", "b"], 1.0),
        ("in_order", ["b", "a"], 0.5),
        ("any_order", ["b", "x", "a"], 1.0),
        ("any_order", ["a"], 0.5),
        ("in_order", [], 0.0),
    ],
)
def test_trajectory_modes(mode, actual, value):
    expected = Trajectory(mode=mode, calls=calls("a", "b"))
    assert score_trajectory(expected, calls(*actual)).value == pytest.approx(value)


def test_trajectory_compares_only_the_listed_arguments():
    expected = Trajectory(calls=[ToolCall(name="a", args={"id": 1})])
    assert score_trajectory(expected, [ToolCall(name="a", args={"id": 1, "x": 2})]).value == 1
    assert score_trajectory(expected, [ToolCall(name="a", args={"id": 2})]).value == 0


def test_any_order_never_counts_one_call_twice():
    expected = Trajectory(mode="any_order", calls=calls("a", "a"))
    assert score_trajectory(expected, calls("a")).value == 0.5


def test_any_order_finds_the_best_assignment():
    # The loose expectation must not steal the only call the strict one can use.
    strict = ToolCall(name="a", args={"id": 1})
    expected = Trajectory(mode="any_order", calls=[ToolCall(name="a"), strict])
    actual = [strict, ToolCall(name="a", args={"id": 2})]
    assert score_trajectory(expected, actual).value == 1


def test_forbidden_tool_and_call_limit_score_zero():
    assert score_trajectory(Trajectory(forbidden=["delete"]), calls("delete")).value == 0
    assert score_trajectory(Trajectory(calls=calls("a"), max_calls=1), calls("a", "a")).value == 0


def test_exact_with_no_expected_calls_means_no_tools_allowed():
    assert score_trajectory(Trajectory(mode="exact"), []).value == 1
    assert score_trajectory(Trajectory(mode="exact"), calls("a")).value == 0


def retrieval(relevant, retrieved):
    scores = score_retrieval(relevant, [Document(id=i, text="") for i in retrieved])
    return {s.metric.removeprefix("retrieval_"): s.value for s in scores}


def test_retrieval_metrics():
    expected = {"recall": 0.5, "precision": 0.5, "mrr": 0.5}
    assert retrieval(["a", "b"], ["x", "a", "a"]) == expected
    assert retrieval(["a"], []) == {"recall": 0, "precision": 0, "mrr": 0}
    assert retrieval([], []) == {"recall": 1, "precision": 1, "mrr": 1}


def test_dataset_errors_name_the_line(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text('{"id": "a", "question": "q"}\n{"id": "b"}\n')
    with pytest.raises(ValueError, match="data.jsonl:2"):
        load_dataset(path)
    path.write_text('{"id": "a", "question": "q"}\n{"id": "a", "question": "q"}\n')
    with pytest.raises(ValueError, match="duplicate case ids: a"):
        load_dataset(path)
