"""Run the same metrics as a LangSmith experiment (needs LANGSMITH_API_KEY)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langsmith import Client

from .judges import Judge
from .models import AgentRun, Case
from .runner import Agent, score_run


def make_target(agent: Agent) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def target(inputs: dict[str, Any]) -> dict[str, Any]:
        return agent(inputs["question"]).model_dump()

    return target


def make_evaluator(judge: Judge) -> Callable[..., dict[str, Any]]:
    """One LangSmith evaluator that returns every applicable metric."""

    def harness(outputs: dict[str, Any], reference_outputs: dict[str, Any]) -> dict[str, Any]:
        case = Case.model_validate(reference_outputs["case"])
        scores = score_run(case, AgentRun.model_validate(outputs), judge)
        return {
            "results": [{"key": s.metric, "score": s.value, "comment": s.reason} for s in scores]
        }

    return harness


def upload_dataset(client: Client, name: str, cases: list[Case]) -> None:
    """Create a dataset. An existing name is an error, so nothing is silently overwritten."""
    dataset = client.create_dataset(name)
    client.create_examples(
        dataset_id=dataset.id,
        examples=[
            {
                "inputs": {"question": case.question},
                "outputs": {"case": case.model_dump(mode="json")},
            }
            for case in cases
        ],
    )


def run_experiment(client: Client, dataset: str, agent: Agent, judge: Judge) -> Any:
    return client.evaluate(
        make_target(agent),
        data=dataset,
        evaluators=[make_evaluator(judge)],
        experiment_prefix="agent-eval",
        metadata={"judge": judge.name},
    )
