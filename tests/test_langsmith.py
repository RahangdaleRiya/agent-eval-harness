from unittest.mock import MagicMock
from uuid import uuid4

from langsmith import Client
from langsmith.evaluation import evaluate as langsmith_evaluate
from langsmith.schemas import Example

from agent_eval import AgentRun, Case, LexicalJudge
from agent_eval.langsmith_adapter import make_evaluator, make_target, upload_dataset

CASE = Case(id="c", question="colour sky", reference="blue sky colour")


def test_target_and_evaluator_run_inside_langsmith_without_uploading():
    example = Example(
        id=uuid4(),
        dataset_id=uuid4(),
        inputs={"question": CASE.question},
        outputs={"case": CASE.model_dump(mode="json")},
    )
    results = langsmith_evaluate(
        make_target(lambda question: AgentRun(answer="blue sky colour")),
        data=[example],
        evaluators=[make_evaluator(LexicalJudge())],
        client=Client(api_key="unused", api_url="http://localhost:1", auto_batch_tracing=False),
        upload_results=False,
    )
    row = next(iter(results))
    scores = {r.key: r.score for r in row["evaluation_results"]["results"]}
    assert scores == {"relevance": 1, "correctness": 1}


def test_upload_dataset_keeps_the_whole_case():
    client = MagicMock(spec=Client)
    upload_dataset(client, "name", [CASE])
    [example] = client.create_examples.call_args.kwargs["examples"]
    assert Case.model_validate(example["outputs"]["case"]) == CASE
