import json

import pytest
from langchain_core.runnables import RunnableLambda

from agent_eval import AgentRun, Case, Document, LexicalJudge, LLMJudge
from agent_eval.judges import Verdict


class FakeModel:
    """Stands in for a chat model and records the prompts it receives."""

    def __init__(self, reply):
        self.reply = reply
        self.prompts = []

    def with_structured_output(self, schema):
        assert schema is Verdict

        def respond(messages):
            self.prompts.append(messages)
            return self.reply

        return RunnableLambda(respond)


CASE = Case(id="c", question="Refund window?", reference="30 days")
RUN = AgentRun(answer="30 days", documents=[Document(id="d", text="Refunds within 30 days")])


def test_llm_judge_scores_each_metric_with_its_own_evidence():
    model = FakeModel(Verdict(reasoning="mostly right", score=4))
    scores = LLMJudge(model).score(CASE, RUN)
    assert {s.metric: s.value for s in scores} == {
        "relevance": 0.75,
        "correctness": 0.75,
        "groundedness": 0.75,
    }
    sent = [json.loads(prompt[1].content) for prompt in model.prompts]
    assert [set(data) - {"question", "answer"} for data in sent] == [
        set(),
        {"reference"},
        {"evidence"},
    ]


def test_llm_judge_rejects_a_missing_verdict():
    with pytest.raises(ValueError, match="no usable verdict"):
        LLMJudge(FakeModel(None)).score(CASE, RUN)


def lexical(case, run):
    return {s.metric: s.value for s in LexicalJudge().score(case, run)}


def test_lexical_judge():
    assert lexical(CASE, RUN)["correctness"] == 1
    assert lexical(CASE, RUN)["groundedness"] == 1
    assert set(lexical(CASE, AgentRun(answer="")).values()) == {0}


def test_groundedness_is_scored_when_expected_documents_are_missing():
    case = Case(id="c", question="q", relevant_docs=["d"])
    assert lexical(case, AgentRun(answer="made up"))["groundedness"] == 0
