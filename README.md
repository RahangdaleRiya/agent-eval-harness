# Agent Eval Harness

[![CI](https://github.com/RahangdaleRiya/agent-eval-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/RahangdaleRiya/agent-eval-harness/actions/workflows/ci.yml)

Regression testing for LLM agents. It runs an agent over a golden dataset, scores the answers, the
retrieval and the tool calls, and fails the CI build when a prompt, model or code change makes the
agent worse.

Built with LangGraph, LangChain and LangSmith.

## What it checks

| Area | Metrics | How |
|---|---|---|
| Answer quality | correctness, relevance, groundedness | LLM-as-a-judge with a 1 to 5 rubric per metric |
| Retrieval | recall, precision, MRR | labelled document ids |
| Tool use | trajectory | expected calls and arguments, order, forbidden tools, call limit |
| Operations | p95 latency, errors | measured on every run |

The build is blocked when a mean falls below its minimum, a mean drops too far from the saved
baseline, a case that used to pass now fails, a case errors, or latency goes over the limit.

## Quick start

No API key needed: the sample agent and the default judge both run offline.

```bash
git clone https://github.com/RahangdaleRiya/agent-eval-harness
cd agent-eval-harness
pip install -e ".[dev]"
agent-eval run examples/support_agent/eval.yaml
```

Now run a version of the agent that skips its tools and answers from "memory". The gate blocks it
and exits with code 1:

```bash
agent-eval run examples/support_agent/eval.yaml --agent examples.support_agent.agent:broken_agent
```

## Test your own agent

An agent is any function that takes a question and returns an `AgentRun`. For a LangGraph graph
that keeps its history in `messages`, the adapter does the conversion:

```python
from agent_eval import run_graph


def agent(question: str):
    return run_graph(my_compiled_graph, question)
```

To score retrieval and groundedness, declare the retrieval tool with
`response_format="content_and_artifact"` and return the LangChain documents as the artifact.

Each dataset line is one case. Leave out `reference`, `relevant_docs` or `trajectory` and those
metrics are skipped:

```json
{"id": "order-status", "question": "Where is my order 1001?", "reference": "Order 1001 is shipped.", "trajectory": {"mode": "exact", "calls": [{"name": "get_order_status", "args": {"order_id": "1001"}}]}}
```

Trajectory modes: `exact` (nothing extra), `in_order` (extra calls allowed) and `any_order`.

Copy [`eval.yaml`](examples/support_agent/eval.yaml), point it at your agent and dataset, then
record a baseline and commit it:

```bash
agent-eval run eval.yaml --update-baseline
```

## Choose a judge

| Judge | Use it for | Cost |
|---|---|---|
| `lexical` (default) | catching broken pipelines on every commit | free, deterministic |
| `provider:model` | measuring real answer quality | one model call per metric per case |

```bash
pip install -e ".[openai]"      # or ".[anthropic]"
agent-eval run eval.yaml --judge openai:<model>
```

A baseline only counts for the judge that produced it. Comparing across judges is blocked.

## LangSmith

With `LANGSMITH_API_KEY` set, the same metrics run as a LangSmith experiment:

```python
from langsmith import Client
from agent_eval.langsmith_adapter import run_experiment, upload_dataset

client = Client()
upload_dataset(client, "support-agent", cases)
run_experiment(client, "support-agent", agent, judge)
```

## Limits

- The lexical judge compares words, not meaning. Paraphrases score low, and "not refundable" can
  score close to "refundable". Use an LLM judge before trusting correctness.
- LLM judges are noisy. Check a sample against human labels, and set `max_mean_drop` above the
  variation you see between identical runs.
- The sample agent plans with rules instead of an LLM so that CI is repeatable. It demonstrates the
  harness and says nothing about how a real model performs.
- Cases run one at a time, and each is a single question rather than a conversation.

## Development

```bash
pytest
ruff check . && ruff format --check .
```

MIT licensed.
