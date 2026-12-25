"""Command line: ``agent-eval run eval.yaml``.

Exit codes: 0 passed, 1 blocked by the gate, 2 could not run.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from .judges import Judge, LexicalJudge, LLMJudge
from .models import Report, load_dataset
from .report import to_markdown
from .runner import Agent, Gate, check_gate, evaluate


class Config(BaseModel):
    """Contents of eval.yaml. Paths are relative to the file."""

    model_config = ConfigDict(extra="forbid")

    agent: str
    dataset: Path
    baseline: Path | None = None
    judge: str = "lexical"
    gate: Gate = Field(default_factory=Gate)


def load_agent(spec: str) -> Agent:
    module_name, _, attribute = spec.partition(":")
    if not attribute:
        raise ValueError(f"agent must look like 'package.module:function', got '{spec}'")
    if "" not in sys.path:
        sys.path.insert(0, "")
    agent = getattr(importlib.import_module(module_name), attribute)
    if not callable(agent):
        raise ValueError(f"{spec} is not callable")
    return agent


def make_judge(name: str) -> Judge:
    return LexicalJudge() if name == "lexical" else LLMJudge.from_name(name)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def run(args: argparse.Namespace) -> int:
    raw = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    config = Config.model_validate(raw)
    root = args.config.parent
    cases = load_dataset(root / config.dataset)
    judge = make_judge(args.judge or config.judge)
    agent = load_agent(args.agent or config.agent)

    baseline = None
    if config.baseline and not args.update_baseline:
        path = root / config.baseline
        if not path.exists():
            raise FileNotFoundError(f"{path} not found, record it with --update-baseline")
        baseline = Report.model_validate_json(path.read_text(encoding="utf-8"))

    report = evaluate(agent, cases, judge, config.gate.min_case_score)
    problems = check_gate(report, config.gate, baseline)
    markdown = to_markdown(report, problems, baseline)
    print(markdown)
    if args.output:
        _write(args.output / "report.json", report.model_dump_json(indent=2) + "\n")
        _write(args.output / "report.md", markdown)

    if args.update_baseline:
        if not config.baseline:
            raise ValueError("set 'baseline' in the config before using --update-baseline")
        if problems:
            print("Baseline not updated: the run is blocked.", file=sys.stderr)
        else:
            _write(root / config.baseline, report.model_dump_json(indent=2) + "\n")
            print(f"Baseline written to {root / config.baseline}")
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agent-eval", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("run", help="evaluate an agent and apply the regression gate")
    command.add_argument("config", type=Path)
    command.add_argument("--agent", help="override the agent, as package.module:function")
    command.add_argument("--judge", help="'lexical' or a LangChain 'provider:model' name")
    command.add_argument("--output", type=Path, help="folder for report.json and report.md")
    command.add_argument("--update-baseline", action="store_true")
    args = parser.parse_args(argv)
    try:
        return run(args)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
