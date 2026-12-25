import json
import shutil
from pathlib import Path

import pytest

from agent_eval.cli import main
from examples.support_agent.agent import agent

EXAMPLE = Path("examples/support_agent")
BROKEN = "examples.support_agent.agent:broken_agent"


@pytest.fixture
def config(tmp_path):
    shutil.copytree(EXAMPLE, tmp_path / "example")
    return tmp_path / "example" / "eval.yaml"


def test_langgraph_run_is_captured():
    run = agent("How fast is express shipping?")
    assert [call.name for call in run.tool_calls] == ["search_articles"]
    assert [doc.id for doc in run.documents] == ["shipping"]
    assert "1 day" in run.answer


def test_sample_agent_passes_against_the_committed_baseline(config, tmp_path):
    assert main(["run", str(config), "--output", str(tmp_path / "out")]) == 0
    assert json.loads((tmp_path / "out" / "report.json").read_text())["judge"] == "lexical"
    assert "PASSED" in (tmp_path / "out" / "report.md").read_text()


def test_broken_agent_is_blocked(config, capsys):
    assert main(["run", str(config), "--agent", BROKEN]) == 1
    assert "used to pass and now fails" in capsys.readouterr().out


def test_blocked_run_cannot_replace_the_baseline(config):
    baseline = config.parent / "baseline.json"
    before = baseline.read_text()
    assert main(["run", str(config), "--agent", BROKEN, "--update-baseline"]) == 1
    assert baseline.read_text() == before


def test_missing_baseline_is_a_setup_error(config, capsys):
    (config.parent / "baseline.json").unlink()
    assert main(["run", str(config)]) == 2
    assert "--update-baseline" in capsys.readouterr().err
