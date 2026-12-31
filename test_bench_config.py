"""Operator settings, path constraints and portable batch metadata."""

import argparse
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import analyze_results
import bench_config as config
import run_all_bench as runner
from bench_clients import Model, make_client

HERE = config.HERE


def write_config(tmp_path, content):
    path = tmp_path / "comparison.local.toml"
    path.write_text(content, encoding="utf8")
    return path


def test_selected_paths_and_profiles(tmp_path, monkeypatch, capsys):
    local = write_config(
        tmp_path,
        f"""
[paths]
env_root = "{tmp_path.relative_to(HERE).as_posix()}/cache"
results_root = "{tmp_path.as_posix()}/results"
questions = "private/tasks.json"
provider_config = "../private/provider.json"
test_venv = "{tmp_path.as_posix()}/test venv"
[run]
agents = ["test-build", "kimix"]
tasks = "T11"
workers = 2
order_seed = 99
seeds = 3
agent_timeout = 11
allowed_skips = []
[middle]
repo = "recorder"
python = "bin/relay.exe"
source = "lib"
model_alias = "example"
[agents.kimix]
repo = "client"
executable = "venv/python.exe"
tools = []
args = []
[agents.test-build]
adapter = "kimix"
label = "Test build"
executable = "{Path(sys.executable).as_posix()}"
timeout = 21
max_context_size = 1024
thinking = true
thinking_effort = "high"
reasoning_key = "reasoning"
""",
    )
    monkeypatch.setattr(config, "LOCAL_CONFIG", local)
    monkeypatch.delenv("BENCH_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)
    settings = config.load_config()
    assert settings.paths.env_root == tmp_path / "cache"
    assert settings.paths.questions == HERE / "private/tasks.json"
    assert settings.paths.provider_config == HERE.parent / "private/provider.json"
    assert settings.middle.python == HERE / "recorder/bin/relay.exe"
    assert settings.middle.source == HERE / "recorder/lib"
    assert settings.targets["kimix"].executable == HERE / "client/venv/python.exe"
    assert settings.targets["kimix"].timeout == 11
    target = settings.targets["test-build"]
    assert target.repo == HERE / "client" and target.timeout == 21
    assert settings.agents == ["test-build", "kimix"] and settings.seeds == 3
    assert not settings.allowed_skips
    middle = SimpleNamespace(model_alias=settings.middle.model_alias, base_url="http://127.0.0.1:1/v1")
    model = Model.for_target(target, middle, {"api_key": "private", "max_context_size": 17})
    cfg = make_client(target).config(model)
    assert cfg["max_context_size"] == 1024 and cfg["reasoning_key"] == "reasoning"
    assert cfg["thinking_effort"] == "high" and "private" not in json.dumps(cfg)
    monkeypatch.setenv("BENCH_CONFIG", str(local))
    monkeypatch.setattr(sys, "argv", ["bench_config.py"])
    runpy.run_path(str(HERE / "bench_config.py"), run_name="__main__")
    paths = json.loads(capsys.readouterr().out)
    assert Path(paths["test_venv"]) == tmp_path / "test venv"
    assert set(paths) == {"env_root", "results_root", "test_venv"}
    args = runner.parse_args(
        [
            "--agents",
            "kimix",
            "--tasks",
            "T31",
            "--workers",
            "1",
            "--agent-timeout",
            "45",
            "--model-alias",
            "overridden",
            "--seeds",
            "1",
            "--kimix-repo",
            "other",
            "--kimix-python",
            "client.exe",
            "--nouphi-exe",
            "nouphi.exe",
            "--middle-repo",
            "relay",
            "--middle-python",
            "relay.exe",
            "--middle-source",
            "source",
            "--provider-config",
            "override.json",
            "--bench-json",
            "bank.json",
            "--dry-run",
        ]
    )
    effective = args.settings
    assert effective.workers == effective.seeds == 1 and effective.tasks == "T31"
    assert effective.middle.model_alias == "overridden" and effective.middle.repo == tmp_path / "relay"
    assert (
        effective.middle.python == tmp_path / "relay.exe" and effective.middle.source == tmp_path / "source"
    )
    assert effective.targets["kimix"].executable == tmp_path / "client.exe"
    assert effective.targets["nouphi"].executable == tmp_path / "nouphi.exe"
    assert effective.targets["test-build"].timeout == 45
    assert args.out.parent == tmp_path / "results"
    assert {local, tmp_path / "override.json", settings.paths.provider_config, tmp_path / "bank.json"} <= set(
        runner.private_files(args)
    )
    monkeypatch.setenv("BENCH_CONFIG", str(tmp_path / "missing"))
    assert config.load_config(local) == settings


@pytest.mark.parametrize(
    "bad",
    [
        "[run]\nunknown = 1",
        "run = 1",
        "agents = 1",
        "agents.nouphi = 1",
        "[run]\nagents = 'kimix'",
        "[run]\nagents = []",
        "[run]\norder_seed = 0.5",
        "[run]\nallowed_skips = ['*']",
        "[run]\nagent_timeout = nan",
        "[run]\nworkers = false",
        "[middle]\nmodel_alias = '_middle'",
        "[middle]\nrepo = ''",
        "[agents.nul]\nadapter = 'kimix'",
        "[agents.middle]\nadapter = 'nouphi'",
        "[agents.kimix]\nadapter = 'nouphi'",
        "[agents.kimix]\nthinking = 1",
        "[agents.nouphi]\nargs = ['--config']",
        "[agents.kimix]\ntools = ['../../tool.exe']",
        "[agents.nouphi]\napi_key = 'never'",
        "[agents.nouphi]\nlabel = 2",
        "[paths]\nresults_root = '.be/run'",
        "[paths]\nenv_root = '../outside'",
        "[paths]\nenv_root = '.git'",
        "[paths]\nquestions = '.be/tmp/bank.json'",
        "[paths]\nquestions = 'X:relative.json'",
    ],
)
def test_invalid_settings_fail_before_launch(tmp_path, bad):
    with pytest.raises(ValueError):
        config.load_config(write_config(tmp_path, bad))


def test_config_errors_are_cli_errors(tmp_path):
    with pytest.raises(SystemExit):
        config.parse_settings(argparse.ArgumentParser(), ["--config", str(tmp_path / "missing")])


def test_split_bank_loader_and_validation(tmp_path):
    bank = tmp_path / "bank"
    case = bank / "cases" / "cli" / "T99"
    case.mkdir(parents=True)
    (bank / "metadata.json").write_text('{"schema_version": 1}', encoding="utf-8")
    (case / "question.json").write_text('{"id": "T99", "prompt": "x"}', encoding="utf-8")
    (case / "answer.json").write_text('{"gold_files": {"a": "x"}}', encoding="utf-8")
    (case / "verify_gate.json").write_text('{"allowed_source": {"mode": "files"}}', encoding="utf-8")
    loaded = config.load_question_bank(bank)
    assert loaded == {
        "schema_version": 1,
        "tasks": [
            {
                "id": "T99",
                "prompt": "x",
                "verification": {"allowed_source": {"mode": "files"}, "gold_files": {"a": "x"}},
            }
        ],
    }
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "metadata.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid bench bank"):
        config.load_question_bank(broken)
    (case / "question.json").write_text('{"id": "T99", "verification": {}}', encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid question"):
        config.load_question_bank(bank)
    (case / "question.json").write_text('{"id": "T98"}', encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        config.load_question_bank(bank)
    empty = tmp_path / "empty"
    (empty / "cases").mkdir(parents=True)
    (empty / "metadata.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="no tasks"):
        config.load_question_bank(empty)


def test_plan_uses_named_targets_and_independent_relay(tmp_path):
    active = config.load_config()
    config_file = write_config(
        tmp_path,
        f"""
[paths]
questions = "{active.paths.questions.as_posix()}"
env_root = "{active.paths.env_root.as_posix()}"
results_root = "{tmp_path.as_posix()}/out"
[run]
agents = ["first", "second"]
tasks = "T11,T31"
seeds = 2
[middle]
python = "{active.middle.python.as_posix()}"
repo = "{active.middle.repo.as_posix()}"
[agents.first]
adapter = "nouphi"
executable = "{active.targets["nouphi"].executable.as_posix()}"
label = "Build A"
timeout = 456
[agents.second]
adapter = "nouphi"
executable = "{tmp_path.as_posix()}/missing.exe"
""",
    )
    assert runner.main(["--config", str(config_file), "--dry-run", "--mock-backend"]) == 0
    plan = runner.load_json(next(tmp_path.glob("out/*/dry_run_plan.json")))
    assert plan["mode"] == "first-vs-second" and plan["agents"] == ["first", "second"]
    assert plan["total_planned"] == 8 and plan["runnable_count"] == 4
    assert plan["targets"]["first"]["label"] == "Build A" and plan["provider_config"] is None
    for item in plan["items"]:
        assert item["runnable_env"] == (item["agent"] == "first")
        if item["agent"] == "first":
            assert "456.0" in item["agent_command_template"]
    args = [
        "--config",
        str(config_file),
        "--agents",
        "first",
        "--mock-backend",
        "--dry-run",
        "--middle-python",
        str(tmp_path / "missing.exe"),
        "--out",
        str(tmp_path / "plan"),
    ]
    assert runner.main(args) == 0
    assert runner.load_json(tmp_path / "plan/dry_run_plan.json")["runnable_count"] == 0


def test_single_profile_report_uses_archived_label(tmp_path):
    summary = dict(
        agents=["trial-build"],
        targets={"trial-build": {"label": "Archived name"}},
        runs=[dict(agent="trial-build", task_id="T11", status="completed", passed=False)],
    )
    runner.save_json(tmp_path / "benchmark_summary.json", summary)
    analysis = analyze_results.analyze(tmp_path)
    report = analyze_results.build_markdown_tables(analysis)
    assert analysis["paired"] is None
    assert "Archived name" in report and "Nouphi" not in report and "Kimix" not in report
    assert "tok ratio" not in report
