"""Unit tests and dry-run tests for run_all_bench.py.

Run with:
    python -m pytest test_run_all_bench.py -v
(Mock-LLM integration tests live in test_run_all_bench_mock.py.)
"""

from __future__ import annotations

import argparse
import json
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

import bench_clients
import bench_evidence
import bench_relay
import run_all_bench as rab
from bench_config import BUILTIN_AGENTS, load_config

settings = load_config()

HERE = Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def bench() -> dict:
    return rab.load_bench(settings.paths.questions)


def test_bench_questions_json_schema_and_prompts_bitwise(bench: dict) -> None:
    assert bench["schema_version"] == 1
    assert len(bench["tasks"]) == 54
    ids = [t["id"] for t in bench["tasks"]]
    assert ids == [f"T{i:02d}" for i in range(1, 55)]
    for t in bench["tasks"]:
        assert rab.verify_prompt_integrity(t), f"prompt hash mismatch on {t['id']}"
        # Tamper detection: bit-level single-byte change must fail bitwise check
        bad = dict(t)
        bad["prompt"] = t["prompt"][:-1] + ("!" if t["prompt"][-1] != "!" else "?")
        assert not rab.verify_prompt_integrity(bad)
        if t["setup"]["type"] == "inline_files":
            for rel, content in t["setup"]["files"].items():
                assert rab.sha256_text(content) == t["setup"]["file_sha256"][rel]


def test_prepare_workspace_reset_and_no_git(bench: dict, tmp_path: Path) -> None:
    t11 = next(t for t in bench["tasks"] if t["id"] == "T11")
    ws = tmp_path / "ws"
    info = rab.prepare_workspace(t11, ws, tmp_path / "templates")
    assert info["kind"] == "inline_files"
    assert all(info["file_hashes_ok"].values())
    assert not (ws / ".git").exists()

    # Simulate previous agent test run polluting workspace
    (ws / "solution.py").write_text("# previous agent garbage\n", encoding="utf-8")
    (ws / "extra_notes.txt").write_text("junk", encoding="utf-8")
    (ws / ".git").mkdir()

    # Reset for next run on exact same workspace path
    info2 = rab.prepare_workspace(t11, ws, tmp_path / "templates")
    assert all(info2["file_hashes_ok"].values())
    assert not (ws / "extra_notes.txt").exists()
    assert not (ws / ".git").exists()
    assert (ws / "solution.py").read_text(encoding="utf-8") == t11["setup"]["files"]["solution.py"]


def test_copy_tree_clean_strips_git_and_restores(tmp_path: Path) -> None:
    src = tmp_path / "template"
    (src / ".git" / "refs").mkdir(parents=True)
    (src / ".git" / "HEAD").write_text("ref: refs/heads/main")
    (src / "pkg").mkdir()
    (src / "pkg" / "a.py").write_text("x = 1\n", encoding="utf-8")
    dst = tmp_path / "work"
    (src / ".template_complete").touch()
    task = {"id": src.name, "setup": {"type": "repo"}}
    info = rab.prepare_workspace(task, dst, tmp_path)
    assert info["kind"] == "repo_template" and not info["git_present"]
    assert not (dst / ".template_complete").exists()
    assert not (dst / ".git").exists()
    assert (dst / "pkg" / "a.py").read_text(encoding="utf-8") == "x = 1\n"
    (dst / "pkg" / "a.py").write_text("x = 999\n", encoding="utf-8")
    rab.copy_tree_clean(src, dst)
    assert (dst / "pkg" / "a.py").read_text(encoding="utf-8") == "x = 1\n"


def test_token_buckets_mutually_exclusive() -> None:
    records = [
        {"type": "request", "usage": {"prompt_tokens": 99999, "completion_tokens": 99999}},
        {
            "type": "response",
            "status": "ok",
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 200,
                "total_tokens": 1200,
                "prompt_tokens_details": {"cached_tokens": 600},
                "completion_tokens_details": {"reasoning_tokens": 150},
            },
        },
        {
            "type": "response",
            "status": "ok",
            "usage": {"prompt_tokens": 500, "completion_tokens": 50, "cached_tokens": 0},
        },
    ]
    b = bench_evidence.aggregate_token_buckets(records)
    assert b["uncached_input_tokens"] == 900  # (1000-600) + (500-0)
    assert b["cache_read_tokens"] == 600
    assert b["output_tokens"] == 250
    # reasoning_tokens (150) is a subset of output_tokens and never added again
    assert b["reasoning_tokens_subset_of_output"] == 150
    assert b["total_tokens"] == 900 + 600 + 250 == b["prompt_tokens"] + b["completion_tokens"]


def test_collect_session_records_offsets_and_session_isolation(tmp_path: Path) -> None:
    sdir = tmp_path / "streams"
    sdir.mkdir()
    f1 = sdir / "session-old.jsonl"
    # Pre-existing history in session-old from an earlier run
    f1.write_text(
        json.dumps(
            {
                "type": "request",
                "ts": 1,
                "session_id": "session-old",
                "body": {"messages": [{"role": "user", "content": "PROMPT_BENCHMARK_XYZ"}]},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    offsets = {str(f1): f1.stat().st_size}
    # Now append a previous prompt's continuation to f1 and create a new file for session-new
    with open(f1, "a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "type": "response",
                    "ts": 2,
                    "session_id": "session-old",
                    "status": "ok",
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                }
            )
            + "\n"
        )
    f2 = sdir / "session-new.jsonl"
    prompt_text = "Solve this exact benchmark specification. Bitwise check."
    with open(f2, "w", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "type": "request",
                    "ts": 10,
                    "session_id": "session-new",
                    "body": {
                        "messages": [
                            {"role": "system", "content": "s"},
                            {"role": "user", "content": "wrap: " + prompt_text},
                        ]
                    },
                }
            )
            + "\n"
        )
        fh.write(
            json.dumps({"type": "chunk", "ts": 11, "session_id": "session-new", "chunk": {"choices": []}})
            + "\n"
        )
        fh.write(
            json.dumps(
                {
                    "type": "response",
                    "ts": 12,
                    "session_id": "session-new",
                    "status": "ok",
                    "usage": {
                        "prompt_tokens": 50,
                        "completion_tokens": 5,
                        "prompt_tokens_details": {"cached_tokens": 10},
                    },
                }
            )
            + "\n"
        )

    sid, recs, src = bench_evidence.collect_session_records(sdir, offsets, prompt_text)
    assert sid == "session-new"
    assert src == "session-new.jsonl"
    assert len(recs) == 3
    assert all(r["session_id"] == "session-new" for r in recs)
    prof, extra = bench_evidence.build_session_profile(
        session_id=sid,
        records=recs,
        agent_wall_time_sec=1.25,
        analyze_report={"sessions": {}, "requests": []},
        source_jsonl=src,
    )
    assert prof["summary"]["llm_requests_streamed_record"] == 1
    assert prof["summary"]["stream_chunks"] == 1
    assert prof["summary"]["cache_read_tokens"] == 10
    assert prof["summary"]["uncached_input_tokens"] == 40
    assert "markdown" in extra and "session-new" in extra["markdown"]


def test_session_id_formula_matches_kimix_middle() -> None:
    if bench_evidence.xxhash is None:
        pytest.skip("xxhash not available on host python")
    key = "bench-test-session-key-123"
    ours = bench_evidence.compute_middle_session_id_from_key(key)
    # Verify exact formula against the repo's own functions using kimix venv python
    code = (
        "import sys; sys.path.insert(0, sys.argv[1])\n"
        "from kimix.middle.ring import extract_session_key\n"
        "from kimix.middle.analyze import MiddleAnalyzer\n"
        f"k = extract_session_key({{'user': None}}, {{'x-kimix-session': {key!r}}})\n"
        "print(MiddleAnalyzer._session_id(k, {}))\n"
    )
    cp = subprocess.run(
        [str(settings.middle.python), "-c", code, str(settings.middle.source)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert cp.returncode == 0, cp.stderr
    assert cp.stdout.strip() == ours


def test_verify_bench_gold_and_base_classeval(bench: dict) -> None:
    import verify_bench

    t11 = next(t for t in bench["tasks"] if t["id"] == "T11")
    gold = verify_bench.verify_task(t11, "", mode="gold")
    base = verify_bench.verify_task(t11, "", mode="base")
    assert gold["passed"] is True, gold
    assert base["passed"] is False


def test_verify_bench_classifies_untouched_candidate_workspace(bench: dict, tmp_path: Path) -> None:
    import verify_bench

    t11 = next(t for t in bench["tasks"] if t["id"] == "T11")
    ws = tmp_path / "ws"
    rab.prepare_workspace(t11, ws, tmp_path)
    # Candidate copies only allowed source files (solution.py); touching smoke_check.py must not matter
    (ws / "smoke_check.py").write_text("raise SystemExit(1)\n", encoding="utf-8")
    res = verify_bench.verify_task(t11, str(ws), mode="candidate")
    assert res["passed"] is False
    assert res["candidate_files_copied"] == ["solution.py"]


def test_build_agent_env_path_and_maven(tmp_path) -> None:
    cfg = {
        "node_cmd": str(tmp_path / "node20/node.exe"),
        "jdk_home": str(tmp_path / "jdk11"),
        "maven_cmd": str(tmp_path / "maven/bin/mvn.cmd"),
        "maven_settings_xml": str(tmp_path / "settings.xml"),
        "m2_repo": str(tmp_path / "m2"),
    }
    task_java = {"environment": {"runtime_family": "jdk11_maven"}}
    env = rab.build_agent_env(task_java, cfg, base_env={"PATH": "host"})
    assert env["JAVA_HOME"] == cfg["jdk_home"]
    assert env["PATH"].split(";")[0] == str(tmp_path / "jdk11/bin")
    assert f"-Dmaven.repo.local={cfg['m2_repo']}" in env["MAVEN_ARGS"]
    assert env["CI"] == ""
    task_node = {"environment": {"runtime_family": "node20_jest"}}
    env_n = rab.build_agent_env(task_node, cfg, base_env={"PATH": "host"})
    assert env_n["PATH"].split(";")[0] == str(tmp_path / "node20")


@pytest.mark.parametrize("entry", ["agent.py", "run_all_bench.py"])
def test_dry_run_main_writes_plan_without_starting_processes(tmp_path, monkeypatch, entry):
    out = tmp_path / "dry"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            entry,
            "--dry-run",
            "--mock-backend",
            "--tasks",
            "T11,T21,T25",
            "--seeds",
            "1",
            "--agents",
            "kimix,nouphi",
            "--out",
            str(out),
        ],
    )
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(HERE / entry), run_name="__main__")
    assert exit_info.value.code == 0
    plan = json.loads((out / "dry_run_plan.json").read_text(encoding="utf-8"))
    assert plan["dry_run"] is True
    assert plan["total_planned"] == 6
    assert plan["agents"] == ["kimix", "nouphi"]
    assert plan["analyze_enabled"] is True and plan["session_stream_jsonl"] is True
    # Middle must NOT have been started during dry-run
    assert not (out / "middle").exists()


def test_collect_session_records_backtick_normalization(tmp_path: Path) -> None:
    sdir = tmp_path / "streams"
    sdir.mkdir()
    prompt_text = "Run `python bin/test` and inspect sympy/units/tests/test_x.py` file."
    content_with_wrapped_path = prompt_text.replace(
        "sympy/units/tests/test_x.py", "`sympy/units/tests/test_x.py`"
    )
    (sdir / "session-k.jsonl").write_text(
        json.dumps(
            {
                "type": "request",
                "ts": 5,
                "session_id": "session-k",
                "body": {"messages": [{"role": "user", "content": content_with_wrapped_path}]},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    sid, recs, _ = bench_evidence.collect_session_records(sdir, {}, prompt_text)
    assert sid == "session-k" and len(recs) == 1


def test_repair_sessions_synthetic(tmp_path, monkeypatch, capsys):
    results_dir = tmp_path / "res"
    rdir = results_dir / "kimix" / "T05"
    sdir = results_dir / "middle" / "streams"
    rdir.mkdir(parents=True)
    sdir.mkdir(parents=True)
    prompt = "Fix path `a/b/c.py` issue"  # Kimix wraps path with extra backticks
    pfile = rdir / "prompt.txt"
    pfile.write_bytes(prompt.encode("utf-8"))
    approx_start = pfile.stat().st_mtime
    # Write session jsonl with matching timestamp and backtick-wrapped path
    content = prompt.replace("a/b/c.py", "`a/b/c.py`")
    with open(sdir / "session-abc123.jsonl", "w", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "type": "request",
                    "ts": approx_start + 0.5,
                    "request_id": "r1",
                    "session_id": "session-abc123",
                    "model": "m",
                    "stream": True,
                    "body": {"messages": [{"role": "user", "content": content}]},
                }
            )
            + "\n"
        )
        fh.write(
            json.dumps(
                {
                    "type": "response",
                    "ts": approx_start + 3,
                    "request_id": "r1",
                    "session_id": "session-abc123",
                    "status": "ok",
                    "message": {"role": "assistant", "content": "done"},
                    "usage": {"prompt_tokens": 500, "completion_tokens": 20},
                }
            )
            + "\n"
        )
    summary = {
        "runs": [
            {
                "run_id": "x",
                "task_id": "T05",
                "agent": "kimix",
                "seed_index": 0,
                "status": "completed",
                "passed": True,
                "session_id": None,
                "total_tokens": 0,
                "result_dir": str(rdir),
                "agent_wall_time_sec": 4.0,
                "process": {"wall_time_sec": 4.0},
                "prompt_delivered_verbatim": False,
            }
        ],
        "agents": ["kimix"],
        "by_agent": {},
    }
    rab.save_json(results_dir / "benchmark_summary.json", summary)
    rab.save_json(
        rdir / "middle_analyze_snapshot.json",
        {"sessions": {"session-abc123": {"agent_loops": 1, "tool_calls": 0}}, "requests": []},
    )
    monkeypatch.setattr(sys, "argv", ["repair_sessions.py", "--results", str(results_dir)])
    runpy.run_path(str(HERE / "repair_sessions.py"), run_name="__main__")
    output = capsys.readouterr().out
    assert "repaired 1 runs" in output and "kimix T05 -> session-abc123 tokens=520" in output
    out = json.loads((rdir / "run_result.json").read_text(encoding="utf-8"))
    assert out["session_id"] == "session-abc123"
    assert out["total_tokens"] == 520
    assert out["uncached_input_tokens"] == 500
    summary2 = json.loads((results_dir / "benchmark_summary.json").read_text(encoding="utf-8"))
    assert summary2["by_agent"]["kimix"]["mean_total_tokens"] == 520


@pytest.mark.parametrize("index", range(30, 54), ids=[f"T{i}" for i in range(31, 55)])
def test_cli_task_grade_both_ways(bench, index, tmp_path):
    import verify_bench

    task = bench["tasks"][index]
    cfg = rab.load_json(settings.paths.env_root / "runtime_config.json")
    cfg["tmp_root"] = str(tmp_path / "verify")
    base = verify_bench.verify_task(task, "", mode="base", runtime_config=cfg)
    assert not base["passed"] and base.get("returncode") == 1 and "NotImplementedError" in base["stderr_tail"]
    ws = tmp_path / "work"
    rab.prepare_workspace(task, ws, tmp_path)
    for rel, text in task["verification"]["gold_files"].items():
        (ws / rel).write_bytes(text.encode())
    (ws / "test_official.py").write_text("raise AssertionError")
    candidate = verify_bench.verify_task(task, ws, runtime_config=cfg)
    assert candidate["passed"] and len(candidate["checks_passed"]) == 8, candidate
    assert set(candidate["candidate_files_copied"]) == set(task["verification"]["gold_files"])
    cp = subprocess.run(
        [cfg["python_executables"]["python3.12_cli"], "smoke_check.py"],
        cwd=ws,
        env=rab.clean_env(tmp_path / "home"),
        capture_output=True,
        timeout=15,
    )
    rab.remove_tree(ws)
    assert cp.returncode == 0, cp.stderr


@pytest.mark.parametrize(
    "args",
    [
        ["--agents", "not-a-profile"],
        ["--agents", "kimix,kimix"],
        ["--seeds", "0"],
        ["--workers", "-1"],
        ["--agent-timeout", "0"],
        ["--agents", ""],
    ],
)
def test_invalid_args(args):
    with pytest.raises(SystemExit):
        rab.parse_args(args)


def test_protected_paths_and_profiles(tmp_path, monkeypatch):
    import reset_env

    monkeypatch.setenv("OPENAI_API_KEY", "not-for-clients")
    monkeypatch.setenv("PYTHONPATH", "host")
    env = rab.clean_env(tmp_path / "profile")
    assert "OPENAI_API_KEY" not in env and "PYTHONPATH" not in env
    assert env["HOME"] == env["USERPROFILE"] and env["PIP_NO_INDEX"] == "1"
    keep = tmp_path / "keep"
    keep.write_bytes(b"private")
    with reset_env.exclusive_files([keep]):
        with pytest.raises(PermissionError):
            keep.read_bytes()
    reset_env.reset(tmp_path)
    for folder in ("tmp", "workspaces"):
        (tmp_path / folder / "stale").write_text("old")
    reset_env.reset(tmp_path)
    assert keep.read_bytes() == b"private"
    assert not list((tmp_path / "tmp").iterdir())
    assert not list((tmp_path / "workspaces").iterdir())
    for target in (HERE, HERE.parent, HERE / "../bad"):
        with pytest.raises(ValueError):
            reset_env.reset(target)


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
def test_verifier_patch_in_nested_checkout(tmp_path, monkeypatch, newline):
    from verify_bench import apply_git_patch

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    monkeypatch.setenv("GIT_DIR", str(tmp_path / ".git"))
    dest = tmp_path / "scratch" / "verifier"
    dest.mkdir(parents=True)
    (tmp_path / "sample").write_bytes(b"old\n")
    (dest / "sample").write_bytes(b"old" + newline)
    apply_git_patch(dest, "--- a/sample\n+++ b/sample\n@@ -1 +1 @@\n-old\n+new\n", tmp_path)
    assert (dest / "sample").read_bytes().splitlines() == [b"new"]
    assert (tmp_path / "sample").read_bytes() == b"old\n"


def test_no_reusing_results(tmp_path):
    with pytest.raises(SystemExit):
        rab.parse_args(["--out", str(tmp_path)])
    with pytest.raises(SystemExit):
        rab.parse_args(["--out", str(settings.paths.env_root / "tmp/danger")])


def test_conflicting_streams_never_guessed(tmp_path):
    for sid in ("a", "b"):
        (tmp_path / (sid + ".jsonl")).write_text(
            json.dumps(
                dict(type="request", session_id=sid, body=dict(messages=[dict(role="user", content="test")]))
            )
            + "\n{",
            encoding="utf8",
        )
    assert bench_evidence.collect_session_records(tmp_path, {}, "test") == (None, [], None)
    assert bench_evidence.collect_session_records(tmp_path, {}, "absent") == (None, [], None)
    assert bench_evidence.collect_session_records(tmp_path / "missing", {}, "test") == (None, [], None)


def test_invalid_setup_and_private_source(tmp_path):
    import verify_bench

    ws = tmp_path / "ws"
    with pytest.raises(ValueError):
        rab.write_inline_setup_files(dict(setup=dict(files={"../bad": "x"}, file_sha256={"../bad": "x"})), ws)
    with pytest.raises(ValueError):
        rab.write_inline_setup_files(dict(setup=dict(files={"name": "missing"})), ws)
    ws.mkdir()
    protected = tmp_path / "file"
    protected.write_bytes(b"keep")
    (ws / "solution.py").hardlink_to(protected)
    with pytest.raises(ValueError):
        verify_bench.collect_candidate_source(
            ws, tmp_path / "output", dict(mode="files", files=["solution.py"])
        )


def test_missing_native_history_and_bad_preflight(tmp_path, bench):
    task = bench["tasks"][10]
    assert not rab.task_env_ready(task, {}, tmp_path, None)[0]
    assert not rab.task_env_ready(task, {}, tmp_path, {"T11": {"env_ready": True, "task_digest": "old"}})[0]
    preflight = {"T11": {"env_ready": True, "task_digest": rab.task_digest(task)}}
    assert not rab.task_env_ready(task, {}, tmp_path, preflight)[0]
    assert not rab.archive_native(tmp_path / "absent", tmp_path / "result")


def test_local_provider_translation(tmp_path):
    provider = dict(
        model="k3.2-flash",
        type="kimi",
        url="http://127.0.0.1:1/v1",
        api_key="fake-upstream",
        max_context_size=1000000,
        capabilities=["thinking"],
        thinking_effort="max",
        services={"other": {}},
    )
    middle = bench_relay.MiddleServer(settings=settings.middle, provider_config=provider, middle_dir=tmp_path)
    config = middle.write_config()
    assert (
        config[middle.model_alias]["type"] == "openai_legacy" and "services" not in config[middle.model_alias]
    )
    assert config["_middle"]["analyze"] and config["_middle"]["stream_log"]
    for agent in BUILTIN_AGENTS:
        target = settings.targets[agent]
        client = json.dumps(rab.make_client(target).config(rab.Model.for_target(target, middle, provider)))
        assert (
            "fake-upstream" not in client
            and middle.base_url in client
            and str(target.max_context_size or 1000000) in client
        )
    middle.stop()
    assert not middle.config_path.exists()


def test_task_selection(bench):
    def select(tasks="all", subset=None):
        return rab.select_task_ids(bench, argparse.Namespace(tasks=tasks, subset=subset))

    assert len(select()) == 54
    assert select("t31,T11,T11") == ["T11", "T31"]
    assert len(select(subset="starter12")) == 12
    assert len(select(subset="calibration18")) == 18
    with pytest.raises(ValueError):
        select("T99")


def test_timeout_closes_job(tmp_path):
    import sys

    result = rab.run_subprocess_bounded(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        cwd=tmp_path,
        env=rab.clean_env(tmp_path / "home"),
        stdin_text=None,
        timeout_s=0.2,
        out_path=tmp_path / "out",
        err_path=tmp_path / "err",
    )
    assert result["timed_out"] and result["returncode"] and result["wall_time_sec"] < 10


def test_usage_and_content():
    assert bench_evidence.normalize_usage({}) is None
    assert (
        bench_evidence.normalize_usage({"prompt_tokens": "bad", "reasoning_tokens": 2})["prompt_tokens"] == 0
    )
    assert bench_evidence.flatten_content(["one", {"text": "two"}, {}]) == "one\ntwo"
    assert bench_evidence.flatten_content(None) == ""
    assert bench_evidence.summarize([], ["kimix"])["kimix"]["pass_rate"] is None


def test_pairing_and_report_by_seed(tmp_path):
    import analyze_results as ar
    import build_report

    rows = []
    for seed in range(2):
        for agent, tokens in (("nouphi", 15), ("kimix", 10)):
            rows.append(
                dict(
                    agent=agent,
                    task_id="T35",
                    seed_index=seed,
                    status="completed",
                    passed=seed == 0 or agent == "kimix",
                    total_tokens=tokens,
                    output_tokens=5,
                    uncached_input_tokens=tokens - 5,
                    middle_session_id_in_report=True,
                    single_session=True,
                    prompt_sha256_verified=True,
                    result_dir=str(tmp_path),
                )
            )
    rab.save_json(
        tmp_path / "benchmark_summary.json",
        dict(
            runs=rows,
            agents=list(BUILTIN_AGENTS),
            seeds=2,
            mock_backend=True,
            model_alias="example",
            finished_at="2026",
        ),
    )
    result = ar.analyze(tmp_path)
    assert len(result["per_task"]) == 2
    assert result["paired"]["tasks_both_solved"] == ["T35_s0"]
    assert result["paired"]["only_kimix_solved"] == ["T35_s1"]
    assert result["paired"]["mean_ratio_nouphi_over_kimix"] == 1.5
    assert ar.track_group("T35") == "D" and "Track D (CLI projects)" in result["by_track"]
    report = build_report.build(tmp_path).read_text("utf8")
    assert "Mock verification only" in report and "Kimix | Nouphi Dev" in report
    assert ar.comparison_pair(dict(agents=["kimix"]), []) == ("kimix", None)


def test_fails_closed_without_preflight(tmp_path):
    with pytest.raises(SystemExit, match="preflight"):
        rab.main(
            [
                "--tasks",
                "T11",
                "--env-root",
                str(tmp_path / "env"),
                "--out",
                str(tmp_path / "out"),
                "--mock-backend",
            ]
        )
    assert not (tmp_path / "out/middle").exists()


def test_no_llm_or_side_effects_in_plan(tmp_path, monkeypatch):
    def forbidden(*a, **kw):
        raise AssertionError("No CLI, provider or reset in plan mode")

    monkeypatch.setattr(rab, "clean_batch", forbidden)
    monkeypatch.setattr(bench_relay, "job_process", forbidden)
    monkeypatch.setattr(rab, "MockLLMServer", forbidden)
    out = tmp_path / "plan"
    rab.main(["--dry-run", "--out", str(out), "--agents", "kimix,nouphi", "--seeds", "2", "--tasks", "all"])
    plan = rab.load_json(out / "dry_run_plan.json")
    assert plan["provider_config"] == settings.paths.provider_config.as_posix()
    assert plan["total_planned"] == 216 and plan["runnable_count"] == 208
    assert {i["task_id"] for i in plan["items"] if not i["runnable_env"]} == {"T01", "T08"}
    assert all("prompt" not in i and "verification" not in i for i in plan["items"])


def test_guard_against_tampered_prompt(tmp_path, bench):
    copy = dict(bench["tasks"][10], prompt="changed")
    path = tmp_path / "questions.json"
    rab.save_json(path, dict(tasks=[copy]))
    with pytest.raises(ValueError, match="prompt"):
        rab.main(["--bench-json", str(path), "--dry-run", "--out", str(tmp_path / "output")])


@pytest.mark.parametrize("task_id", ["T03", "T09", "T11", "T21", "T26", "T35"])
def test_ready_runtime_configs(task_id, bench):
    cfg = rab.load_json(settings.paths.env_root / "runtime_config.json")
    task = bench["tasks"][int(task_id[1:]) - 1]
    env = rab.build_agent_env(task, cfg, {"PATH": "host"})
    assert env["PATH"].endswith(";host")
    if task_id == "T09":
        assert env["PYTHONPATH"] == "src"
    if task_id == "T21":
        assert "-o" in env["MAVEN_ARGS"].split()
    runtime = task["environment"]["runtime_family"]
    if runtime.startswith("python"):
        assert Path(env["PATH"].split(";")[0], "python.exe") == Path(cfg["python_executables"][runtime])


def test_offline_parsers_and_failure_checks(tmp_path):
    import verify_bench as v

    assert not v._is_allowed_source(
        "pkg/tests/t.py", dict(mode="prefix", prefixes=["pkg/"], forbidden_dir_names=["tests"])
    )
    assert v._is_allowed_source("pkg/code.py", dict(mode="prefix", prefixes=["pkg/"]))
    assert v._as_text(None) == "" and v._as_text(b"text") == "text"
    assert v._load_runtime_config(dict(key="a")) == {"key": "a"}
    assert v._resolve_template_value(3, tmp_path, tmp_path, {}) == 3
    assert v._build_command(dict(executable_kind="node", args=["a"]), tmp_path, tmp_path, "", {}) == [
        "node",
        "a",
    ]
    with pytest.raises(ValueError):
        v._build_command(dict(executable_kind="other", args=[]), tmp_path, tmp_path, "", {})
    assert v.verify_task({}, "", mode="invalid")["passed"] is False


def test_collect_candidate_keeps_only_whitelisted_sources(tmp_path):
    import verify_bench as v

    ws = tmp_path / "src"
    for rel in (
        "pkg/source.py",
        "pkg/tests/secret.py",
        "node_modules/pkg/dummy",
        "pkg/config.json",
        "outside.py",
    ):
        file = ws / rel
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("ok")
    allowed = dict(mode="prefix", prefixes=["pkg/"], forbidden_dir_names=["tests"])
    assert sorted(v.collect_candidate_source(ws, tmp_path / "dst", allowed)) == [
        "pkg/config.json",
        "pkg/source.py",
    ]
    assert v.collect_candidate_source(tmp_path / "missing", tmp_path / "dst", allowed) == []


def test_mock_server_nonstream():
    server = rab.MockLLMServer()
    server.start()
    try:
        status, data = bench_relay.http_json("GET", server.base_url + "/models")
        assert status == 200 and data["data"][0]["id"] == "mock-flash"
        assert bench_relay.http_json("GET", server.base_url + "/missing")[0] == -1
        assert bench_relay.http_json("POST", server.base_url + "/missing", {})[0] == -1
        body = dict(
            messages=[dict(role="user", content="run")],
            tools=[
                dict(
                    function=dict(
                        name="shell",
                        parameters=dict(properties=dict(command={}), required=["command", "timeout"]),
                    )
                )
            ],
        )
        status, data = bench_relay.http_json("POST", server.base_url + "/chat/completions", body)
        assert status == 200 and data["choices"][0]["message"]["tool_calls"]
        assert (
            bench_relay.http_json("POST", server.base_url + "/chat/completions", dict(messages=[]))[1][
                "choices"
            ][0]["finish_reason"]
            == "stop"
        )
    finally:
        server.stop()


def test_nouphi_turn_budget_precedes_file_input(tmp_path):
    overrides = load_config(agent_timeout=813.5)
    client = rab.make_client(overrides.targets["nouphi"])
    cmd = client.command(tmp_path, tmp_path, "sid")
    assert cmd[cmd.index("--remaining-seconds") + 1] == "813.5"
    assert cmd[-2:] == ["--input", str(tmp_path / "prompt.txt")]
    assert "--remaining-seconds" not in rab.make_client(overrides.targets["kimix"]).command(
        tmp_path, tmp_path
    )


@pytest.mark.parametrize("family", ["python3.9_sympy", "python3.12_cli", "node20_jest", "jdk11_maven"])
def test_nouphi_runtime_probe_records_selected_toolchain(tmp_path, family):
    runtime = rab.load_json(settings.paths.env_root / "runtime_config.json")
    client = rab.make_client(settings.targets["nouphi"])
    probe = client.runtime_probe(family, runtime, tmp_path)
    assert probe["match"], probe
    assert probe["expected_version"] == probe["bash_version"]
    assert "PATH" not in str(probe)


def test_failed_runtime_probe_is_diagnostic_and_mismatch_is_recorded(tmp_path, monkeypatch):
    client = rab.make_client(settings.targets["nouphi"])
    args = argparse.Namespace(out=tmp_path, env_root=tmp_path)
    items = [dict(agent="nouphi", runtime_family="node20_jest", runnable_env=True)]
    runtime = {"node_cmd": str(tmp_path / "node.exe")}
    monkeypatch.setattr(bench_clients, "run_subprocess_bounded", lambda *a, **kw: {"returncode": 1})
    with pytest.raises(RuntimeError, match="probe failed"):
        client.runtime_probe("node20_jest", runtime, tmp_path / "bad")
    mismatch = dict(match=False, bash_version="24.0.0", expected_version="20.0.0")
    monkeypatch.setattr(bench_clients.Nouphi, "runtime_probe", lambda *a: mismatch)
    with pytest.raises(RuntimeError, match="mismatch"):
        client.check_toolchains(items, runtime, args)
    assert rab.load_json(tmp_path / "nouphi_toolchains.json") == [mismatch]
