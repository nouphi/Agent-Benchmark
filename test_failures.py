"""Regression checks for invalid inputs, subprocess failures and recovery."""

import argparse
import io
import json
import runpy
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import bench_clients
import bench_evidence
import bench_mock
import bench_relay
import run_all_bench as rab
import verify_bench as verifier
from bench_config import load_config

settings = load_config()


def test_save_retry_and_copy_fallback(tmp_path, monkeypatch):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    file = src / "file.json"
    original = rab.os.replace
    with monkeypatch.context() as patch:
        patch.setattr(rab.time, "sleep", lambda _: None)
        failures = iter([True] * 5 + [False])

        def flaky(a, b):
            if next(failures):
                raise PermissionError("locked")
            original(a, b)

        patch.setattr(rab.os, "replace", flaky)
        rab.save_json(file, {"value": 1})
    (src / ".git").mkdir()
    monkeypatch.setattr(rab.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=8))
    rab.copy_tree_clean(src, dst)
    assert rab.load_json(dst / file.name) == {"value": 1} and not (dst / ".git").exists()


@pytest.mark.parametrize("content,expected", [(b"", None), (b"raw", "raw"), (b'{"a":1}', dict(a=1))])
def test_http_response_forms(monkeypatch, content, expected):
    resp = SimpleNamespace(status=200, read=lambda: content)
    monkeypatch.setattr(bench_relay.urlrequest, "urlopen", lambda *a, **kw: nullcontext(resp))
    assert bench_relay.http_json("GET", "http://127.0.0.1:1") == (200, expected)


def test_bad_inputs_and_torn_logs(tmp_path):
    path = tmp_path / "empty.json"
    rab.save_json(path, {"tasks": []})
    with pytest.raises(ValueError):
        rab.load_bench(path)
    with pytest.raises(ValueError):
        rab.select_task_ids({"tasks": []}, argparse.Namespace(tasks="all", subset="invalid"))
    assert bench_evidence._slice_file(tmp_path / "missing", 0) == []
    path.write_bytes(b'\r\n{"type":"response"}\n{"broken')
    assert bench_evidence._slice_file(path, 400) == [dict(type="response")]
    assert bench_evidence.aggregate_token_buckets([dict(type="response")])["total_tokens"] == 0
    (tmp_path / "invalid.toml").write_text('[agents.extra]\nadapter = "invalid"')
    with pytest.raises(ValueError, match="adapter"):
        load_config(tmp_path / "invalid.toml")


def test_session_id_without_optional_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "xxhash", None)
    evidence = runpy.run_path(str(rab.HERE / "bench_evidence.py"))
    assert evidence["compute_middle_session_id_from_key"]("xyz") is None


def test_missing_templates_and_executables(tmp_path):
    def task(family):
        return dict(id="T33", setup={"type": "repo_template"}, environment={"runtime_family": family})

    def ready(family, **cfg):
        return rab.dependencies_ready(task(family), cfg, tmp_path)[0]

    assert not ready("python3.9_sympy")
    with pytest.raises(FileNotFoundError):
        rab.prepare_workspace(task("python3.9_sympy"), tmp_path / "work", tmp_path)
    template = tmp_path / "T33"
    template.mkdir()
    (template / ".template_complete").touch()
    assert not ready("python3.9_pytest")
    assert not ready("node20_jest")
    assert not ready("node20_jest", node_cmd=sys.executable)
    assert not ready("jdk11_maven")
    java = tmp_path / "bin/java.exe"
    java.parent.mkdir()
    java.touch()
    assert not ready("jdk11_maven", jdk_home=tmp_path, maven_cmd=sys.executable)


@pytest.mark.parametrize(
    "method", ["CreateJobObjectW", "SetInformationJobObject", "AssignProcessToJobObject", "resume"]
)
def test_windows_job_failure_is_fatal(method, monkeypatch):
    import windows_job as job

    if method == "resume":
        monkeypatch.setattr(job, "resume", lambda *_: 1)
    else:
        monkeypatch.setattr(job.kernel, method, lambda *_: 0)
    with pytest.raises(OSError):
        with job.job_process([sys.executable, "-c", "pass"]):
            pytest.fail("uncontained child was allowed to run")


def test_reset_retry_and_readonly(tmp_path, monkeypatch):
    import reset_env

    tree = tmp_path / "old"
    tree.mkdir()
    file = tree / "readonly"
    file.touch()
    file.chmod(0o400)
    reset_env.remove_tree(tree)
    assert not tree.exists()
    tree.mkdir()

    def locked(path, onexc):
        onexc(None, path, PermissionError("busy"))

    monkeypatch.setattr(reset_env.time, "sleep", lambda _: None)
    monkeypatch.setattr(reset_env.shutil, "rmtree", locked)
    with pytest.raises(PermissionError, match="busy"):
        reset_env.remove_tree(tree)


@pytest.mark.parametrize("startup", ["timeout", "crash", "retry"])
def test_middle_startup_lifecycle(tmp_path, monkeypatch, startup):
    path = tmp_path / "provider.json"
    rab.save_json(path, dict(model="local", api_key="fake"))
    relay = bench_relay.MiddleServer(
        settings=settings.middle, provider_config=path, middle_dir=tmp_path / "middle"
    )
    proc = SimpleNamespace(poll=lambda: 1 if startup == "crash" else None, returncode=1)
    monkeypatch.setattr(bench_relay, "job_process", lambda *a, **kw: nullcontext(proc))
    replies = iter([(-1, None), (200, {})])
    monkeypatch.setattr(bench_relay, "http_json", lambda *a, **kw: next(replies))
    monkeypatch.setattr(rab.time, "sleep", lambda *_: None)
    try:
        if startup == "retry":
            relay.start()
            assert not relay.config_path.exists()
        else:
            with pytest.raises(TimeoutError if startup == "timeout" else RuntimeError):
                relay.start(timeout_s=0 if startup == "timeout" else 2)
        fake = Mock()
        fake.stat.side_effect = FileNotFoundError()
        with monkeypatch.context() as patch:
            patch.setattr(Path, "glob", lambda *args: [fake])
            assert list(relay.snapshot_offsets().values()) == [0]
    finally:
        relay.stop()
    assert not relay.config_path.exists()


@pytest.mark.parametrize("rc", [0, 1])
def test_nouphi_requires_approved_session(tmp_path, monkeypatch, rc):
    def launch(cmd, **kw):
        kw["out_path"].write_text('{"id":2,"result":{"autoApprove":false}}', encoding="utf8")
        return {"returncode": rc}

    monkeypatch.setattr(bench_clients, "run_subprocess_bounded", launch)
    with pytest.raises(RuntimeError):
        rab.make_client(settings.targets["nouphi"]).open_session(tmp_path, tmp_path, {}, tmp_path)


@pytest.mark.parametrize("failure", ["setup", "checksum", "exit", "native", "shell", "response"])
def test_run_rejects_invalid_evidence(tmp_path, monkeypatch, failure):
    t = rab.load_bench(settings.paths.questions)["tasks"][10]
    args = rab.parse_args(
        ["--mock-backend", "--env-root", str(tmp_path / "env"), "--out", str(tmp_path / "out")]
    )
    client = rab.make_client(settings.targets["nouphi"])
    relay = bench_relay.MiddleServer(settings=settings.middle, provider_config={}, middle_dir=tmp_path)
    if failure == "setup":
        t["setup"]["files"]["solution.py"] += "\n"
    if failure == "checksum":
        t["prompt_sha256"] = "bad"
    monkeypatch.setattr(bench_clients.Nouphi, "open_session", lambda *args: "local")

    def launch(cmd, **kw):
        if failure != "shell":
            (kw["cwd"] / "mock_bench_marker.txt").touch()
        data = kw["cwd"].parent / "home/data"
        data.mkdir()
        if failure != "native":
            for k in ("context", "history", "wire"):
                (data / (k + ".jsonl")).write_bytes(b"{}\n")
        return dict(returncode=int(failure == "exit"), timed_out=False, wall_time_sec=1)

    monkeypatch.setattr(rab, "run_subprocess_bounded", launch)
    monkeypatch.setattr(relay, "get_analyze_report", lambda: {})
    result = rab.run_agent(
        dict(agent="nouphi", task_id=t["id"], seed_index=0),
        t,
        args,
        dict(template_root=str(tmp_path)),
        client,
        relay,
        rab.Model.for_target(client.target, relay, {}),
    )
    assert result["status"] == "error" and result["passed"] is None
    assert not list((args.env_root / "workspaces").iterdir())
    assert any(
        word in result["error"]
        for word in ("integrity", "checksum", "process", "native", "marker", "ambiguous")
    ), result


def test_grade_error_not_failed_solution(tmp_path, monkeypatch):
    args = argparse.Namespace(env_root=tmp_path)
    result = dict(status="pending_grade", run_id="id", result_dir=str(tmp_path))
    monkeypatch.setattr(verifier, "verify_task", lambda *a, **kw: dict(error="missing", passed=False))
    rab.grade(result, {}, args, {})
    assert result["status"] == "error"


def test_duplicate_or_corrupt_manifest(tmp_path):
    t = rab.load_bench(settings.paths.questions)["tasks"][10]
    path = tmp_path / "input.json"
    args = ["--dry-run", "--bench-json", str(path)]
    rab.save_json(path, {"tasks": [t, t]})
    with pytest.raises(ValueError, match="duplicate"):
        rab.main(args)
    t["setup"]["files"]["solution.py"] += "changed"
    rab.save_json(path, {"tasks": [t]})
    with pytest.raises(ValueError, match="Setup"):
        rab.main(args)


def test_mock_bad_http_and_disconnect():
    for raw in (b"invalid", b'{"stream":true}', b"{}"):
        mock = Mock(path="/v1/chat/completions", headers={"Content-Length": len(raw)}, rfile=io.BytesIO(raw))
        mock.state = bench_mock.MockLLMState()
        mock.model_name = "test"
        mock.wfile.write.side_effect = BrokenPipeError()
        bench_mock._MockHandler.do_POST(mock)
        mock.send_response.assert_called_once_with(400 if raw == b"invalid" else 200)


def test_verification_configuration_and_missing_directories(tmp_path, monkeypatch):
    cfg = dict(tmp_root=str(tmp_path))
    file = tmp_path / "runtime.json"
    rab.save_json(file, cfg)
    assert verifier._load_runtime_config(file) == cfg
    for env in (str(file), json.dumps(cfg)):
        monkeypatch.setenv("BENCH_RUNTIME_CONFIG", env)
        assert verifier._load_runtime_config(None) == cfg
    t = rab.load_bench(settings.paths.questions)["tasks"][0]
    assert verifier.verify_task(t, "", runtime_config=cfg)["error"] == "missing_clean_template"
    cfg["templates"] = {"T01": str(tmp_path / "absent")}
    assert verifier.verify_task(t, "", runtime_config=cfg)["error"] == "missing_clean_template"
    t = rab.load_bench(settings.paths.questions)["tasks"][30]
    assert verifier.verify_task(t, tmp_path / "absent", runtime_config=cfg)["error"] == "workspace_not_found"
    assert verifier.verify_task(t, "", runtime_config=cfg, mode="gold")["passed"]
    with pytest.raises(RuntimeError, match="git apply"):
        verifier.apply_git_patch(tmp_path, "not a valid patch", tmp_path)


@pytest.mark.parametrize("check", ["pytest_junitxml", "jest_json", "unknown", "timeout"])
def test_missing_verifier_output_is_failure(check, tmp_path):
    script = "import time; time.sleep(5)" if check == "timeout" else "pass"
    spec = dict(
        executable_kind="python_venv",
        args=["-c", script],
        checks=dict(type=check, junit_xml="{tmp_dir}/no.xml", json_report="{tmp_dir}/no.json"),
        timeout_sec=0.01 if check == "timeout" else 5,
    )
    result = verifier._execute_verifier(spec, tmp_path, tmp_path, "", {})
    assert not result["passed"]
    assert result["timed_out"] == (check == "timeout")
    assert result["elapsed_sec"] < 4


def test_verifier_stale_reports_and_readonly_cleanup(tmp_path):
    old = tmp_path / "stale.json"
    old.write_text("{}")
    verifier._clean_old_reports({"checks": {"json_report": "{tmp_dir}/stale.json"}}, tmp_path, tmp_path, {})
    assert not old.exists()
    old.write_text("test")
    old.chmod(0o400)
    verifier._rm_onerror(rab.os.unlink, old, None)
    assert not old.exists()
    verifier._rm_onerror(rab.os.unlink, old, None)


def test_cli_timeout(tmp_path):
    import cli_check

    result = cli_check.check_cli(
        [sys.executable, "-c", "import time; time.sleep(20)"],
        tmp_path,
        rab.clean_env(tmp_path / "home"),
        dict(cases=[{"payload": [], "answer": []}] * 4),
        0.01,
    )
    assert result["timed_out"] and not result["passed"] and result["elapsed_sec"] < 5


def test_verifier_cli_and_reset_cli(tmp_path, monkeypatch):

    config = tmp_path / "config.json"
    rab.save_json(config, dict(tmp_root=str(tmp_path)))
    monkeypatch.setattr(
        sys, "argv", ["verify_bench.py", "--task", "T11", "--mode", "gold", "--runtime-config", str(config)]
    )
    with pytest.raises(SystemExit) as e:
        runpy.run_path(str(rab.HERE / "verify_bench.py"), run_name="__main__")
    assert e.value.code == 0
    monkeypatch.setattr(sys, "argv", ["verify_bench.py", "--task", "unknown"])
    with pytest.raises(SystemExit, match="Unknown"):
        verifier.main()
    monkeypatch.setattr(sys, "argv", ["reset_env.py", "--env-root", str(tmp_path)])
    runpy.run_path(str(rab.HERE / "reset_env.py"), run_name="__main__")
    assert (tmp_path / "tmp").is_dir()


def test_preparation_uses_offline_verifier_for_gold_and_real_base(tmp_path, monkeypatch):
    import prepare_env

    t = rab.load_bench(settings.paths.questions)["tasks"][10]
    questions = tmp_path / "q.json"
    rab.save_json(questions, dict(tasks=[t]))
    builder = prepare_env.EnvBuilder(tmp_path / "env", questions)
    builder.write_runtime_config()
    monkeypatch.setattr(prepare_env, "run", Mock(side_effect=AssertionError("online operation")))
    grades = iter([True, False, True, True, False, False])
    seen = []

    def fake(task, workspace, mode, **kw):
        seen.append(mode)
        return dict(passed=next(grades), returncode=0)

    monkeypatch.setattr(prepare_env, "verify_task", fake)
    assert builder.preflight_all(offline=True)["T11"]["env_ready"]
    assert not builder.preflight_task(t)["env_ready"]
    assert not builder.preflight_task(t)["env_ready"]
    assert seen == ["gold", "base"] * 3


def test_untouched_workspace_candidate_repair(tmp_path):
    """Use a local git patch and exercise repository-style gold and candidate grading."""
    template = tmp_path / "T99"
    template.mkdir()
    (template / "app.py").write_bytes(b"answer=0\n")
    task = dict(
        id="T99",
        verification=dict(
            gold_patch="diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-answer=0\n+answer=1\n",
            test_patch="diff --git a/check.py b/check.py\nnew file mode 100644\n--- /dev/null\n+++ b/check.py\n@@ -0,0 +1,3 @@\n+from app import answer\n+assert answer == 1\n+print('case_x')\n",
            allowed_source={"mode": "files", "files": ["app.py"]},
            verifier=dict(
                executable_kind="python_venv",
                args=["check.py"],
                checks=dict(type="sympy_bin_test", f2p_names=["case_x"]),
            ),
        ),
    )
    cfg = dict(tmp_root=str(tmp_path))
    gold = verifier.verify_task(
        task, "", runtime_config=dict(cfg, templates={"T99": str(template)}), mode="gold"
    )
    assert gold["passed"], gold
    base = verifier.verify_task(task, template, template_root=tmp_path, runtime_config=cfg)
    assert not base["passed"] and base["returncode"] == 1
    assert (template / "app.py").read_text() == "answer=0\n"


def test_skip_failed_run_preserves_error():
    result = dict(status="error", error="agent failed")
    rab.grade(result, {}, None, {})
    assert result == dict(status="error", error="agent failed")
    assert verifier._as_text("agent failed") == result["error"]


def test_legacy_reset_delegates_to_local_reset(tmp_path, monkeypatch):

    import reset_env

    original_reset = reset_env.reset
    monkeypatch.setattr(reset_env, "reset", lambda: original_reset(tmp_path))
    (tmp_path / "tmp").mkdir()
    (tmp_path / "tmp/old").touch()
    runpy.run_path(str(rab.HERE / "_reset_env_tmp.py"), run_name="__main__")
    assert not list((tmp_path / "tmp").iterdir())
    assert (tmp_path / "workspaces").is_dir()


def test_report_parsers_match_test_identity_and_status(tmp_path):
    junit = tmp_path / "suite.xml"
    junit.write_text(
        '<testsuites><testsuite failures="0" errors="0"><testcase name="ok[0]" classname="Test"/><testcase name="missing" classname="Test"><skipped/></testcase></testsuite></testsuites>'
    )
    checks = {"type": "pytest_junitxml", "junit_xml": "{tmp_dir}/suite.xml", "f2p_test_basenames": ["ok"]}

    def execute():
        spec = dict(executable_kind="python_venv", args=["-c", "pass"], checks=checks)
        return verifier._execute_verifier(spec, tmp_path, tmp_path, "", {})

    assert execute()["passed"]
    checks["f2p_test_basenames"].append("absent")
    assert not execute()["passed"]
    checks = {
        "type": "maven_surefire_xml",
        "report_glob": "*.xml",
        "required_testcases": [dict(role="new", classname="Test", name="ok")],
    }
    assert execute()["passed"]
    checks["required_testcases"][0]["name"] = "missing"
    assert not execute()["passed"]
    result = tmp_path / "jest.json"
    rab.save_json(
        result,
        dict(
            numFailedTests=0,
            testResults=[
                dict(name="other.js"),
                dict(
                    name="tests/spec.js",
                    assertionResults=[dict(title="case", ancestorTitles=["suite"], status="passed")],
                ),
            ],
        ),
    )
    checks = dict(
        type="jest_json",
        json_report="{tmp_dir}/jest.json",
        expected_passed_assertions=[dict(file_suffix="spec.js", full_name="suite > case")],
    )
    assert execute()["passed"]
    checks["expected_passed_assertions"][0]["full_name"] = "wrong"
    assert not execute()["passed"]
    verifier._clean_old_reports(
        dict(checks=dict(report_glob="*.xml", junit_xml="{tmp_dir}/suite.xml")), tmp_path, tmp_path, {}
    )
    assert not junit.exists()


def test_source_disappears_or_is_redirected(tmp_path, monkeypatch):
    source = tmp_path / "input"
    source.mkdir()
    allowed = dict(mode="files", files=["solution.py"])
    with pytest.raises(ValueError, match="link"):
        verifier.collect_candidate_source(source / ".." / "input", tmp_path / "out", allowed)
    (source / ".git").mkdir()
    (source / ".git/secret").write_bytes(b"no")
    monkeypatch.setattr(
        Path, "walk", lambda *a: iter([(source, [], ["disappeared"]), (source / ".git", [], ["secret"])])
    )
    assert verifier.collect_candidate_source(source, tmp_path / "out", allowed) == []


def test_maven_launch_command(tmp_path, monkeypatch):
    spec = dict(executable_kind="maven", args=["-o"])

    def command():
        return verifier._build_command(spec, tmp_path, tmp_path, "", {"maven_cmd": "local-maven"})

    assert command()[-2:] == ["local-maven", "-o"]
    with monkeypatch.context() as patch:
        patch.setattr(verifier, "os", SimpleNamespace(name="posix"))
        assert command() == ["local-maven", "-o"]
