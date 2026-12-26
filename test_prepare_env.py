"""Exercise preparation deterministically with file fixtures instead of external services."""

import argparse
import io
import json
import os
import runpy
import sys
import zipfile
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import prepare_env as pe
from bench_config import HERE, load_config


@pytest.fixture
def builder(tmp_path):
    return pe.EnvBuilder(tmp_path / "env", load_config().paths.questions)


def test_local_interpreters_are_not_registered(builder, monkeypatch):
    def fake(argv, **kwargs):
        return SimpleNamespace(returncode=0, stdout="python.exe\n", stderr="")

    calls = Mock(side_effect=fake)
    monkeypatch.setattr(pe, "run", calls)
    builder.ensure_venvs()
    commands = [c.args[0] for c in calls.call_args_list]
    installs = [argv for argv in commands if argv[:3] == ["uv", "python", "install"]]
    assert len(installs) == 2
    assert all("--no-registry" in argv and "--no-bin" in argv for argv in installs)
    assert all("--python" in argv for argv in commands if argv[:2] == ["uv", "pip"])
    assert all(str(builder.root) in argv[-1] for argv in commands if argv[:2] == ["uv", "venv"])


def test_checked_command():
    assert pe.run_checked([sys.executable, "-V"]).stdout.startswith("Python ")
    with pytest.raises(RuntimeError, match="command failed"):
        pe.run_checked([sys.executable, "-c", "raise SystemExit(1)"])


def test_archive_cache_and_extraction(builder, monkeypatch):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("pkg/subdir/file.txt", b"sample")
    buf.seek(0)
    getter = Mock(return_value=buf)
    monkeypatch.setattr(pe.urllib.request, "urlopen", getter)
    dest = builder.downloads / "fixture.zip"
    for _ in range(2):
        assert pe.download("https://example.invalid/archive", dest) == dest
    assert getter.call_count == 1
    target = builder.root / "pkg"
    target.mkdir()
    (builder.root / "pkg_extracting").mkdir()
    for _ in range(2):
        assert pe.extract_zip_strip(dest, target) == target
    assert (target / "subdir/file.txt").read_bytes() == b"sample"


def test_java_and_node_setup_use_local_tools(builder, monkeypatch):
    def fetch(url, path):
        if url == pe.MAVEN_URL:
            raise OSError("mirror unavailable")
        return path

    def unpack(path, dest):
        for name in ["bin/java.exe", "bin/mvn.cmd", "node.exe"]:
            file = dest / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.touch()

    getter = Mock(side_effect=fetch)
    monkeypatch.setattr(pe, "download", getter)
    monkeypatch.setattr(pe, "extract_zip_strip", unpack)
    monkeypatch.setattr(pe, "run", Mock(return_value=SimpleNamespace(stdout="v20")))
    for _ in range(2):
        builder.ensure_node()
        builder.ensure_java()
    assert getter.call_count == 4
    assert builder.settings_xml.exists()
    assert builder.java_env()["JAVA_HOME"] == str(builder.jdk_dir)


def test_templates_pinned_and_no_npm_lifecycle_scripts(builder, monkeypatch):
    def unpack(path, dest):
        (dest / "src/_pytest").mkdir(parents=True)

    def fake(argv, **kw):
        assert "--ignore-scripts" in argv
        return SimpleNamespace(returncode=int("ci" in argv), stdout="", stderr="missing lock")

    monkeypatch.setattr(pe, "download", lambda url, path: path)
    monkeypatch.setattr(pe, "extract_zip_strip", unpack)
    mock = Mock(side_effect=fake)
    monkeypatch.setattr(pe, "run", mock)
    builder.tasks = {k: builder.tasks[k] for k in ["T09", "T10", "T27"]}
    for _ in range(2):
        builder.ensure_templates({"python3.9_pytest", "node20_jest"})
    assert mock.call_count == 2
    assert (builder.templates_root / "T09/src/_pytest/_version.py").is_file()
    invalid = dict(
        builder.tasks["T09"],
        id="T99",
        setup=dict(repo_url="https://github.com/test/test", base_commit="main"),
    )
    with pytest.raises(ValueError):
        builder._export_task(invalid)


def test_java_warm_and_retry(builder, monkeypatch):
    task = builder.tasks["T21"]
    builder.tasks = {"T21": task}
    template = builder.templates_root / "T21"
    template.mkdir()
    (template / ".template_complete").touch()
    (builder.tmp_root / "m2warm_T21").mkdir()
    (builder.tmp_root / "m2warm2_T21").mkdir()
    monkeypatch.setattr(pe, "apply_git_patch", Mock())
    mock = Mock(return_value=SimpleNamespace(returncode=0, stdout="ok"))
    monkeypatch.setattr(pe, "run", mock)
    answers = iter([False, False, True, False])
    monkeypatch.setattr(pe, "verify_task", lambda *a, **kw: dict(passed=next(answers), returncode=1))
    assert builder.preflight_all()["T21"]["env_ready"]
    assert mock.call_count >= 3
    for call in mock.call_args_list:
        assert "-o" not in call.args[0] and f"-Dmaven.repo.local={builder.m2_repo}" in call.args[0]
    monkeypatch.setattr(builder, "warm_m2_for_task", Mock(side_effect=OSError("missing")))
    monkeypatch.setattr(pe, "verify_task", Mock(side_effect=OSError("corrupt")))
    result = builder.preflight_all()
    assert not result["T21"]["env_ready"] and "corrupt" in result["T21"]["error"]


def test_prepare_cli_windows_root_and_family_scope(builder, monkeypatch, tmp_path):
    root = builder.root
    path = tmp_path / "small.json"
    task = builder.tasks["T31"]
    path.write_text(
        json.dumps(dict(tasks=[task], runtime_environments={"python3.12_cli": {}})), encoding="utf8"
    )
    with monkeypatch.context() as patch:
        patch.setattr(os, "environ", os.environ.copy())
        patch.setattr(
            sys,
            "argv",
            [
                "prepare_env.py",
                "--env-root",
                str(root),
                "--questions",
                str(path),
                "--families",
                "python3.12_cli",
                "--offline",
            ],
        )
        with pytest.raises(SystemExit) as exc:
            runpy.run_path(str(HERE / "prepare_env.py"), run_name="__main__")
        assert exc.value.code == 1
        assert json.loads((root / "env_build_errors.json").read_text())[0][0] == "T31"
        assert not list((root / "tmp").iterdir())
        args = argparse.Namespace(
            settings=load_config(), questions=str(path), families="unknown", offline=True
        )
        with pytest.raises(ValueError):
            pe.prepare(args, root)
        args.families = None
        args.offline = False
        for name in ("ensure_venvs", "ensure_node", "ensure_java", "ensure_templates"):
            patch.setattr(pe.EnvBuilder, name, Mock(side_effect=OSError("offline")))
        assert pe.prepare(args, root) == 1
