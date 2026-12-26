"""Mock-LLM end-to-end integration test for run_all_bench.py.

Starts the real `kimix --middle --analyze` process with full .jsonl recording,
backed by the built-in mock OpenAI server, then runs the real Kimix and Nouphi
clients in parallel across a class and a CLI project.
"""

from __future__ import annotations

import json
from pathlib import Path

import bench_mock
import run_all_bench as rab
from bench_config import BUILTIN_AGENTS, load_config

settings = load_config()


def test_mock_llm_backend_e2e_parallel_two_tasks(tmp_path: Path, monkeypatch) -> None:
    # Check discovery in each client's actual shell, including its environment filters.
    monkeypatch.setattr(
        bench_mock.MockLLMState,
        "shell_command",
        'python -c "import pathlib,subprocess; '
        "assert subprocess.run(['git','rev-parse','--show-toplevel'],capture_output=True).returncode==128; "
        "pathlib.Path('mock_bench_marker.txt').touch()\"",
    )
    out = tmp_path / "mock_out"
    rc = rab.main(
        [
            "--mock-backend",
            "--provider-config",
            str(tmp_path / "does-not-exist.json"),
            "--mock-tool-calls",
            "1",
            "--tasks",
            "T11,T31",
            "--seeds",
            "1",
            "--agents",
            "kimix,nouphi",
            "--workers",
            "2",
            "--agent-timeout",
            "300",
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    summary = json.loads((out / "benchmark_summary.json").read_text(encoding="utf-8"))
    assert summary["total_planned"] == 4
    runs = summary["runs"]
    completed = [r for r in runs if r.get("status") == "completed"]
    assert len(completed) == 4, [
        (r.get("agent"), r.get("task_id"), r.get("status"), r.get("error")) for r in runs
    ]

    # Middle recorded full per-session streams on disk and analyzer report is saved
    assert list((out / "middle" / "streams").glob("*.jsonl"))
    assert (out / "middle_analyze_final.json").is_file()

    for r in completed:
        assert r["single_session"] is True, r
        assert r["prompt_sha256_verified"] is True
        assert r["llm_requests_streamed_record"] >= 1
        assert r["responses_ok"] >= 1
        assert r["total_tokens"] > 0
        assert r["verification"]["passed"] is False  # mock LLM does not write correct solutions
        sdir = Path(r["result_dir"])
        lines = [
            json.loads(line)
            for line in (sdir / "session_stream.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert lines
        assert {line.get("session_id") for line in lines} == {r["session_id"]}
        assert (sdir / "analyze_profile.json").is_file()
        assert (sdir / "analyze_profile.md").is_file()
        assert r["mock_marker"] and r["tool_success"] == 1
        assert r["middle_session_id_in_report"]
        assert r["llm_requests_streamed_record"] == r["responses_ok"] == 2
        assert r["total_tokens"] == r["uncached_input_tokens"] + r["cache_read_tokens"] + r["output_tokens"]
        native = sdir / "native"
        for name in ["context.jsonl", "wire.jsonl", "history.jsonl"]:
            assert any(p.stat().st_size for p in native.rglob(name))
        assert "gold_solution_code" not in str(lines) and "gold_patch" not in str(lines)
        assert "run-agent-benchmark" not in str(lines) and "change-benchmark-agent" not in str(lines)
        if r["agent"] == "nouphi":
            assert r["nouphi_session_id"] and "pwsh" in r["tool_calls_by_name"]
        else:
            assert "bash" in r["tool_calls_by_name"]
    assert len({r["session_id"] for r in completed}) == 4
    assert not (out / "middle/middle_config.json").exists()
    assert summary["provider_config"] is None
    for subdir in ["workspaces", "tmp"]:
        assert not list((settings.paths.env_root / subdir).iterdir())
    import analyze_results

    data = analyze_results.analyze(out)
    assert data["integrity"]["all_in_middle_report"]
    assert settings.targets["nouphi"].label in analyze_results.build_markdown_tables(data)

    import audit_results

    audit = audit_results.audit(out)
    assert audit["ok"], audit
    (Path(completed[0]["result_dir"]) / "session_stream.jsonl").write_bytes(b"")
    assert not audit_results.audit(out)["ok"]


def test_kimi_provider_shape_using_local_mock(tmp_path):
    """Exercise the file-provider branch without credentials or a network upstream."""
    import audit_results
    from build_report import build

    mock = rab.MockLLMServer()
    path = tmp_path / "local-provider.json"
    out = tmp_path / "file_provider"
    mock.start()
    try:
        config = dict(
            mock.provider_dict(),
            type="kimi",
            capabilities=["thinking", "image_in"],
            max_context_size=1_000_000,
            max_tokens=384000,
            thinking_effort="max",
            model="k3.2-flash",
            api_key="private_mock_credential",
            services={"unused": {}},
        )
        rab.save_json(path, config)
        assert (
            rab.main(
                [
                    "--agents",
                    "kimix,nouphi",
                    "--seeds",
                    "1",
                    "--provider-config",
                    str(path),
                    "--tasks",
                    "T31",
                    "--out",
                    str(out),
                    "--agent-timeout",
                    "90",
                ]
            )
            == 0
        )
    finally:
        mock.stop()
    summary = rab.load_json(out / "benchmark_summary.json")
    assert {r["agent"] for r in summary["runs"] if r["status"] == "completed"} == set(BUILTIN_AGENTS)
    assert all(r["tool_success"] and r["prompt_delivered_verbatim"] for r in summary["runs"])
    assert audit_results.audit(out)["ok"]
    assert settings.targets["nouphi"].label in build(out).read_text("utf8")
    for f in out.rglob("*"):
        if f.is_file() and f.suffix in (".json", ".jsonl", ".log"):
            assert b"private_mock_credential" not in f.read_bytes(), f
