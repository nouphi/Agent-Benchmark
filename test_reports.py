"""Regression checks for missing or damaged result archives."""

import json
import runpy
import sys
import time

import pytest

import analyze_results as ar
import audit_results
import repair_sessions
import run_all_bench as rab
from bench_config import BUILTIN_AGENTS


def test_context_stats_tolerate_incomplete_writes(tmp_path):
    path = tmp_path / "stream.jsonl"
    path.write_bytes(b'\ninvalid\n{"type":"response"}\n')
    assert not ar.load_first_request_stats(path)
    path.write_text(json.dumps(dict(type="request", body={"messages": [{"role": "tool", "content": "abc"}]})))
    assert ar.load_first_request_stats(path)["tool_result_chars_in_final_context"] == 3


def test_reporting_incomplete_batches(tmp_path, monkeypatch):
    assert ar.comparison_pair({}, []) == BUILTIN_AGENTS
    rows = []
    for tid in ("T02", "T11", "T21", "T28", "T35"):
        for agent in BUILTIN_AGENTS:
            state = (
                "skipped_env"
                if tid == "T02"
                else "error"
                if agent == "kimix" and tid == "T35"
                else "completed"
            )
            rows.append(
                dict(
                    task_id=tid,
                    agent=agent,
                    seed_index=0,
                    status=state,
                    passed=agent == "nouphi" and tid == "T11",
                    total_tokens=10,
                    result_dir=str(tmp_path),
                )
            )
    (tmp_path / "verification.json").write_text("broken")
    summary = tmp_path / "benchmark_summary.json"
    rab.save_json(summary, dict(runs=rows, agents=list(BUILTIN_AGENTS), mock_backend=True, seeds=1))
    data = ar.analyze(tmp_path)
    assert data["paired"]["only_nouphi_solved"] == ["T11"]
    assert data["paired"]["neither_solved"] == ["T21", "T28"]
    assert "T02" not in data["paired"]["neither_solved"]
    assert len(data["by_track"]) == 5
    for script in ("analyze_results.py", "build_report.py"):
        monkeypatch.setattr(sys, "argv", [script, "--results", str(tmp_path)])
        runpy.run_path(str(rab.HERE / script), run_name="__main__")
    assert "kimix T35 failed" in (tmp_path / "report.md").read_text("utf8")
    assert (tmp_path / "analysis_tables.md").exists()
    assert ar.comparison_pair(dict(agents=["kimix", "nouphi"]), []) == BUILTIN_AGENTS


def test_audit_rejects_skips_and_lost_artifacts(tmp_path, monkeypatch):
    rows = []
    for n in range(4):
        rows.append(
            dict(task_id=f"T{n:02d}", agent="kimix", seed_index=0, status="error" if n == 1 else "completed")
        )
    data = dict(
        runs=rows,
        agents=["kimix"],
        model_alias="k32",
        provider_config="wrong",
        mock_backend=True,
        seeds=1,
        total_planned=5,
        runnable_count=4,
    )
    plan = dict(data, items=[dict(r, runnable_env=i != 0) for i, r in enumerate(rows[:3])], seeds=2)
    for name, doc in [("benchmark_summary", data), ("plan", plan), ("middle_analyze_final", {})]:
        rab.save_json(tmp_path / (name + ".json"), doc)
    result = audit_results.audit(tmp_path)
    assert not result["ok"] and len(result["errors"]) >= 6
    monkeypatch.setattr(sys, "argv", ["audit_results.py", "--results", str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(rab.HERE / "audit_results.py"), run_name="__main__")
    assert exc.value.code == 1
    assert rab.load_json(tmp_path / "audit.json") == result


def test_repair_does_not_claim_ambiguous_or_stale_sessions(tmp_path, monkeypatch):
    streams = tmp_path / "middle/streams"
    streams.mkdir(parents=True)
    for tid in ["T03", "T04", "T05", "T06"]:
        folder = tmp_path / tid
        folder.mkdir()
        if tid != "T03":
            (folder / "prompt.txt").write_text(tid)
        if tid != "T04":
            rab.save_json(folder / "middle_analyze_snapshot.json", {})
    now = time.time()
    for i, text in enumerate(["T05", "T05", "T06", "T06", "no user"]):
        obj = dict(
            type="request",
            session_id=str(i),
            ts=now if i != 3 else 1,
            body=dict(messages=[dict(role="user" if i != 4 else "system", content=text)]),
        )
        (streams / f"{i}.jsonl").write_text(json.dumps(obj) + "\n{")
    (streams / "empty.jsonl").touch()
    rows = [
        dict(
            agent="kimix",
            task_id=f"T0{i}",
            status="completed",
            result_dir=str(tmp_path / f"T0{i}"),
            session_id="already" if i == 1 else None,
            total_tokens=50 if i == 1 else 0,
            passed=False,
        )
        for i in (1, 3, 4, 5, 6)
    ]
    rows.append(dict(status="skipped_env", agent="kimix"))
    rab.save_json(tmp_path / "benchmark_summary.json", dict(runs=rows, agents=["kimix"]))
    assert not repair_sessions.repair(tmp_path)
    monkeypatch.setattr(sys, "argv", ["repair_sessions.py", "--results", str(tmp_path)])
    runpy.run_path(str(rab.HERE / "repair_sessions.py"), run_name="__main__")
    assert not list(tmp_path.rglob("session_stream.jsonl"))
