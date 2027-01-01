"""Check a completed batch without reading the question bank or calling a model."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import bench_evidence as evidence
from bench_config import local_path


def audit(results):
    results = local_path(results)
    summary = evidence.load_json(results / "benchmark_summary.json")
    plan = evidence.load_json(results / "plan.json")
    sessions = evidence.load_json(results / "middle_analyze_final.json").get("sessions", {})
    errors, claimed = [], set()

    def identity(r):
        return r["agent"], r["task_id"], r["seed_index"]

    planned = {identity(row): row for row in plan["items"]}
    actual = Counter(identity(row) for row in summary["runs"])
    if actual != Counter(planned.keys()) or len(planned) != summary["total_planned"]:
        errors.append("Plan does not match the run identities")
    for key in (
        "agents",
        "targets",
        "middle_repo",
        "middle_python",
        "model_alias",
        "provider_config",
        "mock_backend",
        "seeds",
        "runnable_count",
    ):
        if summary.get(key) != plan.get(key):
            errors.append(f"Changed batch setting {key}")
    if summary["mock_backend"] != (summary["provider_config"] is None):
        errors.append("Provider mode mismatch")
    status = Counter()
    for row in summary["runs"]:
        key = identity(row)
        item = planned.get(key)
        status[row["status"]] += 1
        if not item:
            continue
        if not item["runnable_env"]:
            if row["status"] != "skipped_env":
                errors.append(f"{key} ran without prerequisites")
            continue
        if row["status"] != "completed":
            errors.append(f"{key} {row.get('error', 'incomplete')}")
            continue
        folder = evidence.run_directory(results, row, summary["seeds"])
        try:
            sid = row["session_id"]
            history = (folder / "session_stream.jsonl").read_text("utf8").splitlines()
            events = [json.loads(line) for line in history]
            req = [r for r in events if r["type"] == "request"]
            resp = [r for r in events if r["type"] == "response"]
            usage = evidence.aggregate_token_buckets(events)
            files = {f.name for f in (folder / "native").rglob("*.jsonl") if f.stat().st_size}
            client = evidence.load_json(folder / "client_config.json")
            url = evidence.load_json(results / "middle_info.json")["base_url"]
            native_ok = row.get("native_evidence_ok")
            if native_ok is None:
                native_ok = evidence.NATIVE_LOGS <= files
            checks = {
                "prompt": row["prompt_sha256_verified"]
                and evidence.sha256_bytes((folder / "prompt.txt").read_bytes()) == item["prompt_sha256"],
                "wire_prompt": row["prompt_delivered_verbatim"],
                "process": row["process"]["returncode"] == 0 and not row["process"]["timed_out"],
                "session": row["single_session"]
                and sid not in claimed
                and sid in sessions
                and {r["session_id"] for r in events} == {sid},
                "stream": bool(req and resp)
                and len(req) == row["llm_requests_streamed_record"]
                and Counter(r["request_id"] for r in req) == Counter(r["request_id"] for r in resp),
                "tokens": usage["total_tokens"] > 0
                and all(
                    row[k] == usage[k]
                    for k in [
                        "total_tokens",
                        "prompt_tokens",
                        "uncached_input_tokens",
                        "cache_read_tokens",
                        "output_tokens",
                    ]
                ),
                "native": bool(native_ok) and bool(files),
                "relay": url.startswith("http://127.0.0.1:") and url in json.dumps(client),
                "verification": evidence.load_json(folder / "verification.json")["passed"] == row["passed"],
                "result": evidence.load_json(folder / "run_result.json") == row,
            }
            if summary["mock_backend"] and plan.get("mock_tool_calls", 1):
                checks["shell"] = row["mock_marker"] and row["tool_success"] and len(req) >= 2
            claimed.add(sid)
            errors.extend(f"{key} {label}" for label, ok in checks.items() if not ok)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            errors.append(f"{key} {exc}")
    if not status["completed"] or status["completed"] != plan["runnable_count"]:
        errors.append("Not all runnable tasks completed")
    return dict(ok=not errors, status=dict(status), distinct_sessions=len(claimed), errors=errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.results)
    evidence.save_json(args.results / "audit.json", result)
    print(json.dumps(result, indent=2))
    return int(not result["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
