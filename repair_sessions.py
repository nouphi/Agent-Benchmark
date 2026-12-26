#!/usr/bin/env python3
"""Re-extract missing/zero-token session streams from middle .jsonl archives after a run.

Used when client prompt normalization (e.g. Kimix backtick-wrapping file paths in prompt_str)
prevented exact-substring prompt matching during the live run. All data is already on disk in
<middle>/streams/*.jsonl; this pass re-slices using normalized prompt + run time window.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import bench_evidence as evidence


def repair(results_dir: Path) -> list[str]:
    summary_path = results_dir / "benchmark_summary.json"
    summary = evidence.load_json(summary_path)
    sdir = results_dir / "middle" / "streams"
    # Preload per-file records once
    file_records: dict[Path, list[dict]] = {}
    for p in sdir.glob("*.jsonl"):
        recs = []
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                recs.append(json.loads(line))
            except Exception:
                pass
        file_records[p] = recs

    # Sessions already cleanly claimed by other completed runs
    claimed = {
        r.get("session_id")
        for r in summary["runs"]
        if r.get("session_id") and (r.get("total_tokens") or 0) > 0
    }

    repaired = []
    for r in summary["runs"]:
        if r.get("status") not in {"completed", "error"} or not r.get("result_dir"):
            continue
        if r.get("session_id") and (r.get("total_tokens") or 0) > 0:
            continue
        result_dir = Path(r["result_dir"])
        prompt_path = result_dir / "prompt.txt"
        if not prompt_path.exists():
            continue
        prompt_text = prompt_path.read_bytes().decode("utf-8")
        # Agent start time: prompt.txt mtime is written immediately before subprocess launch.
        if not (result_dir / "middle_analyze_snapshot.json").exists():
            continue
        approx_start = prompt_path.stat().st_mtime
        wall = (r.get("process") or {}).get("wall_time_sec") or r.get("agent_wall_time_sec") or 120
        approx_end = approx_start + wall + 5.0

        best_sid = None
        matching_ids = set()
        for p, recs in file_records.items():
            reqs = [x for x in recs if x.get("type") == "request"]
            if not reqs:
                continue
            first_ts = reqs[0]["ts"]
            # Match time overlap with [approx_start-5, approx_end+10]
            if first_ts < approx_start - 8 or first_ts > approx_end + 15:
                continue
            user_texts = []
            for m in reqs[0].get("body", {}).get("messages", []):
                if m.get("role") == "user":
                    user_texts.append(evidence.flatten_content(m.get("content")))
            if not user_texts:
                continue
            u0 = user_texts[0]
            if evidence.normalize_prompt(prompt_text) in evidence.normalize_prompt(u0):
                sid = reqs[0].get("session_id")
                if sid and sid not in claimed:
                    matching_ids.add(sid)
        if len(matching_ids) == 1:
            best_sid = matching_ids.pop()

        if not best_sid:
            print(f"could not uniquely locate session for {r['agent']} {r['task_id']}")
            continue

        # Gather all records of this session from the matched session file within time window
        matched_recs = []
        src_name = None
        for p, recs in file_records.items():
            subset = [
                x
                for x in recs
                if x.get("session_id") == best_sid and (first_in_window(x, approx_start - 8, approx_end + 15))
            ]
            if subset:
                # Prefer the file containing the initial request near approx_start
                if any(
                    x.get("type") == "request" and approx_start - 8 <= x.get("ts", 0) <= approx_end
                    for x in subset
                ):
                    matched_recs = sorted(subset, key=lambda z: z.get("ts", 0))
                    src_name = p.name
                    break
        # Never associate a stream outside the original window.
        if not matched_recs or evidence.aggregate_token_buckets(matched_recs)["total_tokens"] <= 0:
            continue

        with open(result_dir / "session_stream.jsonl", "w", encoding="utf-8", newline="\n") as fh:
            for rec in matched_recs:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

        report = evidence.load_json(result_dir / "middle_analyze_snapshot.json")
        profile, extra = evidence.build_session_profile(
            session_id=best_sid,
            records=matched_recs,
            agent_wall_time_sec=r.get("agent_wall_time_sec") or wall,
            analyze_report=report,
            source_jsonl=src_name,
        )
        evidence.save_json(result_dir / "analyze_profile.json", profile)
        (result_dir / "analyze_profile.md").write_text(extra["markdown"], encoding="utf-8")

        r.update(extra["summary"])
        r["session_id"] = best_sid
        r["single_session"] = True
        r["middle_session_id_in_report"] = bool(best_sid in ((report.get("sessions")) or {}))
        # Recompute verbatim equality flag (exact user message equals prompt)
        p_norm = prompt_text
        r["prompt_delivered_verbatim"] = any(
            isinstance(m, dict)
            and m.get("role") == "user"
            and evidence.flatten_content(m.get("content")) == p_norm
            for rec in matched_recs
            if rec.get("type") == "request"
            for m in (rec.get("body") or {}).get("messages") or []
        )
        r["repaired_session_extraction"] = True
        evidence.save_json(result_dir / "run_result.json", r)
        claimed.add(best_sid)
        repaired.append(f"{r['agent']} {r['task_id']} -> {best_sid} tokens={r.get('total_tokens')}")

    # Recompute summary by_agent aggregates (mirror run_all_bench.main)
    agents = summary.get("agents") or sorted({r.get("agent") for r in summary["runs"]})
    summary["by_agent"] = evidence.summarize(summary["runs"], agents)
    evidence.save_json(summary_path, summary)
    return repaired


def first_in_window(rec: dict, lo: float, hi: float) -> bool:
    ts = rec.get("ts", 0)
    return lo <= ts <= hi


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    args = ap.parse_args()
    out = repair(Path(args.results))
    print(f"repaired {len(out)} runs:")
    for line in out:
        print(" ", line)
