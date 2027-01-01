"""Read and write batch artifacts and derive usage from the recording relay."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

try:
    import xxhash  # type: ignore
except ImportError:
    xxhash = None


NATIVE_LOGS = {"wire.jsonl", "context.jsonl", "history.jsonl"}


def run_directory(root: Path, row: dict, seeds: int) -> Path:
    task = row["task_id"]
    return root / row["agent"] / (task if seeds == 1 else f"{task}_s{row['seed_index']}")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def load_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path: Path | str, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    for attempt in range(5):
        try:
            os.replace(tmp, p)
            return
        except OSError:
            time.sleep(0.05 * (attempt + 1))
    os.replace(tmp, p)


def flatten_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
        return "\n".join(parts)
    return ""


def normalize_usage(usage: Any) -> dict[str, int] | None:
    if not isinstance(usage, dict) or not usage:
        return None

    def to_int(v: Any) -> int:
        try:
            return int(v or 0)
        except Exception:
            return 0

    pt = to_int(usage.get("prompt_tokens"))
    ct = to_int(usage.get("completion_tokens"))
    tt = to_int(usage["total_tokens"]) if usage.get("total_tokens") is not None else pt + ct
    cached = 0
    pd = usage.get("prompt_tokens_details")
    if isinstance(pd, dict) and "cached_tokens" in pd:
        cached = to_int(pd.get("cached_tokens"))
    elif usage.get("cached_tokens") is not None:
        cached = to_int(usage.get("cached_tokens"))
    reasoning = 0
    cd = usage.get("completion_tokens_details")
    if isinstance(cd, dict) and "reasoning_tokens" in cd:
        reasoning = to_int(cd.get("reasoning_tokens"))
    elif usage.get("reasoning_tokens") is not None:
        reasoning = to_int(usage.get("reasoning_tokens"))
    return {
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "total_tokens": tt,
        "cached_tokens": cached,
        "reasoning_tokens": reasoning,
    }


def compute_middle_session_id_from_key(raw_session_key: str) -> str | None:
    """Replicate middle ring.extract_session_key + MiddleAnalyzer._session_id."""
    if xxhash is None:
        return None
    session_key = xxhash.xxh3_64(raw_session_key.encode("utf-8")).hexdigest()
    digest = xxhash.xxh3_64(session_key.encode("utf-8")).hexdigest()[:12]
    return f"session-{digest}"


def _slice_file(path: Path, start_offset: int) -> list[dict]:
    try:
        size = path.stat().st_size
    except OSError:
        return []
    offset = start_offset if size >= start_offset else 0
    with open(path, "rb") as fh:
        fh.seek(offset)
        raw = fh.read(size - offset)
    out = []
    for line in raw.decode("utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                out.append(obj)
        except json.JSONDecodeError:
            continue  # tolerate partial trailing write
    return out


def normalize_prompt(text: str) -> str:
    return " ".join(text.replace("`", "").split())


def collect_session_records(
    stream_dir: Path,
    offsets_before: dict[str, int],
    prompt_text: str,
) -> tuple[str | None, list[dict], str | None]:
    """Extract this run's session events from appended `.jsonl` bytes.

    Since per-session files group records by session_id and each concurrent run has
    a distinct task prompt (same task_id is never run concurrently by the scheduler),
    matching a `request` event containing the verbatim prompt
    isolates exactly one session's complete new stream.
    """
    by_sid: dict[str, list[dict]] = {}
    src_file: dict[str, str] = {}
    if not stream_dir.is_dir():
        return None, [], None
    for p in sorted(stream_dir.glob("*.jsonl")):
        slice_recs = _slice_file(p, offsets_before.get(str(p), 0))
        if not slice_recs:
            continue
        local_group: dict[str, list[dict]] = {}
        for rec in slice_recs:
            sid = str(rec.get("session_id") or "unknown")
            local_group.setdefault(sid, []).append(rec)
        for sid, recs in local_group.items():
            by_sid.setdefault(sid, []).extend(recs)
            src_file.setdefault(sid, p.name)

    def has_prompt(records: list[dict]) -> bool:
        for r in records:
            if r.get("type") != "request":
                continue
            body = r.get("body") or {}
            for m in body.get("messages") or []:
                if isinstance(m, dict) and m.get("role") == "user":
                    txt = flatten_content(m.get("content"))
                    # Client prompt preprocessors (e.g. Kimix prompt_str) may wrap file paths in
                    # backticks inside the prompt; compare backtick-insensitive text for matching.
                    norm_txt = normalize_prompt(txt)
                    norm_p = normalize_prompt(prompt_text)
                    if norm_p in norm_txt or prompt_text in txt:
                        return True
        return False

    matches = [sid for sid, recs in by_sid.items() if has_prompt(recs)]
    if len(matches) != 1:
        return None, [], None
    sid = matches[0]
    return sid, by_sid[sid], src_file[sid]


def aggregate_token_buckets(records: list[dict]) -> dict[str, int]:
    prompt_tokens = completion_tokens = cached_tokens = reasoning_tokens = 0
    for r in records:
        if r.get("type") != "response":
            continue
        u = normalize_usage(r.get("usage"))
        if not u:
            continue
        prompt_tokens += u["prompt_tokens"]
        completion_tokens += u["completion_tokens"]
        cached_tokens += u["cached_tokens"]
        reasoning_tokens += u["reasoning_tokens"]
    uncached = max(0, prompt_tokens - cached_tokens)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cache_read_tokens": cached_tokens,
        "cache_write_tokens": 0,
        "uncached_input_tokens": uncached,
        "output_tokens": completion_tokens,
        "reasoning_tokens_subset_of_output": reasoning_tokens,
        "total_tokens": uncached + cached_tokens + completion_tokens,
    }


def build_session_profile(
    *,
    session_id: str | None,
    records: list[dict],
    agent_wall_time_sec: float,
    analyze_report: dict,
    source_jsonl: str | None,
) -> tuple[dict, dict]:
    requests = [r for r in records if r.get("type") == "request"]
    responses = [r for r in records if r.get("type") == "response"]
    chunks = [r for r in records if r.get("type") == "chunk"]
    ok_resp = [r for r in responses if r.get("status") == "ok"]
    err_resp = [r for r in responses if r.get("status") != "ok"]
    tokens = aggregate_token_buckets(records)
    tool_call_names: Counter[str] = Counter()
    for r in ok_resp:
        msg = r.get("message") or {}
        for tc in msg.get("tool_calls") or []:
            if isinstance(tc, dict):
                fn = tc.get("function") or {}
                tool_call_names[fn.get("name") or "?"] += 1

    latencies = [r.get("latency_ms") for r in responses if isinstance(r.get("latency_ms"), (int, float))]
    an_session = (analyze_report.get("sessions") or {}).get(session_id or "", {})
    an_reqs = [r for r in (analyze_report.get("requests") or []) if r.get("session") == session_id]

    summary = {
        "session_id": session_id,
        "llm_requests_streamed_record": len(requests),
        "responses_ok": len(ok_resp),
        "responses_error": len(err_resp),
        "stream_chunks": len(chunks),
        "agent_loop_rounds": an_session.get("agent_loops", len(ok_resp)),
        "tool_calls": an_session.get("tool_calls", sum(tool_call_names.values())),
        "tool_success": an_session.get("tool_success"),
        "tool_failure": an_session.get("tool_failure"),
        "tool_calls_by_name": dict(tool_call_names),
        "exact_tool_calls_emitted": sum(tool_call_names.values()),
        "first_prompt_tokens": (normalize_usage(ok_resp[0].get("usage")) or {}).get("prompt_tokens")
        if ok_resp
        else None,
        "max_prompt_tokens": max(
            ((normalize_usage(r.get("usage")) or {}).get("prompt_tokens", 0) for r in ok_resp), default=0
        ),
        "prompt_tokens": tokens["prompt_tokens"],
        "completion_tokens": tokens["completion_tokens"],
        "output_tokens": tokens["output_tokens"],
        "cache_read_tokens": tokens["cache_read_tokens"],
        "uncached_input_tokens": tokens["uncached_input_tokens"],
        "total_tokens": tokens["total_tokens"],
        "reasoning_tokens": tokens["reasoning_tokens_subset_of_output"],
        "avg_llm_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else None,
        "agent_wall_time_sec": round(agent_wall_time_sec, 3),
        "source_jsonl": source_jsonl,
    }
    profile = {
        "kind": "kimix-middle-session-profile",
        "session_id": session_id,
        "summary": summary,
        "token_buckets": tokens,
        "analyze_session_counters": an_session,
        "requests": an_reqs,
        "note": "Token usage aggregated from complete per-session .jsonl response usage (unbounded, never evicted); upstream_usage from uniform middle gateway.",
    }

    md_lines = [
        f"# Session Middle-End Profile — `{session_id}`",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| LLM requests | {summary['llm_requests_streamed_record']} |",
        f"| Responses OK / Error | {summary['responses_ok']} / {summary['responses_error']} |",
        f"| Agent loop rounds | {summary['agent_loop_rounds']} |",
        f"| Tool calls (success/fail) | {summary['tool_calls']} ({summary['tool_success']}/{summary['tool_failure']}) |",
        f"| Prompt tokens | {summary['prompt_tokens']} |",
        f"| Uncached input tokens | {summary['uncached_input_tokens']} |",
        f"| Cache read tokens | {summary['cache_read_tokens']} |",
        f"| Output tokens | {summary['output_tokens']} |",
        f"| Reasoning tokens (subset of output) | {summary['reasoning_tokens']} |",
        f"| Total tokens (uncached+cache+output) | {summary['total_tokens']} |",
        f"| Agent wall time (s) | {summary['agent_wall_time_sec']} |",
        "",
    ]
    return profile, {"markdown": "\n".join(md_lines), "summary": summary}


def record_session(middle, offsets, prompt, result_dir, process):
    sid, records, source = collect_session_records(middle.stream_dir, offsets, prompt)
    with (result_dir / "session_stream.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for rec in records:
            stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
    report = middle.get_analyze_report()
    save_json(result_dir / "middle_analyze_snapshot.json", report)
    profile, extra = build_session_profile(
        session_id=sid,
        records=records,
        agent_wall_time_sec=process["wall_time_sec"],
        analyze_report=report,
        source_jsonl=source,
    )
    save_json(result_dir / "analyze_profile.json", profile)
    (result_dir / "analyze_profile.md").write_text(extra["markdown"], encoding="utf-8")
    verbatim = any(
        m.get("role") == "user"
        and (text := flatten_content(m.get("content"))) is not None
        and (text == prompt or (bool(prompt) and prompt in text))
        for r in records
        if r.get("type") == "request"
        for m in r["body"].get("messages", [])
    )
    return {
        **extra["summary"],
        "prompt_delivered_verbatim": verbatim,
        "single_session": bool(sid and all(r.get("session_id") == sid for r in records)),
        "middle_session_id_in_report": sid in report.get("sessions", {}),
    }


def summarize(results, agents):
    metrics = {}
    for agent in agents:
        rows = [r for r in results if r["agent"] == agent and r["status"] == "completed"]
        count = len(rows)
        passed = sum(bool(r["passed"]) for r in rows)
        metrics[agent] = dict(
            completed_runs=count,
            passed=passed,
            pass_rate=round(passed / count, 4) if count else None,
            tokens_per_solved_task=round(sum(r["total_tokens"] for r in rows) / passed, 1)
            if passed
            else None,
        )
        for key in (
            "total_tokens",
            "uncached_input_tokens",
            "cache_read_tokens",
            "output_tokens",
            "agent_wall_time_sec",
        ):
            metrics[agent]["mean_" + key.removeprefix("agent_")] = (
                round(sum(r.get(key, 0) for r in rows) / count, 2) if count else None
            )
    return metrics
