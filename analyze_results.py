#!/usr/bin/env python3
"""Aggregate benchmark results from a run_all_bench.py output directory.

Usage:
    python analyze_results.py --results bench_results/<batch> --out analysis.json
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any


def mean(vals: list[float]) -> float | None:
    return round(statistics.mean(vals), 1) if vals else None


def median(vals: list[float]) -> float | None:
    return round(statistics.median(vals), 1) if vals else None


def track_of(tid: str) -> str:
    n = int(tid[1:])
    if 1 <= n <= 10:
        return "Track A (Python repo)"
    if 11 <= n <= 20:
        return "Track B (Python class)"
    if 21 <= n <= 24:
        return "Track C-Java (Gson/Maven)"
    return "Track C-JS (Jest)" if n <= 30 else "Track D (CLI projects)"


def track_group(tid: str) -> str:
    n = int(tid[1:])
    if n <= 10:
        return "A"
    if n <= 20:
        return "B"
    return "C" if n <= 30 else "D"


def load_first_request_stats(session_file: Path) -> dict[str, Any]:
    if not session_file.is_file():
        return {}
    first_req = None
    last_req = None
    for line in session_file.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("type") == "request":
            if first_req is None:
                first_req = r
            last_req = r
    if not first_req:
        return {}
    body = first_req.get("body") or {}
    tools = body.get("tools") or []
    msgs = body.get("messages") or []
    sys_chars = sum(
        len(str(m.get("content") or "")) for m in msgs if m.get("role") in ("system", "developer")
    )
    tool_bytes = len(json.dumps(tools, ensure_ascii=False)) if tools else 0
    last_body = last_req.get("body") or {} if last_req else body
    last_msgs = last_body.get("messages") or []
    tool_msgs = [m for m in last_msgs if isinstance(m, dict) and m.get("role") == "tool"]
    tool_chars = sum(len(str(m.get("content") or "")) for m in tool_msgs)
    return {
        "tools_offered": len(tools),
        "tool_schema_chars": tool_bytes,
        "system_chars": sys_chars,
        "first_user_chars": max(
            (len(str(m.get("content") or "")) for m in msgs if m.get("role") == "user"), default=0
        ),
        "messages_in_last_request": len(last_msgs),
        "tool_result_chars_in_final_context": tool_chars,
    }


DISPLAY_NAMES = {
    "kimix": "Kimix",
    "nouphi": "Nouphi Dev",
}


def display_name(agent: str) -> str:
    return DISPLAY_NAMES.get(agent, agent.replace("-", " ").title())


def key_prefix(agent: str) -> str:
    """Agent name as a JSON key fragment (hyphens become underscores)."""
    return agent.replace("-", "_")


def comparison_pair(summary: dict, completed: list[dict]) -> tuple[str, str | None]:
    """Use the archived order and never invent an opponent for a single profile."""
    names = summary.get("agents") or list(dict.fromkeys(row["agent"] for row in completed))
    if not names:
        names = list(DISPLAY_NAMES)
    return names[0], names[1] if len(names) > 1 else None


def analyze(results_dir: Path) -> dict[str, Any]:
    summary = json.loads((results_dir / "benchmark_summary.json").read_text(encoding="utf-8"))
    runs = summary["runs"]
    by_tid_agent: dict[tuple[str, str], dict] = {}
    enriched = []

    for r in runs:
        tid = r["task_id"]
        agent = r["agent"]
        label = f"{tid}_s{r.get('seed_index', 0)}" if summary.get("seeds", 1) > 1 else tid
        by_tid_agent[(label, agent)] = r
        item = dict(r)
        item["track"] = track_of(tid)
        item["track_group"] = track_group(tid)
        item["context_profile"] = {}
        item["verifier_detail"] = {}
        sdir = Path(r.get("result_dir") or "")
        if r.get("result_dir") and sdir.is_dir():
            item["context_profile"] = load_first_request_stats(sdir / "session_stream.jsonl")
            for extra_k in ("first_prompt_tokens", "max_prompt_tokens"):
                if extra_k in r:
                    item["context_profile"][extra_k] = r[extra_k]
            vf = sdir / "verification.json"
            if vf.is_file():
                try:
                    v = json.loads(vf.read_text(encoding="utf-8"))
                    item["verifier_detail"] = {
                        k: v.get(k)
                        for k in (
                            "returncode",
                            "elapsed_sec",
                            "missing_f2p_names_in_output",
                            "junit_failures_errors",
                            "missing_or_failed_surefire_cases",
                            "error",
                        )
                        if k in v
                    }
                except Exception:
                    pass
        enriched.append(item)

    completed = [r for r in enriched if r.get("status") == "completed"]
    base, other = comparison_pair(summary, completed)
    agents = [base, other] if other else [base]
    profiles = summary.get("targets", {})
    labels = {name: profiles.get(name, {}).get("label", display_name(name)) for name in agents}

    def agg(rows: list[dict]) -> dict[str, Any]:
        n = len(rows)
        npass = sum(1 for r in rows if r.get("passed"))
        toks = [r.get("total_tokens") or 0 for r in rows]
        pt = sum(r.get("prompt_tokens") or 0 for r in rows)
        crt = sum(r.get("cache_read_tokens") or 0 for r in rows)
        t_succ = sum(r.get("tool_success") or 0 for r in rows)
        t_fail = sum(r.get("tool_failure") or 0 for r in rows)
        ctxs = [r["context_profile"] for r in rows if r.get("context_profile")]
        return {
            "runs": n,
            "passed": npass,
            "pass_rate": round(npass / n, 4) if n else None,
            "mean_total_tokens": mean(toks),
            "median_total_tokens": median(toks),
            "total_tokens_sum": sum(toks),
            "mean_uncached_input": mean([r.get("uncached_input_tokens") or 0 for r in rows]),
            "mean_cache_read": mean([r.get("cache_read_tokens") or 0 for r in rows]),
            "mean_output": mean([r.get("output_tokens") or 0 for r in rows]),
            "cache_hit_ratio": round(crt / pt, 4) if pt else None,
            "mean_llm_requests": mean([r.get("llm_requests_streamed_record") or 0 for r in rows]),
            "mean_tool_calls": mean([r.get("exact_tool_calls_emitted") or 0 for r in rows]),
            "tool_success": t_succ,
            "tool_failure": t_fail,
            "mean_wall_sec": mean([r.get("agent_wall_time_sec") or 0 for r in rows]),
            "median_wall_sec": median([r.get("agent_wall_time_sec") or 0 for r in rows]),
            "tokens_per_solved": round(sum(toks) / npass, 1) if npass else None,
            "mean_tools_offered": mean([c["tools_offered"] for c in ctxs]),
            "mean_tool_schema_chars": mean([c["tool_schema_chars"] for c in ctxs]),
            "mean_system_chars": mean([c["system_chars"] for c in ctxs]),
            "mean_tool_result_chars_final": mean([c["tool_result_chars_in_final_context"] for c in ctxs]),
            "mean_first_prompt_tokens": mean(
                [c["first_prompt_tokens"] for c in ctxs if c.get("first_prompt_tokens") is not None]
            ),
            "mean_max_prompt_tokens": mean(
                [c["max_prompt_tokens"] for c in ctxs if c.get("max_prompt_tokens") is not None]
            ),
        }

    overall = {a: agg([r for r in completed if r["agent"] == a]) for a in agents}
    by_track: dict[str, dict] = {}
    for tr in (
        "Track A (Python repo)",
        "Track B (Python class)",
        "Track C (Java+JS repo)",
        "Track C-Java (Gson/Maven)",
        "Track C-JS (Jest)",
        "Track D (CLI projects)",
    ):
        if "Java+JS" in tr:
            rows = [r for r in completed if r["track_group"] == "C"]
        else:
            rows = [r for r in completed if r["track"] == tr]
        if rows:
            by_track[tr] = {a: agg([r for r in rows if r["agent"] == a]) for a in agents}

    # Per-task comparison and paired deltas (base = first agent of the run's pair, other = second)
    task_ids = sorted({tid for tid, agent in by_tid_agent})
    per_task = []
    both_solved = []
    only_base, only_other, neither = [], [], []
    context = {"base": base, "other": other}
    b_key, o_key = key_prefix(base), key_prefix(other) if other else None
    fields = {
        "passed": "passed",
        "tokens": "total_tokens",
        "uncached": "uncached_input_tokens",
        "output": "output_tokens",
        "cache_read": "cache_read_tokens",
        "wall": "agent_wall_time_sec",
        "status": "status",
    }
    for tid in task_ids:
        row = {"task_id": tid, "track": track_of(tid.split("_")[0])}
        for name in agents:
            recorded = by_tid_agent.get((tid, name), {})
            for suffix, field in fields.items():
                row[f"{key_prefix(name)}_{suffix}"] = recorded.get(field)
        per_task.append(row)
        k = by_tid_agent.get((tid, base))
        h = by_tid_agent.get((tid, other))
        if k and h and k.get("status") == "completed" and h.get("status") == "completed":
            row[f"token_ratio_{o_key}_over_{b_key}"] = round(
                (h.get("total_tokens") or 0) / max(1, k.get("total_tokens") or 1), 3
            )
        if not (k and h and k.get("status") == h.get("status") == "completed"):
            continue
        kp, hp = bool(k.get("passed")), bool(h.get("passed"))
        if kp and hp:
            both_solved.append(tid)
        elif kp and not hp:
            only_base.append(tid)
        elif hp and not kp:
            only_other.append(tid)
        elif k and h and k.get("status") == "completed" and h.get("status") == "completed":
            neither.append(tid)

    paired = None
    if len(both_solved) >= 1:
        kr = [by_tid_agent[(t, base)]["total_tokens"] for t in both_solved]
        hr = [by_tid_agent[(t, other)]["total_tokens"] for t in both_solved]
        ratios = [h / max(1, k) for k, h in zip(kr, hr)]
        paired = {
            "tasks_both_solved": both_solved,
            f"only_{b_key}_solved": only_base,
            f"only_{o_key}_solved": only_other,
            "neither_solved": neither,
            f"{b_key}_mean_total_on_both": mean(kr),
            f"{o_key}_mean_total_on_both": mean(hr),
            f"mean_ratio_{o_key}_over_{b_key}": round(statistics.mean(ratios), 4),
            f"median_ratio_{o_key}_over_{b_key}": round(statistics.median(ratios), 4),
            f"{o_key}_cheaper_count_on_both": sum(1 for x in ratios if x < 1.0),
            f"{b_key}_cheaper_count_on_both": sum(1 for x in ratios if x > 1.0),
            "ties": sum(1 for x in ratios if x == 1.0),
            f"mean_total_delta_{o_key}_minus_{b_key}": round(
                statistics.mean(h - k for k, h in zip(kr, hr)), 1
            ),
            f"{b_key}_mean_uncached_on_both": mean(
                [by_tid_agent[(t, base)]["uncached_input_tokens"] for t in both_solved]
            ),
            f"{o_key}_mean_uncached_on_both": mean(
                [by_tid_agent[(t, other)]["uncached_input_tokens"] for t in both_solved]
            ),
            f"{b_key}_mean_output_on_both": mean(
                [by_tid_agent[(t, base)]["output_tokens"] for t in both_solved]
            ),
            f"{o_key}_mean_output_on_both": mean(
                [by_tid_agent[(t, other)]["output_tokens"] for t in both_solved]
            ),
        }
    else:
        paired = {
            "tasks_both_solved": both_solved,
            f"only_{b_key}_solved": only_base,
            f"only_{o_key}_solved": only_other,
            "neither_solved": neither,
        }

    middle_known = [
        r.get("middle_session_id_in_report")
        for r in enriched
        if r.get("status") == "completed" and r.get("middle_session_id_in_report") is not None
    ]
    integrity = {
        "all_prompt_sha256_verified": all(
            r.get("prompt_sha256_verified") for r in enriched if r.get("status") == "completed"
        ),
        "all_single_session": all(
            r.get("single_session") for r in enriched if r.get("status") == "completed"
        ),
        "all_in_middle_report": all(middle_known) if middle_known else None,
        "prompt_verbatim_count": sum(1 for r in enriched if r.get("prompt_delivered_verbatim")),
        "completed_count": len(completed),
    }

    return {
        "source_dir": str(results_dir),
        "generated_summary_meta": {
            k: summary.get(k)
            for k in (
                "wall_time_sec",
                "mode",
                "direct_provider",
                "mock_backend",
                "provider_config",
                "model_alias",
                "seeds",
                "finished_at",
            )
        },
        "comparison_agents": context,
        "labels": labels,
        "overall": overall,
        "by_track": by_track,
        "paired": paired if other else None,
        "per_task": per_task,
        "integrity": integrity,
        "runs_detail": enriched,
    }


def fmt_int(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:,.1f}"
    return f"{v:,}"


def _metrics(row):
    yield (
        "Passed / runs (pass rate)",
        (f"{row['passed']}/{row['runs']} ({row['pass_rate'] * 100:.1f}%)" if row.get("runs") else "-"),
    )
    for title, key in (
        ("Mean total tokens (all runs)", "mean_total_tokens"),
        ("Median total tokens", "median_total_tokens"),
        ("Mean uncached input tokens", "mean_uncached_input"),
        ("Mean cache-read tokens", "mean_cache_read"),
    ):
        yield title, fmt_int(row.get(key))
    ratio = row.get("cache_hit_ratio")
    yield "Cache hit ratio", f"{ratio * 100:.1f}%" if ratio is not None else "-"
    for title, key in (
        ("Mean output tokens", "mean_output"),
        ("Portfolio tokens / solved task", "tokens_per_solved"),
        ("Mean LLM requests", "mean_llm_requests"),
        ("Mean tool calls emitted (exact)", "mean_tool_calls"),
    ):
        yield title, fmt_int(row.get(key))
    yield "Tool success / failure", f"{row.get('tool_success', '-')}/{row.get('tool_failure', '-')}"
    for title, key in (
        ("Mean wall time (s)", "mean_wall_sec"),
        ("Mean tools offered", "mean_tools_offered"),
        ("Mean tool schema chars", "mean_tool_schema_chars"),
        ("Mean system prompt chars", "mean_system_chars"),
        ("Mean first-call prompt tokens", "mean_first_prompt_tokens"),
        ("Mean max-call prompt tokens", "mean_max_prompt_tokens"),
    ):
        yield title, fmt_int(row.get(key))


def _outcome(row, key):
    status = row.get(f"{key}_status")
    if status == "completed":
        return "✅" if row.get(f"{key}_passed") else "❌"
    return {"skipped_env": "⏭", "error": "Error"}.get(status, "-")


def build_markdown_tables(data: dict) -> str:
    pair = data.get("comparison_agents") or dict(zip(("base", "other"), DISPLAY_NAMES))
    agents = [name for name in (pair["base"], pair["other"]) if name]
    keys = [key_prefix(name) for name in agents]
    labels = [data.get("labels", {}).get(name, display_name(name)).replace("|", r"\|") for name in agents]
    lines = ["# Coding agent benchmark", ""]
    if data.get("generated_summary_meta", {}).get("mock_backend"):
        lines += [
            "**Mock verification only.** Token counts are synthetic. The mock exercises shell tools and does not solve tasks.",
            "",
        ]
    counts = Counter(r["status"] for r in data.get("runs_detail", []))
    lines.append(
        f"{counts['completed']} completed, {counts['skipped_env']} skipped, {counts['error']} errors."
    )

    def add_row(values):
        lines.append("| " + " | ".join(map(str, values)) + " |")

    for title, ov in (("Overall", data["overall"]), *data["by_track"].items()):
        lines.append(f"\n**{title}**\n")
        add_row(["Metric", *labels])
        add_row(["---", *(["---:"] * len(agents))])
        columns = [dict(_metrics(ov.get(name, {}))) for name in agents]
        for metric in columns[0]:
            add_row([metric, *(col[metric] for col in columns)])

    lines.append("\n### Per-task results\n")
    header = [
        "Task",
        "Track",
        *(f"{label} pass" for label in labels),
        *(f"{label} total tok" for label in labels),
    ]
    if len(keys) == 2:
        header.append(f"{labels[1]}/{labels[0]} tok ratio")
    header.extend(f"{label} wall s" for label in labels)
    add_row(header)
    add_row(["---", "---", *(["---:"] * (len(header) - 2))])
    for row in data["per_task"]:
        cells = [row["task_id"], row["track"], *(_outcome(row, key) for key in keys)]
        cells.extend(fmt_int(row.get(f"{key}_tokens")) for key in keys)
        if len(keys) == 2:
            cells.append(row.get(f"token_ratio_{keys[1]}_over_{keys[0]}", "-"))
        cells.extend(fmt_int(row.get(f"{key}_wall")) for key in keys)
        add_row(cells)
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    data = analyze(Path(args.results))
    out = Path(args.out) if args.out else Path(args.results) / "analysis.json"
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    md = build_markdown_tables(data)
    (out.parent / "analysis_tables.md").write_text(md, encoding="utf-8")
    print(
        json.dumps(
            {"overall": data["overall"], "paired": data["paired"], "integrity": data["integrity"]},
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
