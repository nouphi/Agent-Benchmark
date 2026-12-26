"""Build a batch-specific Markdown report from actual recorded results."""

import argparse
import json
from pathlib import Path

from analyze_results import analyze, build_markdown_tables
from reset_env import local_path


def build(results):
    results = local_path(Path(results))
    data = analyze(results)
    meta = data["generated_summary_meta"]
    lines = build_markdown_tables(data).splitlines()
    lines[2:2] = [
        f"Batch `{results.name}` finished {meta['finished_at']} using model alias `{meta['model_alias']}`.",
        "",
    ]
    lines += ["", "## Recording checks", ""]
    stats = data["integrity"]
    lines += [
        f"- {stats['completed_count']} runs completed. {stats['prompt_verbatim_count']} prompts matched the wire text verbatim.",
        f"- All completed runs passed the input hash check — {stats['all_prompt_sha256_verified']}",
        f"- All completed runs had one recorded session — {stats['all_single_session']}",
        f"- All completed sessions appeared in the analyzer — {stats['all_in_middle_report']}",
        "",
        "Totals include prompt and completion tokens. Cache reads are part of the prompt. Reasoning is part of the completion.",
    ]
    for r in data["runs_detail"]:
        if r["status"] == "error":
            lines.append(f"- {r['agent']} {r['task_id']} failed with {r.get('error', 'unknown error')}")
    (results / "analysis.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf8")
    report = results / "report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    print(build(parser.parse_args().results))
