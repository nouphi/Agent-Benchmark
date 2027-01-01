#!/usr/bin/env python3
"""Plan or run configured coding clients through one recording Kimix middle process."""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import random
import re
import shutil
import subprocess
import threading
import time
import uuid
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import verify_bench
from bench_clients import (
    LOCAL_KEY,
    Model,
    archive_native,
    build_agent_env,
    make_client,
    run_subprocess_bounded,
)
from bench_config import DEFAULT_CONFIG, HERE, LOCAL_CONFIG, load_question_bank, local_path, parse_settings
from bench_evidence import (
    NATIVE_LOGS,
    load_json,
    record_session,
    run_directory,
    save_json,
    sha256_bytes,
    sha256_text,
    summarize,
)
from bench_mock import MockLLMServer
from bench_relay import MiddleServer
from reset_env import (
    clean_batch,
    clean_env,
    exclusive_files,
    expected_reference_failure,
    remove_tree,
    task_digest,
)


def copy_tree_clean(src: Path, dst: Path) -> None:
    """Fast fresh copy of a clean template into a non-existent destination."""
    local_path(dst)
    if dst.exists():
        remove_tree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        # robocopy exit codes 0..7 indicate success
        cp = subprocess.run(
            [
                "robocopy",
                str(src),
                str(dst),
                "/E",
                "/NFL",
                "/NDL",
                "/NJH",
                "/NJS",
                "/NP",
                "/MT:8",
                "/R:2",
                "/W:1",
                "/XJ",
                "/XD",
                ".git",
                "/XF",
                ".template_complete",
                ".extract_complete",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            shell=False,
            timeout=900,
        )
        if cp.returncode < 8:
            remove_tree(dst / ".git")
            return
        remove_tree(dst)
    shutil.copytree(
        src,
        dst,
        ignore=shutil.ignore_patterns(".git", ".template_complete", ".extract_complete"),
        copy_function=shutil.copy2,
    )
    remove_tree(dst / ".git")


def load_bench(path: Path) -> dict:
    return load_question_bank(path)


def verify_prompt_integrity(task: dict) -> bool:
    prompt = task["prompt"]
    ok_sha = sha256_text(prompt) == task.get("prompt_sha256")
    ok_len = len(prompt.encode("utf-8")) == int(task.get("prompt_utf8_bytes", -1))
    return ok_sha and ok_len


def write_inline_setup_files(task: dict, workspace: Path) -> dict[str, bool]:
    hashes_ok: dict[str, bool] = {}
    expected_hashes = task["setup"].get("file_sha256") or {}
    if set(expected_hashes) != set(task["setup"]["files"]):
        raise ValueError("Incomplete setup file hash list")
    for rel, content in task["setup"]["files"].items():
        dest = workspace / rel
        if not dest.resolve().is_relative_to(workspace.resolve()) or ":" in rel or ".." in Path(rel).parts:
            raise ValueError("Invalid setup path")
        dest.parent.mkdir(parents=True, exist_ok=True)
        raw = content.encode("utf-8")
        with open(dest, "wb") as fh:
            fh.write(raw)
        hashes_ok[rel] = sha256_bytes(raw) == expected_hashes.get(rel)
    return hashes_ok


def prepare_workspace(task: dict, workspace: Path, templates_root: Path) -> dict[str, Any]:
    """Reset target environment to a pristine state before each run."""
    remove_tree(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    setup = task["setup"]
    if setup["type"] == "inline_files":
        hashes_ok = write_inline_setup_files(task, workspace)
        return {
            "kind": "inline_files",
            "file_hashes_ok": hashes_ok,
            "git_present": (workspace / ".git").exists(),
        }
    tdir = templates_root / task["id"]
    if not (tdir / ".template_complete").is_file():
        raise FileNotFoundError(f"clean template missing: {tdir}")
    remove_tree(workspace)
    copy_tree_clean(tdir, workspace)
    return {
        "kind": "repo_template",
        "template": str(tdir),
        "git_present": (workspace / ".git").exists(),
        "workspace": str(workspace),
    }


def select_task_ids(bench: dict, args: argparse.Namespace) -> list[str]:
    all_ids = [t["id"] for t in bench["tasks"]]
    if args.tasks and args.tasks.lower() != "all":
        wanted = [x.strip().upper() for x in args.tasks.split(",") if x.strip()]
        unknown = set(wanted) - set(all_ids)
        if unknown:
            raise ValueError(f"unknown task ids: {sorted(unknown)}; available: {all_ids}")
        return [tid for tid in all_ids if tid in wanted]
    if args.subset:
        rec = (bench.get("scoring") or {}).get("recommended_design", {})
        key = {
            "starter12": "python_java_starter_12_ids",
            "calibration18": "calibration_shortlist_18_ids",
        }.get(args.subset)
        if not key:
            raise ValueError(f"unknown --subset {args.subset}; choose starter12 or calibration18")
        sub = rec[key]
        return [tid for tid in all_ids if tid in sub]
    return all_ids


def task_env_ready(task, runtime_cfg, templates_root, preflight):
    if preflight is None:
        return False, "missing preflight.json"
    entry = preflight.get(task["id"], {})
    if entry.get("task_digest") != task_digest(task):
        return False, "missing or stale preflight"
    if entry.get("env_ready") is not True:
        return False, "missing or failed gold/base preflight"
    return dependencies_ready(task, runtime_cfg, templates_root)


def dependencies_ready(task: dict, runtime_cfg: dict, templates_root: Path) -> tuple[bool, str]:
    stype = task["setup"]["type"]
    rf = task["environment"]["runtime_family"]
    if stype == "inline_files":
        exe = runtime_cfg.get("python_executables", {}).get(rf)
        if exe and Path(exe).is_file():
            return True, "ready"
        return False, f"python executable missing for {rf}"
    tdir = templates_root / task["id"]
    if not (tdir / ".template_complete").is_file():
        return False, f"template missing: {tdir}"
    if rf in ("python3.9_sympy", "python3.9_pytest"):
        exe = runtime_cfg.get("python_executables", {}).get(rf)
        if not exe or not Path(exe).is_file():
            return False, f"python executable missing: {exe}"
    elif rf == "node20_jest":
        node_cmd = runtime_cfg.get("node_cmd")
        if not node_cmd or not Path(node_cmd).is_file():
            return False, f"node missing: {node_cmd}"
        if not (tdir / "node_modules/jest/bin/jest.js").is_file():
            return False, f"node_modules missing in template {tdir}"
    elif rf == "jdk11_maven":
        jdk = runtime_cfg.get("jdk_home")
        mvn = runtime_cfg.get("maven_cmd")
        if not jdk or not (Path(jdk) / "bin/java.exe").is_file() or not mvn or not Path(mvn).is_file():
            return False, "jdk/maven missing"
        m2 = runtime_cfg.get("m2_repo")
        if (
            not m2
            or not (Path(m2) / "org/apache/maven/plugins").is_dir()
            or not Path(runtime_cfg.get("maven_settings_xml", "")).is_file()
        ):
            return False, f"m2 repo missing: {m2}"
    return True, "ready"


def run_agent(item, task, args, runtime, client, middle, model):
    agent, tid, seed = item["agent"], task["id"], item["seed_index"]
    run_id = uuid.uuid4().hex[:12]
    dest = run_directory(args.out, item, args.settings.seeds)
    dest.mkdir(parents=True)
    root = args.env_root / "workspaces" / run_id
    workspace, home = root / "work", root / "home"
    result = dict(
        agent=agent,
        task_id=tid,
        seed_index=seed,
        run_id=run_id,
        result_dir=str(dest),
        status="error",
        passed=None,
    )
    try:
        setup = prepare_workspace(task, workspace, Path(runtime["template_root"]))
        if setup["git_present"] or not all(setup.get("file_hashes_ok", {}).values()):
            raise ValueError("Workspace integrity check failed")
        save_json(dest / "setup_info.json", setup)
        # Git obeys the ceiling. Clients that independently walk parents for
        # AGENTS.md/skills stop at this empty marker OUTSIDE the task tree.
        (root / ".git").mkdir()
        env = build_agent_env(task, runtime, clean_env(home))
        env.update(
            BENCH_LOCAL_KEY=LOCAL_KEY,
            BENCH_SESSION=run_id,
            GIT_CEILING_DIRECTORIES=root.resolve().as_posix(),
        )
        prompt = task["prompt"]
        prompt_file = home / "prompt.txt"
        prompt_file.write_bytes(prompt.encode())
        result["prompt_sha256_verified"] = sha256_bytes(prompt_file.read_bytes()) == task["prompt_sha256"]
        if not result["prompt_sha256_verified"]:
            raise ValueError("Prompt checksum mismatch")
        shutil.copyfile(prompt_file, dest / "prompt.txt")
        cfg = client.config(model)
        save_json(home / "client_config.json", cfg)
        save_json(dest / "client_config.json", cfg)
        command, stdin = client.prepare(workspace, home, env, dest, result)
        offsets = middle.snapshot_offsets()
        proc = run_subprocess_bounded(
            command,
            cwd=workspace,
            env=env,
            stdin_text=stdin,
            timeout_s=client.target.timeout,
            out_path=dest / "agent_stdout.log",
            err_path=dest / "agent_stderr.log",
        )
        result["process"] = proc
        if hasattr(client, "finalize"):
            client.finalize(workspace, home, env, dest, result)
        suffixes = getattr(client, "archive_suffixes", (".jsonl", ".json", ".log"))
        result["native_history"] = archive_native(
            client.native_dir(workspace, home), dest / "native", suffixes
        )
        result["mock_marker"] = (workspace / "mock_bench_marker.txt").is_file() if args.mock_backend else None
        result.update(record_session(middle, offsets, prompt, dest, proc))
        if proc["timed_out"] or proc["returncode"]:
            raise RuntimeError(f"Agent process failed, rc={proc['returncode']} timeout={proc['timed_out']}")
        native_missing = client.check_native(dest / "native", result)
        result["native_evidence_ok"] = not native_missing
        if native_missing:
            raise RuntimeError(f"Missing native wire, context or history: {native_missing}")
        if args.mock_backend and args.mock_tool_calls and not result["mock_marker"]:
            raise RuntimeError("Mock shell marker missing")
        if not (
            result["single_session"]
            and result["middle_session_id_in_report"]
            and result["total_tokens"] > 0
            and result["responses_ok"]
            and result["native_history"]
        ):
            raise RuntimeError("Missing or ambiguous session, usage, analyzer or native history")
        # Snapshot only source files. No private verifier directory exists during agent execution.
        candidate = args.env_root / "tmp" / run_id
        candidate.mkdir()
        verify_bench.collect_candidate_source(workspace, candidate, task["verification"]["allowed_source"])
        result["status"] = "pending_grade"
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        remove_tree(root)
    save_json(dest / "run_result.json", result)
    return result


def grade(result, task, args, runtime):
    if result["status"] != "pending_grade":
        return
    candidate = args.env_root / "tmp" / result["run_id"]
    dest = Path(result["result_dir"])
    verification = verify_bench.verify_task(task, candidate, runtime_config=runtime)
    save_json(dest / "verification.json", verification)
    result["verification"] = {
        k: verification[k] for k in ("passed", "error", "returncode", "elapsed_sec") if k in verification
    }
    if verification.get("error") or verification.get("check_parse_error"):
        result.update(status="error", error="Verifier failure, inspect verification.json")
    else:
        result.update(status="completed", passed=verification["passed"])
    save_json(dest / "run_result.json", result)
    remove_tree(candidate)


def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, help="Fresh project-local batch directory")
    ap.add_argument("--results-root", type=Path)
    ap.add_argument("--provider-config", type=Path)
    ap.add_argument("--model-alias")
    ap.add_argument("--middle-repo", type=Path)
    ap.add_argument("--middle-python", type=Path)
    ap.add_argument("--middle-source", type=Path)
    ap.add_argument("--kimix-repo", type=Path)
    ap.add_argument("--kimix-exe", "--kimix-python", type=Path)
    ap.add_argument("--nouphi-repo", type=Path)
    ap.add_argument("--nouphi-exe", type=Path)
    ap.add_argument("--agents", help="One or two comma-separated profile names")
    ap.add_argument("--tasks")
    ap.add_argument("--subset", choices=["starter12", "calibration18"])
    ap.add_argument("--seeds", type=int)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--order-seed", type=int)
    ap.add_argument("--agent-timeout", type=float)
    ap.add_argument("--dry-run", action="store_true", help="Plan only, never launch clients or provider")
    ap.add_argument("--mock-backend", action="store_true", help="Use a local synthetic upstream")
    ap.add_argument("--mock-tool-calls", type=int, choices=[0, 1], default=1)
    args = parse_settings(ap, argv)
    if not args.subset:
        args.tasks = args.settings.tasks
    prefix = "plan" if args.dry_run else "mock" if args.mock_backend else "real"
    name = f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    args.out = local_path(args.out or args.settings.paths.results_root / name)
    if args.out.is_relative_to(args.env_root) or args.out.exists():
        ap.error("Choose a new output directory outside the environment")
    return args


def build_plan(args, tasks, tids, runtime, clients):
    settings = args.settings
    relay = settings.middle
    template_root = Path(runtime.get("template_root", args.env_root / "templates"))
    preflight_file = args.env_root / "preflight.json"
    preflight = load_json(preflight_file) if preflight_file.is_file() else None
    rng = random.Random(settings.order_seed)
    rng.shuffle(tids)
    items = []
    targets = {}
    for name, client in clients.items():
        target = client.target
        targets[name] = dict(
            adapter=target.adapter,
            label=target.label,
            executable=str(target.executable),
            timeout=target.timeout,
            max_context_size=target.max_context_size,
            thinking=target.thinking,
            thinking_effort=target.thinking_effort,
            reasoning_key=target.reasoning_key,
        )
    for tid in tids:
        task = tasks[tid]
        if not re.fullmatch(r"T\d{2,3}", tid) or not verify_prompt_integrity(task):
            raise ValueError(f"Invalid task ID or prompt hash for {tid}")
        ready, reason = task_env_ready(task, runtime, template_root, preflight)
        expected_skip = not ready and expected_reference_failure(
            task, (preflight or {}).get(tid, {}), settings.allowed_skips
        )
        if task["setup"]["type"] == "inline_files":
            hashes = {k: sha256_text(v) for k, v in task["setup"]["files"].items()}
            if hashes != task["setup"]["file_sha256"]:
                raise ValueError(f"Setup hash mismatch for {tid}")
        pair = settings.agents.copy()
        rng.shuffle(pair)
        for agent in pair:
            command = clients[agent].command(Path("<workspace>"), Path("<home>"))
            available = Path(command[0]).is_file() and relay.python.is_file()
            for seed in range(settings.seeds):
                items.append(
                    dict(
                        agent=agent,
                        task_id=tid,
                        seed_index=seed,
                        runtime_family=task["environment"]["runtime_family"],
                        prompt_sha256=task["prompt_sha256"],
                        runnable_env=ready and available,
                        allowed_skip=expected_skip and available,
                        env_reason=reason if available else "missing CLI or middle",
                        agent_command_template=command,
                        agent_interpreter_available=available,
                    )
                )
    count = sum(x["runnable_env"] for x in items)
    meta = dict(
        mode="-vs-".join(settings.agents),
        targets=targets,
        agents=settings.agents,
        seeds=settings.seeds,
        model_alias=relay.model_alias,
        mock_tool_calls=args.mock_tool_calls if args.mock_backend else None,
        mock_backend=args.mock_backend,
        provider_config=None if args.mock_backend else settings.paths.provider_config.as_posix(),
        middle_repo=str(relay.repo),
        middle_python=str(relay.python),
        middle_source=str(relay.source),
        analyze_enabled=True,
        session_stream_jsonl=True,
        total_planned=len(items),
        runnable_count=count,
    )
    return meta, items


def private_files(args):
    settings = args.settings
    private = [DEFAULT_CONFIG, LOCAL_CONFIG]
    for path in settings.protected_inputs:
        private.append(path)
        if path.is_dir():
            private.extend(file for file in path.rglob("*") if file.is_file())
    private.extend([
        HERE / "bench_cases/benchmark_verifier_private.json",
        HERE / "bench_cases/benchmark_tasks_public.json",
        HERE / "coding_agent_token_cost_benchmarks.md",
        HERE / "cli_check.py",
        args.env_root / "preflight.json",
        HERE / "report.md",
        HERE / "reference_offline_verifier.py",
        HERE / "verify_bench.py",
    ])
    # Keep previous private grader diagnostics and evaluator bytecode inaccessible.
    private.extend((HERE / "__pycache__").glob("cli_check*.pyc"))
    private.extend((HERE / "__pycache__").glob("verify_bench*.pyc"))
    for root in settings.archive_roots:
        private.extend(root.glob("*/*/*/verification.json"))
    private.extend((HERE / "defections").rglob("*.md"))
    private.extend([args.env_root / "runtime_config.json", HERE / "AGENTS.md"])
    return private


def execute(args):
    start = time.monotonic()
    settings = args.settings
    bench = load_bench(args.questions)
    tasks = {t["id"]: t for t in bench["tasks"]}
    tids = select_task_ids(bench, args)
    if not tids or len(tasks) != len(bench["tasks"]):
        raise ValueError("Empty selection or duplicate task IDs")
    cfg_path = args.env_root / "runtime_config.json"
    runtime = load_json(cfg_path) if cfg_path.exists() else {}
    clients = {name: make_client(settings.targets[name]) for name in settings.agents}
    meta, items = build_plan(args, tasks, tids, runtime, clients)
    count = meta["runnable_count"]
    args.out.mkdir(parents=True)
    print(f"Output {args.out}\nRunnable {count}/{len(items)}", flush=True)
    save_json(
        args.out / "dry_run_plan.json" if args.dry_run else args.out / "plan.json",
        dict(meta, dry_run=args.dry_run, items=items),
    )
    if args.dry_run:
        return 0
    if not count or any(not (item["runnable_env"] or item["allowed_skip"]) for item in items):
        raise SystemExit(
            "Missing preflight, task dependency or agent. Check plan.json and run prepare_env.py."
        )
    results = [
        dict(
            task_id=i["task_id"],
            agent=i["agent"],
            seed_index=i["seed_index"],
            status="skipped_env",
            passed=None,
            env_reason=i["env_reason"],
        )
        for i in items
        if not i["runnable_env"]
    ]
    private = private_files(args)
    with ExitStack() as stack:
        if args.mock_backend:
            mock = MockLLMServer(args.mock_tool_calls)
            mock.start()
            stack.callback(mock.stop)
            provider = mock.provider_dict()
        else:
            provider = load_json(settings.paths.provider_config)
        stack.enter_context(exclusive_files(private))
        for client in clients.values():
            client.check_toolchains(items, runtime, args)
        middle = MiddleServer(
            settings=settings.middle,
            provider_config=provider,
            middle_dir=args.out / "middle",
        )
        middle.config_path = args.env_root / "tmp" / "middle_config.json"
        stack.callback(middle.stop)
        middle.start()
        models = {name: Model.for_target(client.target, middle, provider) for name, client in clients.items()}
        save_json(
            args.out / "middle_info.json",
            dict(
                pid=middle.proc.pid,
                base_url=middle.base_url,
                model_alias=middle.model_alias,
                stream_dir=str(middle.stream_dir),
            ),
        )
        print(f"Recording with Kimix middle PID {middle.proc.pid} at {middle.base_url}", flush=True)

        def run_task(tid):
            # Never allow simultaneous copies of a prompt in the same recorder.
            for i in items:
                if i["task_id"] == tid and i["runnable_env"]:
                    name = i["agent"]
                    r = run_agent(i, tasks[tid], args, runtime, clients[name], middle, models[name])
                    with progress:
                        results.append(r)
                        save_json(args.out / "partial_results.json", results)
                        print(
                            f"[{len(results)}/{len(items)}] {r['agent']} {tid} "
                            f"{r.get('error', r['status'])} tokens={r.get('total_tokens')}",
                            flush=True,
                        )

        progress = threading.Lock()
        with cf.ThreadPoolExecutor(max_workers=settings.workers) as pool:
            list(pool.map(run_task, tids))
        save_json(args.out / "middle_analyze_final.json", middle.get_analyze_report())
    with exclusive_files(private), cf.ThreadPoolExecutor(max_workers=min(settings.workers, 4)) as pool:
        list(pool.map(lambda r: grade(r, tasks[r["task_id"]], args, runtime), results))
    results.sort(key=lambda r: (r["task_id"], r["agent"], r["seed_index"]))
    summary = dict(
        meta,
        runs=results,
        by_agent=summarize(results, settings.agents),
        finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        wall_time_sec=round(time.monotonic() - start, 2),
    )
    save_json(args.out / "benchmark_summary.json", summary)
    (args.out / "partial_results.json").unlink(missing_ok=True)
    print(json.dumps(summary["by_agent"], indent=2))
    return int(any(r["status"] == "error" for r in results))


def main(argv=None):
    args = parse_args(argv)
    if args.dry_run:
        return execute(args)
    with clean_batch(args.env_root):
        return execute(args)


if __name__ == "__main__":
    raise SystemExit(main())
