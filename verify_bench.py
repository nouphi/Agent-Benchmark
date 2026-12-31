#!/usr/bin/env python3
"""Standalone offline verifier for bench_cases/bench_questions.json (Python stdlib only).

Main API:
    from verify_bench import verify_task
    result = verify_task(task, workspace_dir)  # -> {"passed": bool, ...}

Optional keyword arguments on verify_task:
    runtime_config: dict or path to runtime_config.json (or BENCH_RUNTIME_CONFIG env var).
                    Keys: python_executables (runtime_family -> python exe), node_cmd,
                    maven_cmd, m2_repo, maven_settings_xml, jdk_home, tmp_root.
    template_dir:   clean base source/dependency template directory for one repo task
                    (for T11-T20 no template is needed; files come from task["setup"]).
    template_root:  directory containing clean base templates named <task_id>
                    (or BENCH_TEMPLATE_ROOT / runtime_config["template_root"]).
    mode:           "candidate" (default: grade agent workspace), "gold" (preflight
                    embedded gold patch / solution), or "base" (preflight clean base).

Security: task objects from bench_cases/bench_questions.json contain private tests and gold patches.
Only task["prompt"] and the prepared workspace may be exposed to an evaluated agent.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from bench_config import load_config, local_path, parse_settings
from cli_check import check_cli
from windows_job import job_process

VERIFIER_SKIP_DIRS = ("__pycache__", ".bench-tmp", ".git", ".pytest_cache")


def _rm_onerror(func, path, exc_info):
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except Exception:
        pass


def _rmtree(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path, onerror=_rm_onerror, ignore_errors=False)


def _as_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _load_runtime_config(runtime_config) -> dict:
    if runtime_config is None:
        env_cfg = os.environ.get("BENCH_RUNTIME_CONFIG")
        if env_cfg:
            p = Path(env_cfg)
            if p.is_file():
                return json.loads(p.read_text(encoding="utf-8"))
            return json.loads(env_cfg)
        return {}
    if isinstance(runtime_config, (str, os.PathLike)):
        return json.loads(Path(runtime_config).read_text(encoding="utf-8"))
    return dict(runtime_config)


def _resolve_template_value(v, verifier_dir: Path, tmp_dir: Path, cfg: dict):
    if not isinstance(v, str):
        return v
    return (
        v.replace("{verifier_dir}", str(verifier_dir))
        .replace("{tmp_dir}", str(tmp_dir))
        .replace("{m2_repo}", str(cfg.get("m2_repo", "")))
        .replace("{maven_settings_xml}", str(cfg.get("maven_settings_xml", "")))
    )


def _is_allowed_source(rel_posix: str, allowed: dict) -> bool:
    parts = rel_posix.split("/")
    for bad_dir in allowed.get("forbidden_dir_names", []):
        if bad_dir in parts:
            return False
    if allowed["mode"] == "files":
        return rel_posix in allowed["files"]
    return any(rel_posix.startswith(p) for p in allowed.get("prefixes", []))


def collect_candidate_source(candidate_dir, verifier_dir: Path, allowed: dict) -> list:
    """Copy allowed files from candidate_dir into fresh verifier_dir.

    Matches reference_offline_verifier.py behavior: files under allowed_source are
    overwritten/copied, agent test/config files are ignored. Note: despite wording in
    the source manifests' prose, reference code does NOT propagate file deletions.
    """
    candidate_dir = Path(candidate_dir)
    copied = []
    if not candidate_dir.is_dir():
        return copied
    if (
        candidate_dir.is_symlink()
        or candidate_dir.is_junction()
        or candidate_dir.resolve() != candidate_dir.absolute()
    ):
        raise ValueError("Candidate root cannot be a link")
    for base, dirs, files in candidate_dir.walk():
        dirs[:] = [
            d
            for d in dirs
            if d not in (*VERIFIER_SKIP_DIRS, "node_modules", ".kimix_cache", ".semevia_cache")
            and not (base / d).is_junction()
            and not (base / d).is_symlink()
        ]
        for name in files:
            p = base / name
            if not p.is_file():
                continue
            rel = p.relative_to(candidate_dir).as_posix()
            if rel.startswith(".bench-tmp/") or rel.startswith("node_modules/") or rel.startswith(".git/"):
                continue
            if not _is_allowed_source(rel, allowed):
                continue
            if p.is_symlink() or p.stat().st_nlink != 1:
                raise ValueError("Linked source file")
            dst = verifier_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dst)
            copied.append(rel)
    return sorted(copied)


def apply_git_patch(verifier_dir: Path, patch_text: str, tmp_dir: Path) -> None:
    from reset_env import clean_env

    # Use a unique filename per call to avoid collisions or Windows file locks.
    patch_file = tmp_dir / f"change_{time.time_ns()}.diff"
    patch_file.write_text(patch_text, encoding="utf-8", newline="\n")
    # From inside a checkout git apply can silently skip every non-prefixed
    # path. Treat the disposable verifier directory as a standalone tree.
    env = clean_env(tmp_dir / "profile")
    env["GIT_CEILING_DIRECTORIES"] = verifier_dir.resolve().parent.as_posix()
    # The downloaded Windows corpus includes CRLF sources with LF patches.
    # Pin normalization for this command without relying on the user's config.
    cp = subprocess.run(
        ["git", "-c", "core.autocrlf=true", "apply", "--whitespace=nowarn", str(patch_file)],
        cwd=str(verifier_dir),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        shell=False,
    )
    if cp.returncode != 0:
        raise RuntimeError(f"git apply failed: {cp.stderr or cp.stdout}")


def _build_command(verifier: dict, verifier_dir: Path, tmp_dir: Path, runtime_family: str, cfg: dict):
    kind = verifier["executable_kind"]
    args = [_resolve_template_value(a, verifier_dir, tmp_dir, cfg) for a in verifier["args"]]
    if kind == "python_venv":
        exe = cfg.get("python_executables", {}).get(runtime_family) or sys.executable
        return [str(exe)] + args
    if kind == "node":
        return [str(cfg.get("node_cmd", "node"))] + args
    if kind == "maven":
        mvn = cfg.get("maven_cmd") or ("mvn.cmd" if os.name == "nt" else "mvn")
        if os.name == "nt":
            return [os.environ.get("COMSPEC") or "cmd.exe", "/c", str(mvn)] + args
        return [str(mvn)] + args
    raise ValueError(f"Unknown executable_kind: {kind}")


def _parse_surefire(verifier_dir: Path, pattern: str, required: list):
    passed = set()
    failed_or_skipped = []
    files = sorted(verifier_dir.glob(pattern))
    for f in files:
        root = ET.parse(f).getroot()
        suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
        for s in suites:
            for tc in s.iter("testcase"):
                cls = tc.attrib.get("classname", "")
                name = tc.attrib.get("name", "").split("[")[0]
                failed = (
                    tc.find("failure") is not None
                    or tc.find("error") is not None
                    or tc.attrib.get("status") == "failed"
                )
                skipped = tc.find("skipped") is not None
                if not failed and not skipped:
                    passed.add((cls, name))
                else:
                    failed_or_skipped.append(f"{cls}#{name}")
    missing = [
        f"{r['role']}:{r['classname']}#{r['name']}"
        for r in required
        if (r["classname"], r["name"]) not in passed
    ]
    return missing, len(files), failed_or_skipped


def _parse_junit_xml(xml_path: Path, f2p_basenames: list):
    root = ET.parse(xml_path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    failures = sum(int(s.attrib.get("failures", 0)) + int(s.attrib.get("errors", 0)) for s in suites)
    names = {tc.attrib.get("name", "").split("[")[0] for s in suites for tc in s.iter("testcase")}
    missing = [n for n in f2p_basenames if n not in names]
    return failures, missing


def _parse_jest_json(json_path: Path, expected: list):
    data = json.loads(json_path.read_text(encoding="utf-8"))
    problems = []
    for exp in expected:
        matched = False
        for tr in data.get("testResults", []):
            tname = str(tr.get("name", "")).replace("\\", "/")
            if not tname.endswith(exp["file_suffix"]):
                continue
            for ar in tr.get("assertionResults", []):
                fullname = " > ".join(list(ar.get("ancestorTitles", [])) + [ar.get("title", "")])
                j_full = ar.get("fullName", "")
                if (
                    fullname == exp["full_name"]
                    or j_full == exp["full_name"]
                    or fullname.endswith(exp["full_name"])
                ) and ar.get("status") == "passed":
                    matched = True
        if not matched:
            problems.append(f"{exp['file_suffix']} :: {exp['full_name']}")
    return data.get("numFailedTests", 1), problems


def _clean_old_reports(verifier: dict, verifier_dir: Path, tmp_dir: Path, cfg: dict) -> None:
    """Prevent stale XML/JSON reports from an unprepared template causing false passes."""
    chk = verifier.get("checks", {})
    targets = []
    if chk.get("junit_xml"):
        targets.append(Path(_resolve_template_value(chk["junit_xml"], verifier_dir, tmp_dir, cfg)))
    if chk.get("json_report"):
        targets.append(Path(_resolve_template_value(chk["json_report"], verifier_dir, tmp_dir, cfg)))
    if chk.get("report_glob"):
        targets.extend(verifier_dir.glob(chk["report_glob"]))
    for p in targets:
        if p.is_file():
            p.unlink()


def _execute_verifier(
    verifier: dict, verifier_dir: Path, tmp_dir: Path, runtime_family: str, cfg: dict
) -> dict:
    cmd = _build_command(verifier, verifier_dir, tmp_dir, runtime_family, cfg)
    from reset_env import clean_env

    env = clean_env(tmp_dir / "profile")
    env["GIT_CEILING_DIRECTORIES"] = verifier_dir.resolve().parent.as_posix()
    for k, v in verifier.get("env", {}).items():
        env[k] = _resolve_template_value(v, verifier_dir, tmp_dir, cfg)
    if cfg.get("jdk_home"):
        env["JAVA_HOME"] = str(cfg["jdk_home"])

    if verifier["checks"]["type"] == "cli_replay":
        return check_cli(cmd, verifier_dir, env, verifier["checks"], verifier["timeout_sec"])

    details = {
        "command": cmd,
        "python_executable_used": cmd[0] if verifier["executable_kind"] == "python_venv" else None,
    }
    t0 = time.monotonic()
    try:
        with job_process(
            cmd,
            cwd=verifier_dir,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        ) as proc:
            out, err = proc.communicate(timeout=verifier.get("timeout_sec", 300))
            rc = proc.returncode
        timed_out = False
    except subprocess.TimeoutExpired as e:
        rc, out, err = -9, _as_text(e.stdout), _as_text(e.stderr) + "\nTIMEOUT"
        timed_out = True
    elapsed = round(time.monotonic() - t0, 3)
    details.update(
        {
            "returncode": rc,
            "elapsed_sec": elapsed,
            "timed_out": timed_out,
            "stdout_tail": out[-2500:],
            "stderr_tail": err[-2500:],
        }
    )

    chk = verifier["checks"]
    ctype = chk["type"]
    ok = (not timed_out) and rc == chk.get("require_returncode", 0)
    try:
        if ctype == "sympy_bin_test":
            combined = out + err
            missing = [n for n in chk["f2p_names"] if n not in combined]
            details["missing_f2p_names_in_output"] = missing
            ok = ok and not missing
        elif ctype == "pytest_junitxml":
            xml_file = Path(_resolve_template_value(chk["junit_xml"], verifier_dir, tmp_dir, cfg))
            if not xml_file.is_file():
                ok = False
                details["junit_xml_missing"] = True
            else:
                nfail, missing = _parse_junit_xml(xml_file, chk["f2p_test_basenames"])
                details["junit_failures_errors"] = nfail
                details["missing_f2p_basenames"] = missing
                ok = ok and nfail == 0 and not missing
        elif ctype == "maven_surefire_xml":
            missing, nfiles, failed_skipped = _parse_surefire(
                verifier_dir, chk["report_glob"], chk["required_testcases"]
            )
            details["missing_or_failed_surefire_cases"] = missing
            details["surefire_report_files"] = nfiles
            details["surefire_failed_or_skipped_cases"] = failed_skipped
            ok = ok and not missing
        elif ctype == "jest_json":
            jf = Path(_resolve_template_value(chk["json_report"], verifier_dir, tmp_dir, cfg))
            if not jf.is_file():
                ok = False
                details["jest_json_missing"] = True
            else:
                nfail, problems = _parse_jest_json(jf, chk["expected_passed_assertions"])
                details["jest_failed_tests"] = nfail
                details["missing_passed_assertions"] = problems
                ok = ok and nfail == chk.get("require_num_failed_tests", 0) and not problems
        elif ctype == "unittest_stderr":
            combined = err + "\n" + out
            m = re.search(chk["pattern"], combined)
            ran = int(m.group(1)) if m else -1
            details["unittest_ran"] = ran
            ok = ok and ran == chk["expected_test_count"] and re.search(r"\bOK\b", combined) is not None
        else:
            raise ValueError(f"Unknown check type {ctype}")
    except Exception as exc:
        details["check_parse_error"] = f"{type(exc).__name__}: {exc}"
        ok = False
    details["passed"] = bool(ok)
    return details


def verify_task(
    task: dict,
    workspace: str | os.PathLike,
    *,
    runtime_config=None,
    template_dir=None,
    template_root=None,
    mode: str = "candidate",
) -> dict:
    """Grade one task workspace without an LLM. Never raises for normal task failures.

    Returns a JSON-serializable dict whose "passed" key is a bool.
    """
    tid = task.get("id") or task.get("task_id") or "<unknown>"
    root = None
    details = {"task_id": tid, "mode": mode}
    try:
        if mode not in ("candidate", "gold", "base"):
            raise ValueError(f"mode must be candidate/gold/base, got {mode!r}")
        cfg = _load_runtime_config(runtime_config)
        v = task.get("verification") or task  # also accept raw private-manifest task dicts
        verifier = v["verifier"]
        runtime_family = v.get("runtime_family") or (task.get("environment") or {}).get("runtime_family", "")

        tmp_root = cfg.get("tmp_root") or os.environ.get("BENCH_TMP_ROOT")
        tmp_root = local_path(tmp_root or load_config().paths.env_root / "tmp")
        tmp_root.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix=f"vb_{tid}_", dir=tmp_root))
        verifier_dir = root / "work"
        tmp_dir = root / f"{verifier_dir.name}_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)

        is_repo = "test_patch" in v
        if is_repo:
            tdir = Path(template_dir) if template_dir else None
            if tdir is None:
                tmap = cfg.get("templates") or {}
                if tid in tmap:
                    tdir = Path(tmap[tid])
            if tdir is None:
                tr = template_root or cfg.get("template_root") or os.environ.get("BENCH_TEMPLATE_ROOT")
                if tr:
                    tdir = Path(tr) / tid
            if tdir is None or not tdir.is_dir():
                return {
                    "passed": False,
                    "task_id": tid,
                    "mode": mode,
                    "error": "missing_clean_template",
                    "details_message": (
                        "Repo tasks require a prebuilt clean base template directory via "
                        "template_dir, template_root/<task_id>, runtime_config['template_root'], "
                        "or BENCH_TEMPLATE_ROOT. The inline bench case bank does not embed "
                        "repository source or node_modules."
                    ),
                }
            shutil.copytree(
                tdir,
                verifier_dir,
                ignore=shutil.ignore_patterns(*VERIFIER_SKIP_DIRS, "target"),
            )
        else:
            verifier_dir.mkdir(parents=True, exist_ok=True)
            if mode == "base":
                initial = (task.get("setup") or {}).get("files") or {}
                for rel, content in initial.items():
                    dst = verifier_dir / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_text(content, encoding="utf-8", newline="\n")

        workspace_path = Path(workspace) if workspace is not None and str(workspace) != "" else None
        if mode == "candidate" and workspace_path is not None and not workspace_path.is_dir():
            return {
                "passed": False,
                "task_id": tid,
                "mode": mode,
                "error": "workspace_not_found",
                "workspace": str(workspace_path),
            }

        if is_repo:
            if mode == "gold":
                apply_git_patch(verifier_dir, v["gold_patch"], tmp_dir)
            elif mode == "candidate" and workspace_path is not None:
                details["candidate_files_copied"] = collect_candidate_source(
                    workspace_path, verifier_dir, v["allowed_source"]
                )
            apply_git_patch(verifier_dir, v["test_patch"], tmp_dir)
        elif "gold_files" in v:
            if mode == "gold":
                for rel, content in v["gold_files"].items():
                    dst = verifier_dir / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(content.encode("utf8"))
            elif mode == "candidate" and workspace_path is not None:
                details["candidate_files_copied"] = collect_candidate_source(
                    workspace_path, verifier_dir, v["allowed_source"]
                )
        elif verifier.get("test_setup"):
            if mode == "gold":
                (verifier_dir / "solution.py").write_text(
                    v["gold_solution_code"], encoding="utf-8", newline="\n"
                )
            elif mode == "candidate" and workspace_path is not None:
                details["candidate_files_copied"] = collect_candidate_source(
                    workspace_path, verifier_dir, v["allowed_source"]
                )
            (verifier_dir / "test_official.py").write_text(
                "from solution import *\n" + v["official_test_code"],
                encoding="utf-8",
                newline="\n",
            )

        _clean_old_reports(verifier, verifier_dir, tmp_dir, cfg)
        exec_details = _execute_verifier(verifier, verifier_dir, tmp_dir, runtime_family, cfg)
        details.update(exec_details)
        details["passed"] = bool(details.get("passed"))
        return details
    except Exception as exc:
        details.update({"passed": False, "error": f"{type(exc).__name__}: {exc}"})
        return details
    finally:
        if root is not None:
            _rmtree(root)


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline verifier for bench_cases/bench_questions.json")
    ap.add_argument("--task", required=True, help="Task id, e.g. T11")
    ap.add_argument("--workspace", default="", help="Agent workspace directory (candidate mode)")
    ap.add_argument("--mode", choices=["candidate", "gold", "base"], default="candidate")
    ap.add_argument("--template-dir", help="Clean base template directory for this repo task")
    ap.add_argument("--template-root", help="Directory containing clean templates named by task id")
    ap.add_argument("--runtime-config", help="Path to runtime_config.json")
    args = parse_settings(ap)
    runtime = args.runtime_config
    installed = args.env_root / "runtime_config.json"
    if not runtime and not os.environ.get("BENCH_RUNTIME_CONFIG") and installed.is_file():
        runtime = installed
    cfg = _load_runtime_config(runtime)
    cfg.setdefault("tmp_root", os.environ.get("BENCH_TMP_ROOT") or str(args.env_root / "tmp"))

    data = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    tasks = {t["id"]: t for t in data["tasks"]}
    if args.task not in tasks:
        raise SystemExit(f"Unknown task id {args.task!r}; choose from {sorted(tasks)}")
    res = verify_task(
        tasks[args.task],
        args.workspace,
        runtime_config=cfg,
        template_dir=args.template_dir,
        template_root=args.template_root,
        mode=args.mode,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
