#!/usr/bin/env python3
"""Build and preflight native toolchains and clean base templates for the bench bank in bench_cases/bank.

Network is used ONLY here (build phase).  After this script succeeds, agent execution
and verification run fully offline with respect to task dependencies.

Usage:
    python prepare_env.py [--families ...] [--offline] [--config FILE]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

from bench_config import load_question_bank, parse_settings
from reset_env import clean_batch, expected_reference_failure, task_digest
from verify_bench import apply_git_patch, verify_task

NODE_VERSION = "v20.20.2"
MAVEN_VERSION = "3.9.9"
JDK11_URL = "https://api.adoptium.net/v3/binary/latest/11/ga/windows/x64/jdk/hotspot/normal/eclipse"
MAVEN_URL = f"https://mirrors.huaweicloud.com/apache/maven/maven-3/{MAVEN_VERSION}/binaries/apache-maven-{MAVEN_VERSION}-bin.zip"
MAVEN_FALLBACK_URL = f"https://archive.apache.org/dist/maven/maven-3/{MAVEN_VERSION}/binaries/apache-maven-{MAVEN_VERSION}-bin.zip"
NODE_URL = f"https://nodejs.org/dist/{NODE_VERSION}/node-{NODE_VERSION}-win-x64.zip"

_log_lock = threading.Lock()


def log(msg: str) -> None:
    with _log_lock:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)


def run(
    argv: list[str], *, cwd: Path | None = None, env: dict | None = None, timeout: int = 1800
) -> subprocess.CompletedProcess:
    cp = subprocess.run(
        [str(a) for a in argv],
        cwd=str(cwd) if cwd else None,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        shell=False,
        timeout=timeout,
    )
    return cp


def run_checked(argv: list[str], **kw) -> subprocess.CompletedProcess:
    cp = run(argv, **kw)
    if cp.returncode != 0:
        raise RuntimeError(
            f"command failed ({cp.returncode}): {' '.join(map(str, argv))}\n{cp.stdout[-2000:]}\n{cp.stderr[-2000:]}"
        )
    return cp


def download(url: str, dest: Path) -> Path:
    if dest.is_file() and zipfile.is_zipfile(dest):
        log(f"download cached: {dest.name}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    log(f"downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "bench-env-builder/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    os.replace(tmp, dest)
    log(f"downloaded {dest.name} ({dest.stat().st_size // (1024 * 1024)} MiB)")
    return dest


def extract_zip_strip(zip_path: Path, dest: Path) -> Path:
    """Extract zip and move its single top-level directory to dest (idempotent)."""
    marker = dest / ".extract_complete"
    if marker.is_file():
        return dest
    if dest.exists():
        shutil.rmtree(dest, ignore_errors=True)
    tmp = dest.parent / f"{dest.name}_extracting"
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(tmp)
    entries = list(tmp.iterdir())
    inner = entries[0] if len(entries) == 1 and entries[0].is_dir() else tmp
    shutil.move(str(inner), str(dest))
    shutil.rmtree(tmp, ignore_errors=True)
    marker.write_text("ok\n", encoding="utf-8")
    return dest


class EnvBuilder:
    def __init__(self, root: Path, questions_path: Path):
        self.root = root.resolve()
        self.questions_path = questions_path.resolve()
        self.data = load_question_bank(self.questions_path)
        self.tasks = {t["id"]: t for t in self.data["tasks"]}
        self.venv_sympy = self.root / "venv_sympy"
        self.venv_pytest = self.root / "venv_pytest"
        self.venv_ce = self.root / "venv_ce"
        self.node_dir = self.root / "node20"
        self.jdk_dir = self.root / "jdk11"
        self.maven_dir = self.root / "maven"
        self.m2_repo = self.root / "m2"
        self.settings_xml = self.root / "settings.xml"
        self.templates_root = self.root / "templates"
        self.repos_root = self.root / "repos"
        self.tmp_root = self.root / "tmp"
        self.downloads = self.root / "downloads"
        for p in (self.templates_root, self.repos_root, self.tmp_root, self.m2_repo):
            p.mkdir(parents=True, exist_ok=True)

    # ── toolchains ────────────────────────────────────────────────────────
    def _uv_python(self, ver: str) -> str:
        run_checked(["uv", "python", "install", ver, "--no-bin", "--no-registry"])
        cp = run_checked(["uv", "python", "find", "--managed-python", ver])
        return cp.stdout.strip().splitlines()[-1].strip()

    def ensure_venvs(self) -> None:
        py39 = self._uv_python("3.9")
        py312 = self._uv_python("3.12")
        log(f"python3.9={py39} python3.12={py312}")
        specs = [
            (
                self.venv_sympy,
                py39,
                sorted(
                    {
                        pkg
                        for t in self.tasks.values()
                        if t["environment"]["runtime_family"] == "python3.9_sympy"
                        for pkg in t["environment"]["preinstalled_packages"]
                    }
                ),
            ),
            (
                self.venv_pytest,
                py39,
                sorted(
                    {
                        pkg
                        for t in self.tasks.values()
                        if t["environment"]["runtime_family"] == "python3.9_pytest"
                        for pkg in t["environment"]["preinstalled_packages"]
                    }
                    | {"importlib-metadata==1.7.0"}
                ),
            ),
            (self.venv_ce, py312, []),
        ]
        for venv_dir, base_py, pkgs in specs:
            py_exe = venv_dir / "Scripts" / "python.exe"
            if not py_exe.is_file():
                log(f"creating venv {venv_dir} from {base_py}")
                run_checked(["uv", "venv", "--python", base_py, str(venv_dir)], timeout=300)
            if pkgs:
                run_checked(["uv", "pip", "install", "--python", str(py_exe), *pkgs], timeout=900)
        log("venvs ready")

    def ensure_node(self) -> None:
        if (self.node_dir / "node.exe").is_file():
            log("node20 already present")
            return
        z = download(NODE_URL, self.downloads / f"node-{NODE_VERSION}-win-x64.zip")
        extract_zip_strip(z, self.node_dir)
        log(f"node20 ready: {run([str(self.node_dir / 'node.exe'), '--version']).stdout.strip()}")

    def ensure_java(self) -> None:
        if not (self.jdk_dir / "bin" / "java.exe").is_file():
            z = download(JDK11_URL, self.downloads / "jdk11-temurin.zip")
            extract_zip_strip(z, self.jdk_dir)
        if not (self.maven_dir / "bin" / "mvn.cmd").is_file():
            try:
                z = download(MAVEN_URL, self.downloads / f"apache-maven-{MAVEN_VERSION}-bin.zip")
            except Exception as exc:
                log(f"primary maven mirror failed ({exc}); trying archive.apache.org")
                z = download(MAVEN_FALLBACK_URL, self.downloads / f"apache-maven-{MAVEN_VERSION}-bin.zip")
            extract_zip_strip(z, self.maven_dir)
        self.settings_xml.write_text(
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<settings xmlns="http://maven.apache.org/SETTINGS/1.0.0"\n'
            '          xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"\n'
            '          xsi:schemaLocation="http://maven.apache.org/SETTINGS/1.0.0 https://maven.apache.org/xsd/settings-1.0.0.xsd">\n'
            "  <mirrors>\n"
            "    <mirror><id>central-bench</id><name>Central</name><url>https://repo.huaweicloud.com/repository/maven/</url><mirrorOf>*</mirrorOf></mirror>\n"
            "  </mirrors>\n"
            "</settings>\n",
            encoding="utf-8",
        )
        log("jdk11 + maven ready")

    # ── repo templates ────────────────────────────────────────────────────
    def _export_task(self, task: dict) -> Path:
        tid = task["id"]
        tdir = self.templates_root / tid
        marker = tdir / ".template_complete"
        if marker.is_file():
            return tdir
        url = task["setup"]["repo_url"]
        commit = task["setup"]["base_commit"]
        slug = url.removeprefix("https://github.com/")
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", slug) or not re.fullmatch("[0-9a-f]{40}", commit):
            raise ValueError("Expected a GitHub repository and pinned commit")
        archive = download(
            f"https://codeload.github.com/{slug}/zip/{commit}", self.downloads / f"{commit}.zip"
        )
        extract_zip_strip(archive, tdir)
        if task["environment"]["runtime_family"] == "python3.9_pytest":
            # setuptools_scm normally generates _pytest/_version.py at install time; clean git export lacks it.
            ver = "5.0.1" if task["id"] == "T09" else "6.3.0"
            vp = tdir / "src" / "_pytest" / "_version.py"
            vp.write_text(f'version = "{ver}"\n', encoding="utf-8")
        if task["environment"]["runtime_family"] == "node20_jest":
            env = os.environ.copy()
            env["PATH"] = str(self.node_dir) + os.pathsep + env.get("PATH", "")
            env["CI"] = ""
            log(f"{tid}: npm install with node20 (this may take minutes)")
            npm_cmd = self.node_dir / "npm.cmd"
            ci = run(
                [
                    "cmd.exe",
                    "/c",
                    str(npm_cmd),
                    "ci",
                    "--legacy-peer-deps",
                    "--ignore-scripts",
                    "--no-audit",
                    "--no-fund",
                    "--registry=https://registry.npmjs.org",
                ],
                cwd=tdir,
                env=env,
                timeout=2400,
            )
            if ci.returncode != 0:
                log(
                    f"{tid}: npm ci failed ({ci.returncode}), falling back to npm install: {ci.stderr[-500:]}"
                )
                run_checked(
                    [
                        "cmd.exe",
                        "/c",
                        str(npm_cmd),
                        "install",
                        "--legacy-peer-deps",
                        "--ignore-scripts",
                        "--no-audit",
                        "--no-fund",
                        "--registry=https://registry.npmjs.org",
                    ],
                    cwd=tdir,
                    env=env,
                    timeout=2400,
                )
        marker.write_text("ok\n", encoding="utf-8")
        log(f"template ready: {tid}")
        return tdir

    def ensure_templates(self, families: set[str] | None = None) -> None:
        repo_tasks = [t for t in self.tasks.values() if t["setup"]["type"] == "repo_template"]
        if families:
            repo_tasks = [t for t in repo_tasks if t["environment"]["runtime_family"] in families]
        # Keep each repository group serial, parallelize independent archives.
        by_url: dict[str, list[dict]] = {}
        for t in repo_tasks:
            by_url.setdefault(t["setup"]["repo_url"], []).append(t)
        with cf.ThreadPoolExecutor(max_workers=4) as ex:
            futs = []
            for url, ts in by_url.items():

                def do_group(tasks_group=ts):
                    for t in tasks_group:
                        self._export_task(t)

                futs.append(ex.submit(do_group))
            for f in futs:
                f.result()
        log("all requested templates exported")

    # ── runtime config ────────────────────────────────────────────────────
    def write_runtime_config(self) -> Path:
        mvn_cmd = (
            str(self.maven_dir / "bin" / "mvn.cmd")
            if os.name == "nt"
            else str(self.maven_dir / "bin" / "mvn")
        )
        cfg = {
            "python_executables": {
                "python3.12_cli": str(self.venv_ce / "Scripts" / "python.exe"),
                "python3.9_sympy": str(self.venv_sympy / "Scripts" / "python.exe"),
                "python3.9_pytest": str(self.venv_pytest / "Scripts" / "python.exe"),
                "python3.12_classeval": str(self.venv_ce / "Scripts" / "python.exe"),
            },
            "node_cmd": str(self.node_dir / "node.exe"),
            "maven_cmd": mvn_cmd,
            "m2_repo": str(self.m2_repo),
            "maven_settings_xml": str(self.settings_xml),
            "jdk_home": str(self.jdk_dir),
            "template_root": str(self.templates_root),
            "tmp_root": str(self.tmp_root),
        }
        path = self.root / "runtime_config.json"
        path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        return path

    def java_env(self) -> dict:
        env = os.environ.copy()
        env["JAVA_HOME"] = str(self.jdk_dir)
        env["PATH"] = os.pathsep.join(
            [str(self.jdk_dir / "bin"), str(self.maven_dir / "bin"), env.get("PATH", "")]
        )
        env.pop("MAVEN_OPTS", None)
        env.pop("MAVEN_ARGS", None)
        return env

    def warm_m2_for_task(self, task: dict) -> None:
        tid = task["id"]
        v = task["verification"]["verifier"]
        warm_dir = self.tmp_root / f"m2warm_{tid}"
        if warm_dir.exists():
            shutil.rmtree(warm_dir, ignore_errors=True)
        shutil.copytree(
            self.templates_root / tid,
            warm_dir,
            ignore=shutil.ignore_patterns(".git", "target"),
            copy_function=shutil.copy2,
        )
        tmp_p = warm_dir / ".bench-tmp"
        tmp_p.mkdir(exist_ok=True)
        apply_git_patch(warm_dir, task["verification"]["gold_patch"], tmp_p)
        apply_git_patch(warm_dir, task["verification"]["test_patch"], tmp_p)
        mvn_cmd = str(self.maven_dir / "bin" / "mvn.cmd")
        args = [
            a.replace("{maven_settings_xml}", str(self.settings_xml))
            .replace("{m2_repo}", str(self.m2_repo))
            .replace("{tmp_dir}", str(tmp_p))
            .replace("{verifier_dir}", str(warm_dir))
            for a in v["args"]
        ]
        args = [a for a in args if a != "-o"]
        full = ["cmd.exe", "/c", mvn_cmd] + args
        log(f"{tid}: warming m2 online via Maven test")
        env = self.java_env()
        cp = run(full, cwd=warm_dir, env=env, timeout=1800)
        log(f"{tid}: online maven rc={cp.returncode} tail={cp.stdout[-400:]!r}")
        shutil.rmtree(warm_dir, ignore_errors=True)

    def preflight_task(self, task: dict) -> dict:
        tid = task["id"]
        t0 = time.monotonic()
        res: dict = {"task_id": tid, "task_digest": task_digest(task)}
        try:
            # ClassEval and python/node tasks can use verify_task directly
            gold = verify_task(
                task,
                "",
                runtime_config=self.root / "runtime_config.json",
                template_root=str(self.templates_root),
                mode="gold",
            )
            res["gold_passed"] = bool(gold.get("passed"))
            if not res["gold_passed"]:
                res["gold_detail"] = {
                    k: gold.get(k) for k in ("error", "returncode", "stdout_tail", "stderr_tail") if k in gold
                }
            # Exercise the actual untouched setup, including inline files.
            cand = verify_task(
                task,
                "",
                runtime_config=self.root / "runtime_config.json",
                template_root=str(self.templates_root),
                mode="base",
            )
            res["base_passed"] = bool(cand.get("passed"))
            res["env_ready"] = bool(
                res["gold_passed"]
                and not res["base_passed"]
                and "returncode" in cand
                and not cand.get("timed_out")
            )
        except Exception as exc:
            res["env_ready"] = False
            res["error"] = f"{type(exc).__name__}: {exc}"
        res["elapsed_sec"] = round(time.monotonic() - t0, 1)
        log(
            f"preflight {tid}: env_ready={res['env_ready']} gold={res.get('gold_passed')} base={res.get('base_passed')} ({res['elapsed_sec']}s)"
        )
        return res

    def preflight_all(self, offline=False) -> dict:
        runtime_path = self.write_runtime_config()
        log(f"runtime_config written: {runtime_path}")
        previous = self.root / "preflight.json"
        preflight = json.loads(previous.read_text("utf8")) if previous.exists() else {}
        for tid in self.tasks:
            preflight.pop(tid, None)
        previous.write_text(json.dumps(preflight, indent=2), encoding="utf8")
        java_tasks = [
            t
            for t in self.tasks.values()
            if t["environment"]["runtime_family"] == "jdk11_maven"
            and (self.templates_root / t["id"] / ".template_complete").is_file()
        ]
        # Warm m2 sequentially (shared local repo) with online builds, then verify offline in parallel with others
        for t in [] if offline else java_tasks:
            try:
                self.warm_m2_for_task(t)
            except Exception as exc:
                log(f"m2 warm failed for {t['id']}: {exc}")

        to_check = [
            t
            for t in self.tasks.values()
            if t["setup"]["type"] == "inline_files"
            or (self.templates_root / t["id"] / ".template_complete").is_file()
        ]
        # Java offline checks must not race maven warm (already finished above) so parallel is fine.
        with cf.ThreadPoolExecutor(max_workers=4) as ex:
            futs = {ex.submit(self.preflight_task, t): t["id"] for t in to_check}
            for f in cf.as_completed(futs):
                tid = futs[f]
                preflight[tid] = f.result()
                (self.root / "preflight.json").write_text(json.dumps(preflight, indent=2), encoding="utf-8")

        # If any java gold failed due to offline missing plugin, warm again broader and retry once
        retry_java = [t for t in java_tasks if not preflight.get(t["id"], {}).get("env_ready")]
        for t in [] if offline else retry_java:
            log(f"retrying m2 warm broader for {t['id']}")
            warm_dir = self.tmp_root / f"m2warm2_{t['id']}"
            if warm_dir.exists():
                shutil.rmtree(warm_dir, ignore_errors=True)
            shutil.copytree(
                self.templates_root / t["id"], warm_dir, ignore=shutil.ignore_patterns(".git", "target")
            )
            mvn_cmd = str(self.maven_dir / "bin" / "mvn.cmd")
            run(
                [
                    "cmd.exe",
                    "/c",
                    mvn_cmd,
                    "-B",
                    "-s",
                    str(self.settings_xml),
                    f"-Dmaven.repo.local={self.m2_repo}",
                    "-Djava.version=8",
                    "test-compile",
                ],
                cwd=warm_dir,
                env=self.java_env(),
                timeout=1800,
            )
            run(
                [
                    "cmd.exe",
                    "/c",
                    mvn_cmd,
                    "-B",
                    "-s",
                    str(self.settings_xml),
                    f"-Dmaven.repo.local={self.m2_repo}",
                    "-Djava.version=8",
                    "surefire:test",
                    "-DfailIfNoTests=false",
                ],
                cwd=warm_dir,
                env=self.java_env(),
                timeout=1800,
            )
            shutil.rmtree(warm_dir, ignore_errors=True)
            preflight[t["id"]] = self.preflight_task(t)
            (self.root / "preflight.json").write_text(json.dumps(preflight, indent=2), encoding="utf-8")

        ready = sorted(tid for tid, r in preflight.items() if r.get("env_ready"))
        log(f"env_ready tasks ({len(ready)}): {ready}")
        (self.root / "preflight.json").write_text(json.dumps(preflight, indent=2), encoding="utf-8")
        return preflight


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--offline",
        action="store_true",
        help="Only rerun gold and untouched checks against installed dependencies",
    )
    ap.add_argument(
        "--families", default=None, help="Comma separated runtime families to build templates for"
    )
    args = parse_settings(ap)
    with clean_batch(args.env_root):
        return prepare(args, args.env_root)


def prepare(args, root):
    for key, folder in {
        "TEMP": "tmp",
        "TMP": "tmp",
        "UV_PYTHON_INSTALL_DIR": "python",
        "UV_CACHE_DIR": "uv-cache",
        "npm_config_cache": "npm-cache",
    }.items():
        os.environ[key] = str(root / folder)
    os.environ["UV_SYSTEM_CERTS"] = "true"
    b = EnvBuilder(root, Path(args.questions))
    b.write_runtime_config()
    families = set(args.families.split(",")) if args.families else None

    if families:
        if families - b.data["runtime_environments"].keys():
            raise ValueError("Unknown runtime family")
        b.tasks = {k: t for k, t in b.tasks.items() if t["environment"]["runtime_family"] in families}
    errors = []

    def step(name, fn):
        try:
            fn()
        except Exception as exc:
            log(f"STEP FAILED {name}: {exc}")
            errors.append((name, str(exc)))

    # Chain each toolchain directly into its own template group so a slow download never blocks unrelated groups.
    def py_pipeline():
        step("venvs", b.ensure_venvs)
        step("py_templates", lambda: b.ensure_templates({"python3.9_sympy", "python3.9_pytest"}))

    def java_pipeline():
        step("java", b.ensure_java)
        step("java_templates", lambda: b.ensure_templates({"jdk11_maven"}))

    def js_pipeline():
        step("node", b.ensure_node)
        step("js_templates", lambda: b.ensure_templates({"node20_jest"}))

    with cf.ThreadPoolExecutor(max_workers=3) as ex:
        futs = [
            ex.submit(fn)
            for rf, fn in [
                ("python", py_pipeline),
                ("jdk11_maven", java_pipeline),
                ("node20_jest", js_pipeline),
            ]
            if not args.offline and (not families or any(x.startswith(rf) for x in families))
        ]
        for f in futs:
            f.result()

    b.write_runtime_config()
    preflight = b.preflight_all(offline=args.offline)
    for tid, task in b.tasks.items():
        entry = preflight.get(tid, {})
        if not entry.get("env_ready") and not expected_reference_failure(
            task, entry, args.settings.allowed_skips
        ):
            errors.append((tid, "Missing prerequisite or failed gold/base verification"))
    if errors:
        log(f"Preparation errors: {errors}")
    (b.root / "env_build_errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
