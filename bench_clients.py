"""Native client adapters. Only the relay can read the upstream URL and key."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from bench_config import Target
from bench_evidence import save_json
from reset_env import clean_env
from windows_job import job_process

LOCAL_KEY = "middle-local"


def build_agent_env(task: dict, runtime_cfg: dict, base_env: dict | None = None) -> dict[str, str]:
    """Build isolated subprocess environment with runtime-specific PATH/JAVA_HOME."""
    env = dict(base_env if base_env is not None else os.environ)
    for bad in ("PYTHONHOME", "NODE_OPTIONS", "INSTALL_PACKAGE", "TEST_STANDALONE"):
        env.pop(bad, None)
    env["CI"] = ""
    env["TZ"] = "UTC"
    path_prepend: list[str] = []

    rf = (task.get("environment") or {}).get("runtime_family", "")
    if rf.startswith("python"):
        exe = runtime_cfg.get("python_executables", {}).get(rf)
        if exe:
            path_prepend.append(str(Path(exe).parent))
        env["PYTHONNOUSERSITE"] = "1"
        vc_env = (task.get("visible_check") or {}).get("env") or {}
        if vc_env.get("PYTHONPATH"):
            env["PYTHONPATH"] = str(vc_env["PYTHONPATH"])
    elif rf == "node20_jest":
        node_cmd = runtime_cfg.get("node_cmd")
        if node_cmd:
            path_prepend.append(str(Path(node_cmd).parent))
    elif rf == "jdk11_maven":
        jdk = runtime_cfg.get("jdk_home")
        mvn = runtime_cfg.get("maven_cmd")
        if jdk:
            env["JAVA_HOME"] = str(jdk)
            path_prepend.append(str(Path(jdk) / "bin"))
        if mvn:
            mvn_path = Path(mvn)
            path_prepend.append(str(mvn_path.parent))
            # Provide the same offline repository for visible Maven commands.
            args = ["-o"]
            if runtime_cfg.get("maven_settings_xml"):
                args += ["-s", str(runtime_cfg["maven_settings_xml"])]
            if runtime_cfg.get("m2_repo"):
                args += [f"-Dmaven.repo.local={runtime_cfg['m2_repo']}"]
            env["MAVEN_ARGS"] = subprocess.list2cmdline(args)
        env.pop("MAVEN_OPTS", None)

    env["PATH"] = os.pathsep.join(path_prepend + [env.get("PATH", "")])
    return env


def run_subprocess_bounded(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict,
    stdin_text: str | None,
    timeout_s: float,
    out_path: Path,
    err_path: Path,
) -> dict:
    t0 = time.monotonic()
    with out_path.open("wb") as out, err_path.open("wb") as err:
        with job_process(
            cmd,
            cwd=cwd,
            env=env,
            stdin=subprocess.PIPE if stdin_text else subprocess.DEVNULL,
            stdout=out,
            stderr=err,
        ) as proc:
            try:
                proc.communicate(input=stdin_text.encode("utf-8") if stdin_text else None, timeout=timeout_s)
                timed_out = False
            except subprocess.TimeoutExpired:
                timed_out = True
    return {
        "returncode": -9 if timed_out else proc.returncode,
        "timed_out": timed_out,
        "wall_time_sec": round(time.monotonic() - t0, 3),
        "command": cmd,
    }


@dataclass(frozen=True)
class Model:
    alias: str
    url: str
    context: int
    thinking: bool
    effort: str
    reasoning: str

    @classmethod
    def for_target(cls, target, middle, provider):
        thinking = target.thinking
        if thinking is None:
            thinking = "thinking" in provider.get("capabilities", [])
        effort = target.thinking_effort or provider.get("thinking_effort", "medium")
        return cls(
            middle.model_alias,
            middle.base_url,
            target.max_context_size or int(provider.get("max_context_size") or 128000),
            thinking,
            effort if thinking else "off",
            target.reasoning_key or provider.get("reasoning_key", "reasoning_content"),
        )


@dataclass(frozen=True)
class Kimix:
    target: Target

    def command(self, workspace, home, session=None):
        return [
            str(self.target.executable),
            "-m",
            "kimix",
            "--non-interactive",
            *self.target.args,
            f"--config={home / 'client_config.json'}",
        ]

    def config(self, model: Model):
        return {
            "type": "openai_legacy",
            "url": model.url,
            "model": model.alias,
            "api_key": LOCAL_KEY,
            "max_context_size": model.context,
            "reasoning_key": model.reasoning,
            "thinking_effort": model.effort,
            "capabilities": ["thinking"] if model.thinking else [],
        }

    def prepare(self, workspace, home, env, dest, result):
        # The editable install resolves Kimix. Keep PYTHONPATH for the task.
        tools = Path(env["KIMI_SHARE_DIR"]) / "bin"
        tools.mkdir()
        for binary in self.target.tools:
            configured = self.target.tools_dir / binary
            executable = configured if configured.is_file() else shutil.which(binary)
            if executable:
                shutil.copyfile(executable, tools / binary)
        prompt = home / "prompt.txt"
        return self.command(workspace, home), f"{prompt.as_posix()}\n/store:bench\n/exit\n"

    def native_dir(self, workspace, home):
        return workspace / ".kimix_cache"

    def check_toolchains(self, items, runtime, args):
        # Kimix inherits the isolated process PATH directly.
        return None


@dataclass(frozen=True)
class Nouphi:
    target: Target

    def _base_command(self, workspace, home):
        return [
            str(self.target.executable),
            "--config",
            str(home / "client_config.json"),
            "--workspace",
            str(workspace),
            "--data-dir",
            str(home / "data"),
        ]

    def command(self, workspace, home, session="<session>"):
        return [
            *self._base_command(workspace, home),
            *self.target.args,
            "--session",
            session,
            "--remaining-seconds",
            str(self.target.timeout),
            "--input",
            str(home / "prompt.txt"),
        ]

    def config(self, model: Model):
        return {
            "version": 1,
            "defaultModel": model.alias,
            "models": {
                model.alias: {
                    "provider": "openai_legacy",
                    "endpoint": model.url,
                    "model": model.alias,
                    "keyEnvironment": "BENCH_LOCAL_KEY",
                    "maxContextTokens": model.context,
                    "thinking": model.thinking,
                    "thinkingEffort": model.effort,
                    "reasoningKey": model.reasoning,
                    "headerEnvironments": {"X-Kimix-Session": "BENCH_SESSION"},
                }
            },
        }

    def prepare(self, workspace, home, env, dest, result):
        session = self.open_session(workspace, home, env, dest)
        result["nouphi_session_id"] = session
        return self.command(workspace, home, session), None

    def native_dir(self, workspace, home):
        return home / "data"

    def open_session(self, workspace, home, env, dest):
        # --yes alone only permits a subset of tools. Request the supported per-session
        # approval mode via Dev Wire, then attach the ordinary headless prompt CLI.
        cmd = self._base_command(workspace, home) + ["protocol", "wire"]
        messages = [("initialize", {"version": 1}), ("session/new", {"autoApprove": True})]
        payload = "".join(
            json.dumps(dict(jsonrpc="2.0", id=i, method=method, params=params)) + "\n"
            for i, (method, params) in enumerate(messages, 1)
        )
        output = dest / "session_open.jsonl"
        result = run_subprocess_bounded(
            cmd,
            cwd=workspace,
            env=env,
            stdin_text=payload,
            timeout_s=self.target.session_timeout,
            out_path=output,
            err_path=dest / "session_open_stderr.log",
        )
        if result["returncode"]:
            raise RuntimeError("Nouphi Dev Wire failed to start")
        response = next(
            json.loads(line)
            for line in output.read_text("utf-8-sig").splitlines()
            if json.loads(line).get("id") == 2
        )
        if not response.get("result", {}).get("autoApprove"):
            raise RuntimeError("Nouphi did not open a headless session")
        return response["result"]["id"]

    def runtime_probe(self, family, runtime, root):
        """Compare the configured executable to the CLI's Bash before any model traffic."""
        cwd = root / "work"
        cwd.mkdir(parents=True)
        (root / ".git").mkdir()
        env = build_agent_env({"environment": {"runtime_family": family}}, runtime, clean_env(root / "home"))
        env["GIT_CEILING_DIRECTORIES"] = root.resolve().as_posix()
        if family == "jdk11_maven":
            executable, name, flag = Path(runtime["jdk_home"]) / "bin/java.exe", "java", "-version"
        elif family == "node20_jest":
            executable, name, flag = Path(runtime["node_cmd"]), "node", "--version"
        else:
            executable = Path(runtime["python_executables"][family])
            name, flag = "python", "--version"
        script = f'{name} {flag} 2>&1 && cygpath -am "$(command -v {name})"'
        if name == "java":
            script += ' && cygpath -am "$(command -v mvn)"'
        args = [
            str(self.target.executable),
            "--workspace",
            str(cwd),
            "--data-dir",
            str(root / "data"),
            "--json",
            "--approve-tool",
            "tool",
            "bash",
            json.dumps({"cmd": script}),
        ]
        version = re.compile(r"\b[0-9]+\.[0-9]+\.[0-9]+(?:\.[0-9]+)?")
        direct, bash = root / "direct", root / "bash"
        for cmd, path in (([str(executable), flag], direct), (args, bash)):
            result = run_subprocess_bounded(
                cmd,
                cwd=cwd,
                env=env,
                stdin_text=None,
                timeout_s=self.target.probe_timeout,
                out_path=path,
                err_path=path.with_suffix(".err"),
            )
            if result["returncode"]:
                raise RuntimeError(f"Nouphi toolchain probe failed for {family} ({path.name})")
        reference = direct.read_text("utf-8") + direct.with_suffix(".err").read_text("utf-8")
        events = [
            json.loads(line) for line in bash.read_text("utf-8-sig").splitlines() if line.startswith("{")
        ]
        output = next((e["data"]["output"] for e in events if e.get("kind") == "tool_result"), "")
        expected = version.search(reference.lstrip("v"))
        observed = version.search(output.lstrip("v"))
        paths = {
            Path(line.strip()).with_suffix("").as_posix().casefold()
            for line in output.splitlines()
            if re.match("^[a-zA-Z]:/", line)
        }
        targets = [executable] + ([Path(runtime["maven_cmd"])] if name == "java" else [])
        resolved = all(target.with_suffix("").as_posix().casefold() in paths for target in targets)
        return dict(
            runtime_family=family,
            expected_version=expected and expected[0],
            bash_version=observed and observed[0],
            match=bool(expected and observed and expected[0] == observed[0] and resolved),
        )

    def check_toolchains(self, items, runtime, args):
        families = sorted(
            {i["runtime_family"] for i in items if i["agent"] == self.target.name and i["runnable_env"]}
        )
        probes = []
        for index, family in enumerate(families):
            probe = self.runtime_probe(
                family, runtime, args.env_root / "tmp" / f"runtime-{self.target.name}-{index}"
            )
            probes.append(probe)
            save_json(args.out / f"{self.target.name}_toolchains.json", probes)
            if not probe["match"]:
                raise RuntimeError(f"Nouphi Bash toolchain mismatch before model traffic: {probe}")


ADAPTERS = {"kimix": Kimix, "nouphi": Nouphi}


def make_client(target: Target) -> Kimix | Nouphi:
    return ADAPTERS[target.adapter](target)


def archive_native(source, dest):
    saved = []
    if source.exists():
        for path in source.rglob("*"):
            if path.is_file() and path.suffix in (".jsonl", ".json", ".log") and path.resolve() == path:
                rel = path.relative_to(source)
                target = dest / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
                saved.append(rel.as_posix())
    return saved
