"""Native client adapters. Only the relay can read the upstream URL and key."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from bench_config import Target
from bench_evidence import NATIVE_LOGS, save_json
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


def _default_native_missing(native_root):
    """Kimix/Nouphi native evidence: wire/context/history jsonl must be non-empty."""
    files = {p.name for p in Path(native_root).rglob("*") if p.is_file() and p.stat().st_size > 0}
    return sorted(NATIVE_LOGS - files)


def _read_client_config(home):
    return json.loads((Path(home) / "client_config.json").read_text(encoding="utf-8"))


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
            "subagent": False,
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

    def finalize(self, workspace, home, env, dest, result):
        return None

    def check_native(self, native_root, result):
        return _default_native_missing(native_root)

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

    def finalize(self, workspace, home, env, dest, result):
        return None

    def check_native(self, native_root, result):
        return _default_native_missing(native_root)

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


@dataclass(frozen=True)
class Opencode:
    """anomalyco/opencode v2 CLI: JSONL stdout, pinned `ses_` session, SQLite + export evidence."""

    target: Target
    archive_suffixes = (".jsonl", ".json", ".log", ".db", ".db-wal", ".db-shm")

    def config(self, model: Model):
        return {
            "type": "openai_legacy",
            "url": model.url,
            "base_url": model.url,
            "model": model.alias,
            "api_key": LOCAL_KEY,
            "max_context_size": model.context,
            "thinking": model.thinking,
            "thinking_effort": model.effort,
            "reasoning_key": model.reasoning,
            "kind": "opencode",
        }

    def command(self, workspace, home, session=None):
        session = session or "ses_<session>"
        effort = self.target.thinking_effort or "max"
        return [
            str(self.target.executable),
            "run",
            "--standalone",
            "--auto",
            "--format",
            "json",
            "--model",
            f"bench/<model>#{effort}",
            "--session",
            session,
            "--title",
            "bench",
        ]

    def prepare(self, workspace, home, env, dest, result):
        cfg = _read_client_config(home)
        alias = cfg["model"]
        thinking = bool(cfg.get("thinking", True))
        effort = cfg.get("thinking_effort") or "max"
        context = int(cfg.get("max_context_size") or 1000000)
        session = "ses_" + uuid.uuid4().hex[:24]
        result["opencode_session_id"] = session
        config_dir = Path(env["XDG_CONFIG_HOME"]) / "opencode"
        config_dir.mkdir(parents=True, exist_ok=True)
        reasoning_caps = (
            {"supported": True, "effort": ["low", "high", "max"]}
            if thinking
            else {"supported": False}
        )
        config = {
            "$schema": "https://opencode.ai/v2/config.json",
            "model": f"bench/{alias}",
            "default_agent": "build",
            "update": "disable",
            "share": "disabled",
            "snapshots": False,
            "automations": False,
            "policies": [
                {"effect": "deny", "action": "provider.use", "resource": "*"},
                {"effect": "allow", "action": "provider.use", "resource": "bench"},
            ],
            "permissions": [
                {"action": "subagent", "resource": "*", "effect": "deny"},
                {"action": "task", "resource": "*", "effect": "deny"},
                {"action": "opencode_session_create", "resource": "*", "effect": "deny"},
                {"action": "opencode_session_prompt", "resource": "*", "effect": "deny"},
                {"action": "execute", "resource": "*", "effect": "deny"},
                {"action": "automation", "resource": "*", "effect": "deny"},
                {"action": "question", "resource": "*", "effect": "deny"},
                {"action": "websearch", "resource": "*", "effect": "deny"},
            ],
            "agents": {"general": {"disabled": True}, "explore": {"disabled": True}},
            "experimental": {"full_codemode": False},
            "providers": {
                "bench": {
                    "name": "Middle Bench",
                    "package": "@opencode/ai/providers/openai-compatible",
                    "settings": {"baseURL": cfg["url"], "apiKey": LOCAL_KEY},
                    "models": {
                        alias: {
                            "name": alias,
                            "modelID": alias,
                            "limit": {"context": context, "output": 65536},
                            "capabilities": {
                                "tools": True,
                                "input": ["text"],
                                "output": ["text"],
                                "reasoning": reasoning_caps,
                            },
                        }
                    },
                }
            },
        }
        save_json(config_dir / "opencode.json", config)
        env.update(
            OPENCODE_CONFIG_PROJECT_DISABLE="1",
            OPENCODE_DISABLE_MODELS_FETCH="1",
            OPENCODE_DISABLE_CLAUDE_CODE="1",
            OPENCODE_DISABLE_AUTOUPDATE="1",
            OPENCODE_DISABLE_CHANNEL_DB="1",
        )
        selector = f"bench/{alias}#{effort}" if thinking else f"bench/{alias}"
        cmd = [
            str(self.target.executable),
            "run",
            "--standalone",
            "--auto",
            "--format",
            "json",
            "--model",
            selector,
            "--session",
            session,
            "--title",
            "bench",
        ]
        prompt = (Path(home) / "prompt.txt").read_text(encoding="utf-8")
        return cmd, prompt

    def finalize(self, workspace, home, env, dest, result):
        evidence_dir = Path(home) / "native_evidence"
        evidence_dir.mkdir(parents=True, exist_ok=True)
        session = result.get("opencode_session_id")
        if session:
            export = evidence_dir / "session.json"
            cmd = [str(self.target.executable), "session", "export", "--standalone", session]
            try:
                run_subprocess_bounded(
                    cmd,
                    cwd=Path(workspace),
                    env=dict(env),
                    stdin_text=None,
                    timeout_s=120,
                    out_path=export,
                    err_path=dest / "session_export_stderr.log",
                )
            except Exception:
                pass
        stdout = Path(dest) / "agent_stdout.log"
        if stdout.is_file():
            shutil.copyfile(stdout, evidence_dir / "stdout.jsonl")

    def native_dir(self, workspace, home):
        return Path(home)

    def check_native(self, native_root, result):
        names = {p.name for p in Path(native_root).rglob("*") if p.is_file() and p.stat().st_size > 0}
        return [name for name in ("session.json", "stdout.jsonl", "opencode.log") if name not in names]

    def check_toolchains(self, items, runtime, args):
        return None


@dataclass(frozen=True)
class OhMyPi:
    """can1357/oh-my-pi (omp): JSONL stdout, pinned UUID via x-session-id, session JSONL."""

    target: Target

    def config(self, model: Model):
        return {
            "type": "openai_legacy",
            "url": model.url,
            "base_url": model.url,
            "model": model.alias,
            "api_key": LOCAL_KEY,
            "max_context_size": model.context,
            "thinking": model.thinking,
            "thinking_effort": model.effort,
            "reasoning_key": model.reasoning,
            "kind": "omp",
        }

    def command(self, workspace, home, session=None):
        session = session or "<session-uuid>"
        return [
            str(self.target.executable),
            "--print",
            "--mode",
            "json",
            "--cwd",
            str(workspace),
            "--model",
            "ompbench/<model>",
            "--thinking",
            "max",
            "--auto-approve",
            "--no-tools",
            "--tools",
            "read,edit,write,bash,grep,glob",
            "--no-lsp",
            "--no-extensions",
            "--no-skills",
            "--no-rules",
            "--no-context-files",
            "--offline",
            "--no-title",
            "--session-id",
            session,
        ]

    def prepare(self, workspace, home, env, dest, result):
        cfg = _read_client_config(home)
        alias = cfg["model"]
        thinking = bool(cfg.get("thinking", True))
        effort = cfg.get("thinking_effort") or "max"
        context = int(cfg.get("max_context_size") or 1000000)
        session = str(uuid.uuid4())
        result["omp_session_id"] = session
        agent_dir = Path(home) / ".omp" / "agent"
        agent_dir.mkdir(parents=True, exist_ok=True)
        thinking_block = (
            "        thinking:\n"
            "          mode: effort\n"
            "          efforts: [low, high, max]\n"
            f"          defaultLevel: {effort}\n"
            if thinking
            else ""
        )
        models_yml = (
            "providers:\n"
            "  ompbench:\n"
            f'    baseUrl: "{cfg["url"]}"\n'
            f"    apiKey: {LOCAL_KEY}\n"
            "    api: openai-completions\n"
            "    compat:\n"
            "      supportsStore: false\n"
            "      supportsReasoningEffort: true\n"
            "      thinkingFormat: openai\n"
            "      reasoningDisableMode: none-effort\n"
            "      sessionHeader: x-session-id\n"
            "    models:\n"
            f"      - id: {alias}\n"
            f"        name: {alias}\n"
            "        api: openai-completions\n"
            f"        reasoning: {'true' if thinking else 'false'}\n"
            f"{thinking_block}"
            "        input: [text]\n"
            f"        contextWindow: {context}\n"
            "        maxTokens: 65536\n"
            "        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }\n"
        )
        (agent_dir / "models.yml").write_text(models_yml, encoding="utf-8", newline="\n")
        selector = f"ompbench/{alias}"
        config_yml = (
            "startup:\n"
            "  checkUpdate: false\n"
            "  quiet: true\n"
            "  showSplash: false\n"
            f"defaultThinkingLevel: {effort if thinking else 'off'}\n"
            "enabledModels:\n"
            f"  - {selector}\n"
            "modelRoles:\n"
            f"  default: {selector}\n"
            f"  smol: {selector}\n"
            f"  slow: {selector}\n"
            f"  vision: {selector}\n"
            f"  plan: {selector}\n"
            f"  commit: {selector}\n"
            f"  tiny: {selector}\n"
            f"  memory: {selector}\n"
            f"  task: {selector}\n"
            f"  advisor: {selector}\n"
            f"  widget: {selector}\n"
            f"  judge: {selector}\n"
            "autolearn:\n"
            "  enabled: false\n"
            "memory:\n"
            "  backend: off\n"
            "telemetry:\n"
            "  otlpExportEnabled: false\n"
            "update:\n"
            "  auto: false\n"
            "marketplace:\n"
            "  autoUpdate: off\n"
            "usage:\n"
            "  refreshInterval: off\n"
        )
        (agent_dir / "config.yml").write_text(config_yml, encoding="utf-8", newline="\n")
        env["OMP_DAEMON_IDLE_GRACE_MS"] = "1"
        cmd = [
            str(self.target.executable),
            "--print",
            "--mode",
            "json",
            "--cwd",
            str(workspace),
            "--model",
            selector,
            "--auto-approve",
            "--no-tools",
            "--tools",
            "read,edit,write,bash,grep,glob",
            "--no-lsp",
            "--no-extensions",
            "--no-skills",
            "--no-rules",
            "--no-context-files",
            "--offline",
            "--no-title",
            "--session-id",
            session,
        ]
        if thinking:
            cmd[cmd.index("--model") : cmd.index("--model")] = ["--thinking", effort]
        prompt = (Path(home) / "prompt.txt").read_text(encoding="utf-8")
        return cmd, prompt

    def finalize(self, workspace, home, env, dest, result):
        return None

    def native_dir(self, workspace, home):
        return Path(home) / ".omp"

    def check_native(self, native_root, result):
        session = result.get("omp_session_id") or ""
        found = any(
            p.is_file()
            and p.stat().st_size > 0
            and p.name.endswith(f"_{session}.jsonl")
            for p in Path(native_root).rglob("*")
        )
        return [] if found else [f"session_{session}.jsonl"]

    def check_toolchains(self, items, runtime, args):
        return None


@dataclass(frozen=True)
class DeepSeekHarness:
    """deepseek-ai/deepseek-harness headless profile run from source via tsx."""

    target: Target

    def config(self, model: Model):
        return {
            "type": "openai_legacy",
            "url": model.url,
            "base_url": model.url,
            "model": model.alias,
            "api_key": LOCAL_KEY,
            "max_context_size": model.context,
            "thinking": model.thinking,
            "thinking_effort": model.effort,
            "reasoning_key": model.reasoning,
            "kind": "deepseek-harness",
        }

    def _node(self):
        return shutil.which("node") or "node"

    def command(self, workspace, home):
        repo = Path(self.target.repo)
        tsx = (repo / "node_modules" / "tsx" / "dist" / "esm" / "index.mjs").as_uri()
        return [
            self._node(),
            "--import",
            tsx,
            str(repo / "apps" / "cli" / "src" / "bin.ts"),
            "--profile",
            "headless",
            "--permission-mode",
            "danger-full-access",
            "--approval-policy",
            "never",
            "-",
        ]

    def prepare(self, workspace, home, env, dest, result):
        cfg = _read_client_config(home)
        alias = cfg["model"]
        thinking = bool(cfg.get("thinking", True))
        effort = cfg.get("thinking_effort") or "max"
        context = int(cfg.get("max_context_size") or 1000000)
        dsh_home = Path(home) / ".dsh"
        profile = dsh_home / "profiles" / "headless"
        profile.mkdir(parents=True, exist_ok=True)
        save_json(
            profile / "package.json",
            {
                "name": "dsh-profile-headless",
                "private": True,
                "dependencies": {},
                "dsh": {
                    "profile": {
                        "bundles": ["@deepseek-ai/dsh-base", "@deepseek-ai/dsh-headless"]
                    }
                },
            },
        )
        (profile / "cordis.yml").write_text("[]\n", encoding="utf-8", newline="\n")
        (profile / "pnpm-workspace.yaml").write_text(
            "packages:\n  - .\n\nnodeLinker: hoisted\nautoInstallPeers: false\n",
            encoding="utf-8",
            newline="\n",
        )
        reasoning_effort = effort if thinking else "off"
        patch = f"""# Native tool registry: expose individual tools instead of run_code.
- id: tool-registry-ptc
  disabled: true
- id: tool-registry-native
  disabled: false

- id: llm-pi-ai
  config:
    providers:
      middle:
        displayName: Middle Bench
        apiKeyEnv: BENCH_LOCAL_KEY
        api: openai-completions
        headers:
          x-session-id: !!js process.env.BENCH_SESSION
        baseURL: "{cfg['url']}"
        reasoning: {reasoning_effort}
        compat:
          supportsReasoningEffort: true
          supportsDeveloperRole: false
          supportsStore: false
          supportsUsageInStreaming: true
          thinkingFormat: deepseek
          maxTokensField: max_tokens
        models:
          - id: {alias}
            contextWindow: {context}
            maxTokens: 128000
            reasoningEfforts:
              off:
              low: low
              medium: medium
              high: high
              max: max

- id: agent-default-model
  config:
    provider: middle
    model: {alias}
    reasoningEffort: {reasoning_effort}

- id: llm-deepseek
  disabled: true
- id: llm-deepseek-account
  disabled: true
- id: session-title-llm
  disabled: true
- id: tool-subagent
  disabled: true
- id: tool-subagent-fork
  disabled: true
- id: tool-subagent-control
  disabled: true
- id: subagent-spawn-in-process
  disabled: true
- id: subagent-fork-in-process
  disabled: true
- id: agent-team
  disabled: true
- id: tool-agent-team
  disabled: true
- id: subagent
  disabled: true
- id: session-persistence-jsonl
  config:
    root: !!js dshHomePath('sessions')
    compression: none
"""
        (profile / "cordis.patch.yml").write_text(patch, encoding="utf-8", newline="\n")
        env["TSX_TSCONFIG_PATH"] = str(Path(self.target.repo) / "tsconfig.json")
        env["DSH_HOME"] = str(dsh_home)
        prompt = (Path(home) / "prompt.txt").read_text(encoding="utf-8")
        return self.command(workspace, home), prompt

    def finalize(self, workspace, home, env, dest, result):
        return None

    def native_dir(self, workspace, home):
        return Path(home) / ".dsh"

    def check_native(self, native_root, result):
        found = any(
            p.is_file()
            and p.stat().st_size > 0
            and p.name.startswith("session")
            and p.suffix == ".jsonl"
            for p in (Path(native_root) / "sessions").rglob("*")
        ) if (Path(native_root) / "sessions").is_dir() else False
        return [] if found else ["session.v4.jsonl"]

    def check_toolchains(self, items, runtime, args):
        return None


@dataclass(frozen=True)
class Hermes:
    """Hermes Agent CN runtime: isolated HERMES_HOME config, x-session-id, SQLite + export."""

    target: Target
    archive_suffixes = (".jsonl", ".json", ".log", ".db", ".db-wal", ".db-shm")

    def config(self, model: Model):
        return {
            "type": "openai_legacy",
            "url": model.url,
            "base_url": model.url,
            "model": model.alias,
            "api_key": LOCAL_KEY,
            "max_context_size": model.context,
            "thinking": model.thinking,
            "thinking_effort": model.effort,
            "reasoning_key": model.reasoning,
            "kind": "hermes",
        }

    def command(self, workspace, home):
        return [
            str(self.target.executable),
            "chat",
            "--query-file",
            str(Path(home) / "prompt.txt"),
            "--oneshot",
            "-Q",
            "-m",
            "<model>",
            "--provider",
            "middle",
            "--yolo",
            "--ignore-rules",
            "--source",
            "tool",
            "-t",
            "terminal,file,web,todo",
        ]

    def prepare(self, workspace, home, env, dest, result):
        cfg = _read_client_config(home)
        alias = cfg["model"]
        thinking = bool(cfg.get("thinking", True))
        effort = cfg.get("thinking_effort") or "max"
        context = int(cfg.get("max_context_size") or 1000000)
        hermes_home = Path(home) / ".hermes"
        hermes_home.mkdir(parents=True, exist_ok=True)
        env["HERMES_HOME"] = str(hermes_home)
        config = f"""_config_version: 53

model:
  default: {alias}
  provider: middle
  context_length: {context}

providers:
  middle:
    base_url: "{cfg['url']}"
    api_key: {LOCAL_KEY}
    api_mode: chat_completions
    context_length: {context}
    session_affinity_header: x-session-id

agent:
  reasoning_effort: {effort if thinking else 'none'}
  max_turns: 60
  disabled_toolsets:
    - delegation
    - clarify
    - kanban
    - memory
    - session_search
    - cronjob
    - browser
    - vision
    - image_gen
    - video
    - video_gen
    - computer_use
    - tts
    - x_search
    - bot_room
    - connections
    - project
    - desktop_ui
    - context_engine
    - code_execution
    - skills

memory:
  memory_enabled: false
  user_profile_enabled: false

skills:
  project_discovery: false

auxiliary:
  title_generation:
    enabled: false
    model_upgrade_enabled: false
  background_review:
    enabled: false

gateway:
  unmanaged_idle_exit_seconds: 5

updates:
  check: false

security:
  allow_lazy_installs: false

plugins:
  auto_update_check_hours: 0

telemetry:
  shared_metrics:
    enabled: false
    send: false
    offer_version: 2
"""
        (hermes_home / "config.yaml").write_text(config, encoding="utf-8", newline="\n")
        cmd = [
            str(self.target.executable),
            "chat",
            "--query-file",
            str(Path(home) / "prompt.txt"),
            "--oneshot",
            "-Q",
            "-m",
            alias,
            "--provider",
            "middle",
            "--yolo",
            "--ignore-rules",
            "--source",
            "tool",
            "-t",
            "terminal,file,web,todo",
        ]
        return cmd, None

    def finalize(self, workspace, home, env, dest, result):
        hermes_home = Path(env.get("HERMES_HOME") or (Path(home) / ".hermes"))
        if not (hermes_home / "state.db").is_file():
            return
        evidence_dir = hermes_home / "native_evidence"
        evidence_dir.mkdir(parents=True, exist_ok=True)
        out = evidence_dir / "session.jsonl"
        cmd = [
            str(self.target.executable),
            "sessions",
            "export",
            "--format",
            "jsonl",
            "--yes",
            str(out),
        ]
        try:
            run_subprocess_bounded(
                cmd,
                cwd=Path(workspace),
                env=dict(env),
                stdin_text=None,
                timeout_s=120,
                out_path=dest / "sessions_export_stdout.log",
                err_path=dest / "sessions_export_stderr.log",
            )
        except Exception:
            pass

    def native_dir(self, workspace, home):
        return Path(home) / ".hermes"

    def check_native(self, native_root, result):
        names = {p.name for p in Path(native_root).rglob("*") if p.is_file() and p.stat().st_size > 0}
        if "session.jsonl" not in names:
            return ["session.jsonl"]
        if "agent.log" not in names:
            return ["agent.log"]
        return []

    def check_toolchains(self, items, runtime, args):
        return None


ADAPTERS = {
    "kimix": Kimix,
    "nouphi": Nouphi,
    "opencode": Opencode,
    "omp": OhMyPi,
    "hermes": Hermes,
    "deepseek-harness": DeepSeekHarness,
}


def make_client(target: Target):
    return ADAPTERS[target.adapter](target)


def archive_native(source, dest, suffixes=(".jsonl", ".json", ".log")):
    saved = []
    if source.exists():
        for path in source.rglob("*"):
            if path.is_file() and path.suffix in suffixes and path.resolve() == path:
                rel = path.relative_to(source)
                target = dest / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
                saved.append(rel.as_posix())
    return saved
