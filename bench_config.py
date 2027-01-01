"""Resolve operator settings once, before touching scratch or launching a process."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "benchmark.toml"
LOCAL_CONFIG = HERE / "benchmark.local.toml"
BUILTIN_AGENTS = ("kimix", "nouphi")
ADAPTER_IDS = BUILTIN_AGENTS + ("opencode", "omp", "hermes", "deepseek-harness")


def local_path(path: Path) -> Path:
    """Generated files must stay in this checkout, without following redirects."""
    path = Path(path).absolute()
    resolved = path.resolve()
    if (
        resolved == HERE
        or not resolved.is_relative_to(HERE)
        or resolved != path
        or resolved.is_relative_to(HERE / ".git")
    ):
        raise ValueError(f"Expected a project-local path without redirects: {path}")
    return resolved


@dataclass(frozen=True)
class Paths:
    questions: Path
    env_root: Path
    results_root: Path
    test_venv: Path
    provider_config: Path


@dataclass(frozen=True)
class Middle:
    repo: Path
    python: Path
    source: Path
    model_alias: str
    startup_timeout: float
    analyze_max_requests: int


@dataclass(frozen=True)
class Target:
    name: str
    adapter: str
    label: str
    repo: Path
    executable: Path
    args: tuple[str, ...]
    timeout: float
    max_context_size: int | None = None
    thinking: bool | None = None
    thinking_effort: str | None = None
    reasoning_key: str | None = None
    tools_dir: Path | None = None
    tools: tuple[str, ...] = ()
    probe_timeout: float | None = None
    session_timeout: float | None = None


@dataclass(frozen=True)
class Settings:
    paths: Paths
    middle: Middle
    targets: dict[str, Target]
    agents: list[str]
    tasks: str
    seeds: int
    workers: int
    order_seed: int
    allowed_skips: frozenset[str]
    protected_inputs: frozenset[Path]
    archive_roots: frozenset[Path]


def _read(path):
    with path.open("rb") as stream:
        return tomllib.load(stream)

def load_question_bank(path):
    """Load the split bench bank directory or a legacy single-file JSON bank."""
    path = Path(path)
    if path.is_dir():
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        cases = path / "cases"
        if not isinstance(metadata, dict) or not cases.is_dir():
            raise ValueError(f"Invalid bench bank directory: {path}")
        tasks = []
        for question_path in sorted(cases.rglob("question.json")):
            case_dir = question_path.parent
            task = json.loads(question_path.read_text(encoding="utf-8"))
            if not isinstance(task, dict) or "verification" in task:
                raise ValueError(f"Invalid question file: {question_path}")
            if task.get("id") != case_dir.name:
                raise ValueError(f"Question ID does not match directory: {question_path}")
            answer = json.loads((case_dir / "answer.json").read_text(encoding="utf-8"))
            gate = json.loads((case_dir / "verify_gate.json").read_text(encoding="utf-8"))
            task["verification"] = {**gate, **answer}
            tasks.append(task)
        if not tasks:
            raise ValueError(f"no tasks found in {path}")
        metadata["tasks"] = sorted(tasks, key=lambda task: task["id"])
        return metadata
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("tasks"), list) or not data["tasks"]:
        raise ValueError(f"no tasks found in {path}")
    return data


def _table(value, name, keys=None):
    if not isinstance(value, dict):
        raise ValueError(f"Expected a table for {name}")
    if keys is not None and (unknown := value.keys() - set(keys)):
        raise ValueError(f"Unknown {name} keys: {', '.join(sorted(unknown))}")
    return value


def _text(value):
    if not isinstance(value, str) or not value.strip() or any(c in value for c in "\r\n\0"):
        raise ValueError("Expected a nonempty single-line string")
    return value


def _strings(value, name):
    if not isinstance(value, list):
        raise ValueError(f"{name} must be an array of strings")
    return tuple(_text(s) for s in value)


def _positive(value, name, *, seconds=False):
    types = (int, float) if seconds else (int,)
    if type(value) not in types or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive {'number' if seconds else 'integer'}")
    return float(value) if seconds else value


def _path(value, base=HERE):
    path = Path(_text(value)).expanduser()
    if path.anchor and not path.is_absolute():
        raise ValueError("Use fully qualified or relative paths")
    return base / path


def _target(name, raw, defaults, timeout, cli_timeout):
    # IDs become directory names and report keys. Keep them unambiguous on Windows.
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,47}", name) or re.fullmatch(
        r"middle|con|prn|aux|nul|com[0-9]|lpt[0-9]", name
    ):
        raise ValueError(f"Invalid agent ID: {name}")
    adapter = raw.get("adapter")
    if adapter not in ADAPTER_IDS or (name in ADAPTER_IDS and name != adapter):
        raise ValueError(f"Invalid or missing adapter for {name}")
    common = {"timeout", "max_context_size", "thinking", "thinking_effort", "reasoning_key"}
    _table(raw, f"agents.{name}", defaults[adapter].keys() | common)
    repo = _path(raw["repo"]).resolve()
    args = _strings(raw["args"], "args")
    # Workspace, session, prompt, relay and approval flags belong to the adapter.
    for flag in args:
        if not re.fullmatch(r"--[a-zA-Z][\w-]*", flag) or flag.lower() in {
            "--config",
            "--workspace",
            "--data-dir",
            "--session",
            "--input",
            "--remaining-seconds",
            "--middle",
            "--approve-tool",
            "--yes",
            "--non-interactive",
        }:
            raise ValueError(f"Invalid or reserved flag for {name}")
    if "thinking" in raw and type(raw["thinking"]) is not bool:
        raise ValueError("thinking must be a boolean")
    tools = _strings(raw.get("tools", []), "tools")
    if any(not re.fullmatch(r"[\w.-]+\.exe", tool, re.I) for tool in tools):
        raise ValueError("tools must contain executable filenames only")
    options = {}
    for key in ("thinking_effort", "reasoning_key"):
        if key in raw:
            options[key] = _text(raw[key])
    for key in ("max_context_size", "session_timeout", "probe_timeout"):
        if key in raw:
            options[key] = _positive(raw[key], key, seconds=key.endswith("timeout"))
    budget = raw.get("timeout", timeout) if cli_timeout is None else cli_timeout
    return Target(
        name=name,
        adapter=adapter,
        label=_text(raw["label"]),
        repo=repo,
        executable=_path(raw["executable"], repo).resolve(),
        args=args,
        timeout=_positive(budget, "timeout", seconds=True),
        thinking=raw.get("thinking"),
        tools_dir=_path(raw["tools_dir"]).resolve() if "tools_dir" in raw else None,
        tools=tools,
        **options,
    )


def _paths(defaults, paths, cli, file):
    # Keep both the configured and shipped private inputs locked even when a
    # one-off invocation overrides the provider, question bank or results path.
    protected = {file} if file else set()
    archives = set()
    for group in (defaults, paths):
        protected.update(_path(group[key]).resolve() for key in ("questions", "provider_config"))
        archives.add(local_path(_path(group["results_root"])))
    for key in paths.keys() & cli.keys():
        paths[key] = str(Path(cli[key]).absolute())
    paths = Paths(
        questions=_path(paths["questions"]).resolve(),
        env_root=local_path(_path(paths["env_root"])),
        results_root=local_path(_path(paths["results_root"])),
        test_venv=local_path(_path(paths["test_venv"])),
        provider_config=_path(paths["provider_config"]).resolve(),
    )
    if paths.results_root.is_relative_to(paths.env_root) or paths.env_root.is_relative_to(paths.results_root):
        raise ValueError("Environment and results roots must be separate")

    protected.update((paths.questions, paths.provider_config))
    archives.add(paths.results_root)
    for scratch in (paths.env_root / "workspaces", paths.env_root / "tmp"):
        if any(path.is_relative_to(scratch) for path in protected | {paths.test_venv}):
            raise ValueError("Private inputs and the test environment cannot live in disposable scratch")
    return paths, frozenset(protected), frozenset(archives)


def _targets(base, profiles, cli, timeout):
    profiles = _table(profiles, "agents")
    raw = {name: values | _table(profiles.get(name, {}), name) for name, values in base.items()}
    for name in BUILTIN_AGENTS:
        for key, option in (("repo", f"{name}_repo"), ("executable", f"{name}_exe")):
            if option in cli:
                raw[name][key] = str(Path(cli[option]).resolve())
    for name, values in profiles.items():
        if name not in base:
            values = _table(values, name)
            adapter = _text(values.get("adapter"))
            raw[name] = raw.get(adapter, {}) | {"label": name} | values
    return {
        name: _target(name, values, base, timeout, cli.get("agent_timeout")) for name, values in raw.items()
    }


def _middle(relay, cli, default_repo):
    for key in ("repo", "python", "source"):
        if f"middle_{key}" in cli:
            relay[key] = str(Path(cli[f"middle_{key}"]).resolve())
    repo = _path(relay.get("repo", str(default_repo))).resolve()
    alias = _text(cli.get("model_alias", relay["model_alias"]))
    if alias == "_middle":
        raise ValueError("Reserved model alias")
    return Middle(
        repo,
        _path(relay["python"], repo).resolve(),
        _path(relay["source"], repo).resolve(),
        alias,
        _positive(relay["startup_timeout"], "startup_timeout", seconds=True),
        _positive(relay["analyze_max_requests"], "analyze_max_requests"),
    )


def load_config(path=None, **overrides) -> Settings:
    """Merge shipped defaults, one optional operator file, then explicit CLI flags."""
    defaults = _read(DEFAULT_CONFIG)
    path = path or os.environ.get("BENCH_CONFIG")
    file = Path(path).resolve() if path else LOCAL_CONFIG if LOCAL_CONFIG.is_file() else None
    data = _table(_read(file) if file else {}, "configuration", defaults)
    cli = {key: value for key, value in overrides.items() if value is not None}

    def section(name, extra=()):
        base = defaults[name]
        return base | _table(data.get(name, {}), name, base.keys() | set(extra))

    paths, protected, archives = _paths(defaults["paths"], section("paths"), cli, file)
    run = section("run")
    run.update({key: cli[key] for key in run.keys() & cli.keys()})
    timeout = _positive(run["agent_timeout"], "agent_timeout", seconds=True)
    targets = _targets(defaults["agents"], data.get("agents", {}), cli, timeout)
    agents = list(_strings(run["agents"], "agents"))
    if not 1 <= len(agents) <= 2 or len(set(agents)) != len(agents) or set(agents) - targets.keys():
        raise ValueError(f"Select one or two distinct agents from {', '.join(targets)}")
    if type(run["order_seed"]) is not int:
        raise ValueError("order_seed must be an integer")
    skips = _strings(run["allowed_skips"], "allowed_skips")
    if any(not re.fullmatch(r"T\d{2,3}", task) for task in skips):
        raise ValueError("Invalid allowed_skips task ID")

    middle = _middle(section("middle", {"repo"}), cli, targets["kimix"].repo)
    return Settings(
        paths,
        middle,
        targets,
        agents,
        _text(run["tasks"]),
        _positive(run["seeds"], "seeds"),
        _positive(run["workers"], "workers"),
        run["order_seed"],
        frozenset(skips),
        protected,
        archives,
    )


def parse_settings(parser, argv=None):
    """Shared path/config options for batch, preparation, reset and standalone grading."""
    parser.add_argument(
        "--config", type=Path, help="Operator TOML file (default BENCH_CONFIG or benchmark.local.toml)"
    )
    parser.add_argument("--env-root", type=Path)
    parser.add_argument("--questions", "--bench-json", type=Path)
    args = parser.parse_args(argv)
    if getattr(args, "agents", None) is not None:
        args.agents = [name.strip() for name in args.agents.split(",")]
    try:
        settings = load_config(args.config, **vars(args))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    args.settings = settings
    args.env_root = settings.paths.env_root
    args.questions = settings.paths.questions
    return args


if __name__ == "__main__":
    # The PowerShell wrapper needs only the generated paths, never provider contents.
    paths = parse_settings(argparse.ArgumentParser()).settings.paths
    print(
        json.dumps(
            {
                "env_root": str(paths.env_root),
                "test_venv": str(paths.test_venv),
                "results_root": str(paths.results_root),
            }
        )
    )
