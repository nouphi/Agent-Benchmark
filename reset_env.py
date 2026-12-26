"""Reset only this checkout's disposable directories. Never enumerate system processes."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

from bench_config import HERE, load_config, local_path, parse_settings


def remove_tree(path: Path) -> None:
    local_path(path)
    if not path.exists():
        return

    def unlock(fn, name, exc):
        if not isinstance(exc, PermissionError) or not Path(name).is_file():
            raise exc
        os.chmod(name, stat.S_IWRITE)
        fn(name)

    for attempt in range(5):
        try:
            shutil.rmtree(path, onexc=unlock)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.2 * (attempt + 1))


@contextmanager
def exclusive_files(paths):
    """Windows deny-share handles. Never edit, move or change ACLs on the files."""
    import _winapi as win

    with ExitStack() as stack:
        for path in set(map(Path, paths)):
            if path.is_file():
                handle = win.CreateFile(str(path), win.GENERIC_READ, 0, 0, win.OPEN_EXISTING, 0, 0)
                stack.callback(win.CloseHandle, handle)
        yield


@contextmanager
def batch_lock():
    lock = HERE / ".benchmark.lock"
    lock.touch(exist_ok=True)
    with exclusive_files([lock]):
        yield


def reset(root=None):
    root = local_path(root if root is not None else load_config().paths.env_root)
    for child in ("workspaces", "tmp"):
        directory = root / child
        remove_tree(directory)
        directory.mkdir(parents=True)


@contextmanager
def clean_batch(root):
    """Serialize preparation and execution, and clean scratch even after a failed run."""
    with batch_lock():
        reset(root)
        try:
            yield
        finally:
            reset(root)


def task_digest(task):
    return hashlib.sha256(json.dumps(task, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def expected_reference_failure(task, entry, allowed_skips):
    """Missing checks, stale digests and tool failures cannot be waived as known skips."""
    return (
        task["id"] in allowed_skips
        and entry.get("task_digest") == task_digest(task)
        and entry.get("gold_passed") is False
        and entry.get("base_passed") is False
        and entry.get("gold_detail", {}).get("returncode") == 1
    )


def clean_env(home: Path) -> dict[str, str]:
    """Start from a Windows allowlist. Credentials and user profiles do not carry over."""
    keep = (
        "SystemRoot",
        "WINDIR",
        "COMSPEC",
        "SystemDrive",
        "PATHEXT",
        "PATH",
        "ProgramFiles",
        "ProgramFiles(x86)",
        "ProgramW6432",
        "PROCESSOR_ARCHITECTURE",
        "NUMBER_OF_PROCESSORS",
        "OS",
        "DOTNET_ROOT",
    )
    env = {key: os.environ[key] for key in keep if key in os.environ}
    for key, part in {
        "HOME": "",
        "USERPROFILE": "",
        "APPDATA": "Roaming",
        "LOCALAPPDATA": "Local",
        "TEMP": "tmp",
        "TMP": "tmp",
        "KIMI_SHARE_DIR": "kimi",
        "XDG_CONFIG_HOME": "config",
        "XDG_CACHE_HOME": "cache",
        "DOTNET_CLI_HOME": "dotnet",
    }.items():
        folder = home / part
        folder.mkdir(parents=True, exist_ok=True)
        env[key] = str(folder)
    env.update(
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUTF8="1",
        PYTHONNOUSERSITE="1",
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL=os.devnull,
        DOTNET_CLI_TELEMETRY_OPTOUT="1",
        NO_PROXY="localhost,127.0.0.1",
        POWERSHELL_TELEMETRY_OPTOUT="1",
        PIP_NO_INDEX="1",
        npm_config_offline="true",
        UV_OFFLINE="1",
    )
    return env


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    args = parse_settings(parser)
    with batch_lock():
        reset(args.env_root)
    print("Local benchmark scratch directories reset.")
