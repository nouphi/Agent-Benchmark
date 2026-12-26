"""Lifecycle of the independent loopback Kimix recording relay."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any
from urllib import request as urlrequest
from urllib.error import URLError

from bench_config import Middle
from bench_evidence import load_json, save_json
from reset_env import clean_env
from windows_job import job_process


def http_json(method: str, url: str, body: Any = None, timeout: float = 10.0) -> tuple[int, Any]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urlrequest.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urlrequest.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            if not raw:
                return resp.status, None
            try:
                return resp.status, json.loads(raw.decode("utf-8"))
            except Exception:
                return resp.status, raw.decode("utf-8", errors="replace")
    except URLError as exc:
        return -1, str(exc)


def find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


class MiddleServer:
    """Independent `kimix --middle` subprocess with analyzer + stream .jsonl logs."""

    def __init__(
        self,
        *,
        settings: Middle,
        provider_config: Path | dict,
        middle_dir: Path,
    ) -> None:
        self.settings = settings
        self.provider_config = provider_config
        self.middle_dir = Path(middle_dir)
        self.model_alias = settings.model_alias
        self.host = "127.0.0.1"
        self.port = find_free_port(self.host)
        self.stream_dir = self.middle_dir / "streams"
        self.analyze_json_path = self.middle_dir / "middle_analyze.json"
        self.config_path = self.middle_dir / "middle_config.json"
        self.proc: subprocess.Popen | None = None
        self.stack = ExitStack()

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"

    def write_config(self) -> dict:
        if isinstance(self.provider_config, dict):
            prov = dict(self.provider_config)
        else:
            prov = load_json(self.provider_config)
        if prov.get("type") == "kimi":
            # The coding endpoint supports Chat Completions. Middle v1 accepts only this adapter.
            prov["type"] = "openai_legacy"
            prov.setdefault("reasoning_echo", "always")
        prov.pop("temperature", None)
        prov.pop("services", None)  # middle proxies model calls only
        settings = {
            "host": self.host,
            "port": self.port,
            "ring": "round_robin",
            "session_pinning": True,
            "persist_state": False,
            "state_path": str(self.middle_dir / "middle_state.json"),
            "analyze": True,
            "analyze_output": str(self.analyze_json_path),
            "analyze_format": "json",
            "analyze_max_requests": self.settings.analyze_max_requests,  # keep aggregate report compact; .jsonl files are lossless
            "stream_log": True,
            "stream_log_dir": str(self.stream_dir),
        }
        cfg = {self.model_alias: prov, "_middle": settings}
        save_json(self.config_path, cfg)
        return cfg

    def start(self, timeout_s: float | None = None) -> None:
        self.middle_dir.mkdir(parents=True, exist_ok=True)
        self.stream_dir.mkdir(parents=True, exist_ok=True)
        self.write_config()
        timeout_s = self.settings.startup_timeout if timeout_s is None else timeout_s
        cmd = [
            str(self.settings.python),
            "-m",
            "kimix",
            "--middle",
            f"--config={self.config_path}",
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--analyze",
            f"--analyze-output={self.analyze_json_path}",
            "--stream-log-dir",
            str(self.stream_dir),
        ]
        env = clean_env(self.middle_dir / "home")
        src_dir = str(self.settings.source)
        env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        self.proc = self.stack.enter_context(
            job_process(
                cmd,
                cwd=self.middle_dir,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=self.stack.enter_context((self.middle_dir / "middle_stdout.log").open("wb")),
                stderr=self.stack.enter_context((self.middle_dir / "middle_stderr.log").open("wb")),
            )
        )
        deadline = time.monotonic() + timeout_s
        version_url = f"http://{self.host}:{self.port}/middle/version"
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"kimix --middle exited early (rc={self.proc.returncode}); check middle_stderr.log"
                )
            status, payload = http_json("GET", version_url, timeout=2.0)
            if status == 200 and isinstance(payload, dict):
                self.config_path.unlink()
                return
            time.sleep(0.4)
        raise TimeoutError(f"middle did not become ready on {version_url} within {timeout_s}s")

    def snapshot_offsets(self) -> dict[str, int]:
        offsets: dict[str, int] = {}
        if self.stream_dir.is_dir():
            for p in self.stream_dir.glob("*.jsonl"):
                try:
                    offsets[str(p)] = p.stat().st_size
                except OSError:
                    offsets[str(p)] = 0
        return offsets

    def get_analyze_report(self) -> dict:
        status, data = http_json("GET", f"http://{self.host}:{self.port}/middle/analyze", timeout=30.0)
        return data if status == 200 and isinstance(data, dict) else {"error": f"status={status}"}

    def stop(self) -> None:
        self.stack.close()
        self.config_path.unlink(missing_ok=True)
