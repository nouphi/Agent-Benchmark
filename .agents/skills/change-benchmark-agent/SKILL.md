---
name: change-benchmark-agent
description: Change a benchmark target on Windows by pointing Kimix or Nouphi at another build, or by integrating a different headless coding CLI. Preserve the shared Kimix recorder, native session evidence and offline grading.
---

# Change a benchmark client

Work from the checkout root in PowerShell. Read [AGENTS.md](../../../AGENTS.md) and [benchmark.toml](../../../benchmark.toml). Preserve the requested comparison order. Kimix middle remains the recorder even when the Kimix client is replaced. Keep changes in this repository and validate with local mocks.

## Select a client or build

Use `-Agents kimix`, `-Agents nouphi` or a comma-separated pair of profile IDs. For permanent host-specific paths use ignored `benchmark.local.toml`. For a named override pass `-Config` or `--config` on each command. The same file applies to preparation, verification, planning and execution. Only changed keys are needed.

```toml
# benchmark.trial.toml
[run]
agents = ["kimix", "trial"]

[middle]
repo = "../kimi-agent"

[agents.trial]
adapter = "nouphi"
label = "Trial build"
repo = "../nouphi-next/dev"
executable = "src/backend/dev/cli/bin/Release/net11.0/Nouphi.Dev.Cli.exe"
```

```powershell
.\bench.ps1 -Config .\benchmark.trial.toml -Mode Plan -Tasks 'T11,T31' -Workers 2
.\bench.ps1 -Config .\benchmark.trial.toml -Mode Mock -Tasks 'T11,T31' -Workers 2
```

Inspect `dry_run_plan.json` for the selected `targets`, `middle_repo`, `middle_python`, command templates and four runnable entries. Audit the second output using [run-agent-benchmark](../run-agent-benchmark/SKILL.md#audit-and-report).

* Relative paths in TOML start at this checkout. Client executables resolve against their own repos. Middle Python and source paths resolve against the middle repo. An absolute executable selects a standalone installation.
* The Python runner accepts `--kimix-repo`, `--kimix-python`, `--nouphi-repo`, `--nouphi-exe`, `--middle-repo`, `--middle-python` and `--middle-source` for one invocation. Explicit executables take precedence. Unless pinned, the relay repo follows the Kimix repo. Changing the client interpreter alone leaves the relay interpreter unchanged.
* New IDs can reuse either adapter. Keep upstream credentials in a separate private file. For protocol changes implement an adapter below.

## Integrate another CLI

Inspect local help, configuration or source for a headless single-prompt command, per-run home, workspace, shell approval mode, loopback chat endpoint, stable session identity and native transcripts. Report missing capabilities. Never bypass the recorder or fabricate evidence.

| File | Responsibilities |
|---|---|
| `benchmark.toml`, `bench_config.py` | Add the built-in profile, adapter ID, validated settings and portable defaults. Preserve separate recorder settings. |
| `bench_clients.py` | Register the adapter in `ADAPTERS`. Implement `command`, `config`, `prepare`, `native_dir` and `check_toolchains`. Use the sanitized `Model`, local placeholder key and per-session identity. |
| `run_all_bench.py` | Preserve identical command construction in plans and execution, isolated homes, task toolchains and Job Object timeouts. Deliver only the verified UTF-8 prompt in one user message. |
| `bench_relay.py`, `bench_evidence.py` | Keep one independent recording relay. Require distinct sessions, exact prompt checks, analyzer membership and positive token usage. Preserve original wire, context and history JSONL in `native/`. |
| `bench_mock.py` | Support the native shell tool schema. Keep the workspace marker and follow-up request checks. |
| `analyze_results.py`, `audit_results.py` | Use archived profile labels and ordering. Retain compatibility with prior runs. |

Kimix receives the prompt file path on stdin followed by `/store:bench` and `/exit`. Nouphi opens a Dev Wire session with per-session auto-approval and attaches the ordinary CLI with `--session` and `--input`. Its `--yes` flag alone leaves shell tools restricted.

Preserve task serialization, evaluator file locks, allowlisted candidate capture and offline grading after all agents exit. Update the README, AGENTS and skills when commands or shipped clients change.

## Verify the changed pair

1. Update the affected tests in `test_bench_config.py`, `test_run_all_bench.py`, `test_failures.py`, `test_run_all_bench_mock.py` and `test_reports.py`. Cover invalid selections, missing executables, incomplete logs, timeout cleanup, pair labels, repeated seeds and the local provider configuration test. Keep the test that checks the actual Kimix middle session ID.
2. For changed defaults run `.\bench.ps1 -Mode Verify`, inspect the resulting plan and run `.\bench.ps1 -Mode Mock -Tasks 'T11,T31' -Workers 2`. For a one-off path override, use the direct commands above. Verify four distinct sessions, exact prompts, successful shell markers, follow-up requests, native logs and positive relay usage. Require a clean audit. Failed mock grades are expected.
3. Report the selected client IDs and binaries, recorder checkout, audit path and any compatibility gaps. A mock establishes local integration only. Run a paid comparison only when requested.
