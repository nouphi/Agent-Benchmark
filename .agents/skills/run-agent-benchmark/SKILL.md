---
name: run-agent-benchmark
description: Prepare, plan, run, troubleshoot or audit this Windows coding-agent benchmark through Kimix middle. Use for no-launch dry runs, local mock integration, requested paid comparisons and reading an existing batch.
---

# Run the Windows agent benchmark

Use PowerShell from the checkout root. Read [benchmark.toml](../../../benchmark.toml) and any selected operator overrides. Use `-Config` for PowerShell and `--config` for Python. Read [AGENTS.md](../../../AGENTS.md) for isolation rules and [README.md](../../../README.md) for installed paths. For a different client or checkout, follow [change-benchmark-agent](../change-benchmark-agent/SKILL.md). For an existing batch, go directly to **Audit and report**.

## Choose the requested operation

| Intent | PowerShell command | Effect |
|---|---|---|
| Dry run or preview | `.\bench.ps1 -Mode Plan` | Writes `dry_run_plan.json` without launching clients, middle or a provider |
| Verify the implementation | `.\bench.ps1 -Mode Verify` | Runs pytest including both real clients against local mocks, checks 100% statement coverage of the configured Python modules, then writes a plan |
| Exercise both clients quickly | `.\bench.ps1 -Mode Mock -Tasks 'T11,T31' -Workers 2` | Runs four sessions across two task families |
| Exercise every ready task locally | `.\bench.ps1 -Mode Mock` | Runs the installed clients and real recorder with a synthetic upstream |
| Requested paid comparison | `.\bench.ps1 -Mode Real -Tasks all -Seeds 1 -Workers 6` | Sends model requests through the relay to the provider in `paths.provider_config` |

Honor the requested task IDs, seeds and concurrency. Quote comma-separated task lists in PowerShell. If the request only asks for a dry run, stop after inspecting the plan. For a request to exercise clients without paid calls, choose Mock. Direct `python run_all_bench.py` defaults to **real** unless given `--mock-backend` or `--dry-run`.

## Check readiness

1. On a new machine check the host dependencies in the README. Use `.\bench.ps1 -Mode Prepare` for missing toolchains or templates. This needs network access. For installed environments use `.\bench.ps1 -Mode Preflight` after changing tasks or runtimes. It rechecks reference and untouched workspaces offline. Verify may download test dependencies. Verify, Mock and Real can start preparation if local configuration is missing.
2. Inspect the plan in the fresh results directory printed after `Output`. Check `agents`, `total_planned`, `runnable_count` and the non-runnable items' `env_reason`. A successful Plan command can still report missing prerequisites. For both clients and one seed, expect 108 planned and 104 runnable here. Only T01 and T08 currently fail reference checks. Investigate other gaps in `env_build_errors.json` under the configured environment root, the executable paths and preflight before spending tokens.
3. Preparation and execution reset disposable scratch under a lock. After an interruption, once the owning process has exited, use `python reset_env.py`. Preserve existing batches. Let each invocation choose a new output directory. Run one batch at a time.
4. With changed clients, validate a two-task mock before a paid run. The runner starts and stops one independent `kimix --middle --analyze` process and records both clients. Leave the default mock shell call enabled. No manual relay or provider login is needed.

## Audit and report

Mock and Real run the audit and report builder automatically on success. For a direct Python run, set `$batch` to the exact directory printed by that invocation. For an existing batch, inspect its saved files first. The following commands regenerate derived files in place.

```powershell
python audit_results.py --results $batch
if ($LASTEXITCODE -ne 0) { throw 'Inspect audit.json before reporting results' }
python build_report.py --results $batch
```

- Require `audit.json` to have `ok=true`, no errors and one distinct session per completed row. Check `benchmark_summary.json` against `plan.json` by agent, task and seed. Confirm the intended provider mode. A full one-seed run currently has 52 completions per client and four `skipped_env` rows.
- For Mock, expect `mock_backend=true`, a null provider path, a shell marker, successful tool execution and a follow-up request. The mock leaves problems unsolved. A failed grade with a clean audit is expected. Never rank agents from mock data.
- For Real, check `mock_backend=false`, the intended provider path and model alias. Report solved counts and token usage together for matched task and seed pairs. Count prompt plus completion once. Link the batch's `audit.json` and `report.md` and identify skips or errors. Keep raw histories, evaluator data and credentials private.
- On failure, distinguish a missing prerequisite in `plan.json`, relay startup in `middle/middle_stderr.log`, and client failures in the run's `agent_stderr.log` and `run_result.json`. For session issues compare `session_stream.jsonl`, `native/`, `middle/streams/` and `middle_analyze_final.json`. An interrupted `partial_results.json` is incomplete. Preserve the evidence and fix the cause before another run. Do not automatically repeat paid calls.
