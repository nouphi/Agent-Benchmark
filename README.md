# Windows coding agent benchmark

Run one or two installed coding clients on the same tasks through a single Kimix recording relay. The default clients are Kimix and Nouphi Dev. Use a dry run to inspect the commands and a local mock to exercise the actual clients without provider traffic.

**The bench cases are tracked under `bench_cases/bank/` as a split directory tree.** `bench_cases/bank/metadata.json` holds shared bank metadata and `bench_cases/bank/cases/<category>/<task-id>/` holds each task's `question.json`, `answer.json` and `verify_gate.json`. The bank is evaluator-only; it contains private tests and reference solutions, so never expose it to measured agents or client prompts. The frozen public/private manifests document the original corpus for T01–T30. A fresh clone already contains the case data needed to prepare and run the suite; generated toolchains and templates are rebuilt locally under `.be/`.

## Configure the checkout

Use Windows x64, Python 3.12 or later for the runner (tested with 3.15), uv, Git and PowerShell. Install the clients separately. The default Kimix checkout uses its own Python 3.15 environment and the default Nouphi build requires .NET 11. No system settings need to change.

[benchmark.toml](benchmark.toml) contains the portable defaults. Paths in TOML start at the benchmark checkout, including when the override file is elsewhere. Agent executables are relative to the agent repo. The relay interpreter and source directory are relative to the relay repo. Absolute paths and home directory expansion are supported. Use forward slashes or literal single-quoted strings for Windows paths.

| Setting | Default |
|---|---|
| `agents.kimix.repo` | `../kimi-agent` with `.venv/Scripts/python.exe -m kimix` |
| `agents.nouphi.repo` | `../nouphi/dev` with `src/backend/dev/cli/bin/Release/net11.0/Nouphi.Dev.Cli.exe` |
| `middle.repo` | Follows the Kimix repo unless pinned separately |
| `paths.provider_config` | `../k32.json`, model alias `k32` |
| `paths.questions` | `bench_cases/bank` |
| `paths.env_root`, `paths.test_venv`, `paths.results_root` | `.be`, `.venv`, `bench_results` |

Put machine-specific overrides in **`benchmark.local.toml`**. Only include changed keys. The runner reads the defaults, then one override file, then explicit command-line options. `-Config` or `--config` selects that file ahead of `BENCH_CONFIG` and the automatic local file. Use trusted files only. Keep provider credentials in a separate private JSON file outside the checkout. Keep all generated paths inside the checkout, use separate environment and results directories, and add any custom state directories to local Git excludes.

```toml
# Example benchmark.local.toml
[paths]
provider_config = "../private/upstream.json"

[run]
agents = ["kimix", "candidate"]
tasks = "T11,T31"
workers = 2

[middle]
repo = "../kimi-agent"
model_alias = "comparison"

[agents.candidate]
adapter = "nouphi"
label = "Nouphi candidate"
repo = "../nouphi-next/dev"
executable = "build/Nouphi.Dev.Cli.exe"
timeout = 900
```

A new profile inherits settings from its named built-in adapter. Use different IDs to compare two builds of the same CLI. IDs use lowercase letters, digits and hyphens and start with a letter. `args` accepts standalone flags. The adapters supply the workspace, prompt, session, loopback endpoint, approval and logging protocol. For a CLI with a different protocol, [add an adapter](.agents/skills/change-benchmark-agent/SKILL.md). The relay stays independent of the selected clients.

The provider supplies context and reasoning settings unless a profile sets `max_context_size`, `thinking`, `thinking_effort` or `reasoning_key`. Use `timeout` for a single profile or `run.agent_timeout` for the default. An explicit `-AgentTimeout` overrides both. Both entry points default to six workers. The plan records the effective commands, timeouts, profile labels and relay paths. Reports read saved labels so later configuration changes leave past comparisons intact.

## Run from PowerShell

```powershell
# From the benchmark checkout
.\bench.ps1 -Mode Plan
.\bench.ps1 -Mode Prepare
.\bench.ps1 -Mode Verify
.\bench.ps1 -Mode Mock -Tasks 'T11,T31' -Workers 2
.\bench.ps1 -Mode Mock
```

Pass `-Config .\benchmark.lab.toml` to any mode to use a named override. Run `.\bench.ps1 -Mode Plan -Agents nouphi -Tasks T31` for a single profile. `-Python` chooses the runner interpreter. The Python runner, preparation, reset and offline verifier also accept `--config`, `--env-root` and `--questions`. For one invocation of `run_all_bench.py`, use `--kimix-repo`, `--kimix-python`, `--nouphi-repo`, `--nouphi-exe`, `--middle-repo`, `--middle-python` or `--middle-source` to select installed paths. Explicit CLI paths resolve from the working directory.

Nouphi receives the same per-process limit as the outer watchdog through `--remaining-seconds` for prompt runs. Use a CLI build that supports this option. The watchdog remains active through shutdown. Before starting the relay the runner compares each selected Nouphi Bash interpreter with its configured executable, including the Maven directory for Java. See `<profile>_toolchains.json` for both version readings. A mismatch stops the batch before model traffic.

* **Prepare** builds local CPython 3.9 and 3.12 environments, Node 20, JDK 11, Maven, the Maven cache and clean source templates. Downloads happen here. The builder uses pinned GitHub commits, skips npm lifecycle scripts and falls back to npm install for repositories without a usable npm lock. Keep prepared templates for comparisons. Dependency resolution in a future rebuild can change.
* **Preflight** reruns offline grading with the reference and the untouched workspace. Use it after a task change. Prepare, Verify and Mock can be run without a real provider.
* **Verify** exercises both built-in clients, even when the selected run uses one profile. By default it installs test dependencies into `.venv` using uv, runs pytest and checks 100% statement coverage of all active Python modules in `.coveragerc`. The suite includes both installed clients, a local file-provider test and positive and negative grading of all new tasks. Results are in `.be/pytest.xml` and `.be/.coverage`. Run `.\.venv\Scripts\python.exe -m coverage report` to see per-file results. This measures executed lines, not all branch combinations. The frozen reference verifier, client repositories and PowerShell wrapper are outside the Python coverage measurement.
* **Plan** writes a mock dry run without launching any agents. Verify also produces a plan after the tests pass.
* **Mock** launches the actual middle process and clients. The mock asks each agent to write a marker in its scratch workspace and then returns a final response. Both agents should have nonempty native logs, streamed tool calls, a follow-up request and positive synthetic usage. The marker does not solve a problem. An untouched failing grade is expected.
* **Real** sends prompts to the paid provider. Both agents receive only the loopback endpoint and a placeholder key. Kimix middle v1 accepts the OpenAI Chat Completions adapter, so the runner maps the provider type `kimi` to `openai_legacy`, preserves its URL, model and key, and omits auxiliary services. The transient relay config is removed on startup. A local mock cannot validate remote permissions, quotas or live model behavior.

```powershell
# Paid run, only when intended
.\bench.ps1 -Mode Real -Tasks all -Seeds 1 -Workers 6
```

For direct control the equivalent individual commands are below. Choose a fresh output directory on every invocation. The default is timestamped and unique.

```powershell
python reset_env.py
python prepare_env.py --offline
python run_all_bench.py --dry-run --mock-backend --tasks all
python run_all_bench.py --mock-backend --tasks T09,T11,T21,T25,T31 --workers 4
# Paid
python run_all_bench.py --provider-config ../k32.json --agents kimix,nouphi --tasks all --seeds 1 --workers 6
```

The PowerShell entry point runs audit and reporting for Mock and Real. For a completed Python invocation set `$batch` to the output directory printed by the runner.

```powershell
python audit_results.py --results $batch
python analyze_results.py --results $batch
python build_report.py --results $batch
```

## Task bank

| IDs | Projects | Installed runtime | Ready here |
|---|---|---|---:|
| T01–T08 | SymPy repository repairs | Python 3.9 | 6 |
| T09–T10 | pytest repository repairs | Python 3.9 | 2 |
| T11–T20 | ClassEval implementations | Python 3.12 | 10 |
| T21–T24 | Gson repairs | JDK 11 and offline Maven | 4 |
| T25–T30 | Immutable.js, Day.js and Prettier repairs | Node 20 and Jest | 6 |
| T31–T54 | Multi-file CLI projects | Python 3.12 standard library | 24 |

There are **54 tasks, 52 runnable**. T01 and T08 fail their own reference checks on CPython 3.9.25 and remain excluded. One seed with both agents plans 108 entries, with 104 expected completions and four environment skips. Missing or stale preflight on other selected tasks stops execution before any provider request. Use `python prepare_env.py --offline --families python3.12_cli` to refresh the CLI track alone.

The new projects combine a distinct algorithm with a file-based interface. Examples include dispatching build jobs, reconciling late price corrections, resolving dependency cycles, matching placements, and reconstructing damaged telemetry. Each workspace includes a Python package, a visible sample and a smoke script. Evaluation exercises recursive input, revision ordering, atomic failure behavior, incremental updates, deletion, replay, semantic diffs and state validation in subprocesses. The evaluator compares outputs outside the candidate process. No browser, desktop automation, media processing, external service or system setting is needed.

Only `bench_cases/bank/` is canonical. It is evaluator-only and tracked for cross-machine portability, laid out by question category with each case split into question, answer and verify-gate files. The two older manifests under `bench_cases/`, the reference verifier and the source research document are frozen provenance for T01–T30. They do not contain the extension. Never paste a private task object into a client prompt.

## Execution and isolation

1. The batch takes an exclusive project lock, clears only disposable workspaces and temp folders, checks task digests, executable paths and dependencies, and rejects reused outputs. Dry runs only plan. A manual reset never scans or kills unrelated processes.
2. One loopback `kimix --middle --analyze --stream-log-dir ...` process serves both clients. Tasks are interleaved deterministically. Copies of the same task run serially to isolate prompt matching. The default per-agent timeout is 1,800 seconds.
3. Each invocation starts with a fresh home, temp, configuration and workspace. The workspace is a copy without Git history or a verified set of inline files. The runner sends only the prompt. Kimix saves the anonymous conversation via `/store:bench` before exit. Nouphi creates a fresh session with per-session automatic approval via stdio Dev Wire, then attaches its normal CLI with `--session` and `--input`. This enables shell tools in headless mode. Both agents can execute code.
4. Windows Job Objects terminate process trees when their job handles close. The runner holds exclusive file handles on private evaluator inputs and the provider config during execution, filters inherited environment variables and sets common package tools offline. Staging copies only permitted files and rejects linked sources. Hidden verification starts after all agent processes stop. Scratch space is reset in a final cleanup.
5. **This is not a hostile-code sandbox.** The clients and submitted code run as the current Windows user. Offline tool settings do not enforce a network firewall, and file locks do not prevent all access to other local files. Use a disposable isolated Windows host for untrusted agents. Keep output and historical batches private.

## Reading the output

`plan.json` identifies every requested run. A dry run produces `dry_run_plan.json` instead. The relay keeps the full wire history under `middle/streams`, with a final snapshot in `middle_analyze_final.json`. Per-agent task directories contain prompt and setup checks, client config, process logs, `native/` wire, history and context logs, `session_stream.jsonl`, the profile, verification and run result. The batch summary distinguishes incomplete runs from graded failures. `audit.json` checks session uniqueness, request/response pairs, native artifacts, token totals, process results and the planned run set. The automatic report stays inside the selected batch. A single-profile run has one column and no paired ratios.

Total tokens equal prompt plus completion. Cache reads are already part of prompt tokens and reasoning is already part of completion. Compare success rates and tokens per solved task together. Pair repeated seeds separately. Use only real, audited batches for performance comparisons.

## Local Git repository

The [ignore rules](.gitignore) exclude generated runs, environments, caches, transcripts, credential files and JSON by default. The portable benchmark case tree under `bench_cases/` is the tracked JSON exception, so a fresh clone on another computer or platform contains the same task data:

- `bench_cases/bank/metadata.json` — shared schema, security rules, toolchains, runtime environments and scoring metadata.
- `bench_cases/bank/cases/<category>/<task-id>/question.json` — prompt, workspace setup, environment, visible check, provenance and scoring.
- `bench_cases/bank/cases/<category>/<task-id>/answer.json` — gold patch, class solution or gold file set.
- `bench_cases/bank/cases/<category>/<task-id>/verify_gate.json` — hidden tests, verifier command and checks, allowed source and execution policy.
- `bench_cases/benchmark_tasks_public.json` — frozen public manifest for T01–T30.
- `bench_cases/benchmark_verifier_private.json` — frozen private manifest for T01–T30; not needed for the current suite.

Categories are `python_repository_issue` (T01–T10), `python_class_implementation` (T11–T20), `cross_language_repository_issue` (T21–T30) and `cli` (T31–T54). The loader accepts either the split `bench_cases/bank` directory or a legacy single JSON bank file.

Keep generated `.be/` toolchains and templates, `bench_results/`, logs and machine-specific `benchmark.*.toml` overrides ignored.

Keep live provider files outside the repository. Use `git status --short --untracked-files=all` and `git check-ignore -v -- <path>` before staging changes. Never force-add secrets, raw logs or generated artifacts; the tracked `bench_cases/` JSON is the only intentional JSON exception. The default `bench_results/` and `.be/` directories and root-level `benchmark.*.toml` overrides are ignored. Ignore rules do not censor tracked files or remove old Git objects.

The runner sets a Git discovery ceiling for each agent. An empty marker in the disposable parent keeps project scanners from loading evaluator skills. The task directory has no Git metadata. The verifier applies patches inside its scratch copy with command-local line-ending handling. These measures leave the user's Git configuration unchanged.
