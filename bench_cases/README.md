# Bench cases

Portable benchmark case data tracked in Git so every checkout and platform receives the same task data.

## Bank layout

`bank/metadata.json` holds shared bank metadata: schema, security rules, toolchains, runtime environments, runtime config, verification model, verifier helper, scoring and known source discrepancies.

`bank/cases/<category>/<task-id>/` holds one folder per task, ordered by question type:

| Category folder | Task IDs | Kind |
|---|---|---|
| `python_repository_issue` | T01–T10 | SymPy and pytest repository issues |
| `python_class_implementation` | T11–T20 | ClassEval class implementations |
| `cross_language_repository_issue` | T21–T30 | Gson, Immutable.js, Day.js and Prettier issues |
| `cli` | T31–T54 | Multi-file Python 3.12 CLI projects |

Each task folder contains three files:

| File | Contents |
|---|---|
| `question.json` | Task metadata, prompt, workspace setup files, environment, visible check, provenance and scoring. |
| `answer.json` | Gold artifact: `gold_patch` (repository tasks), `gold_solution_code` (class tasks) or `gold_files` (CLI tasks). |
| `verify_gate.json` | Hidden tests (`test_patch` / `official_test_code`), verifier commands and checks (`verifier`), `allowed_source`, runtime family, execution policy and reference metrics. |

The loader merges `verify_gate.json` and `answer.json` back into `task["verification"]`; all tools read the same bank directory, so existing task objects stay compatible while each file remains small and independently editable.

`benchmark_tasks_public.json` and `benchmark_verifier_private.json` are frozen legacy manifests for the original T01–T30 corpus; they are not needed for the current suite.

## Portability and confidentiality

These files are platform-independent data. Generated runtime toolchains, downloaded repository templates, agent workspaces and results stay outside Git under `.be/` and `bench_results/`; run `.\bench.ps1 -Mode Prepare` to build them on a new computer.

The bank is evaluator-only. Never paste its task objects, tests or reference solutions into a measured agent's prompt or workspace.
