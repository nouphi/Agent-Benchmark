# Bench cases

Portable benchmark case data tracked in Git so every checkout and platform receives the same task data.

| File | Role |
|---|---|
| `bench_questions.json` | Canonical 54-task evaluator bank (`T01`–`T54`). Contains private tests and reference solutions. |
| `benchmark_tasks_public.json` | Frozen public manifest documenting the original T01–T30 corpus. |
| `benchmark_verifier_private.json` | Frozen private manifest for T01–T30; not needed for the current suite. |

These files are platform-independent data. Generated runtime toolchains, downloaded repository templates, agent workspaces and results stay outside Git under `.be/` and `bench_results/`; run `.\bench.ps1 -Mode Prepare` to build them on a new computer.

The canonical bank is evaluator-only. Never paste its task objects, tests or reference solutions into a measured agent's prompt or workspace.
