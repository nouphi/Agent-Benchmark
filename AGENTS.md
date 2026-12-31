# Windows CLI benchmark

Work from this checkout’s root in PowerShell. These instructions are for the benchmark operator. Keep them out of the workspaces and prompts given to the agents being measured.

## Choose a repository skill

| Request | Skill | Example request |
|---|---|---|
| Prepare, plan, test, run or audit a batch | [`$run-agent-benchmark`](.agents/skills/run-agent-benchmark/SKILL.md) | “Plan the full suite and run T11 and T31 with both clients on the mock backend.” |
| Point to a different checkout or replace a client with another CLI | [`$change-benchmark-agent`](.agents/skills/change-benchmark-agent/SKILL.md) | “Replace Nouphi with the CLI at the supplied path, keep Kimix middle and verify both clients locally.” |

Read the matching `SKILL.md` directly if skill discovery is unavailable. [README.md](README.md) lists the host dependencies, task families and artifacts. Keep the skills, README and examples consistent with changes to the commands or the default pair.

## Entrypoints and ownership

* `run_all_bench.py` compares the profiles selected in [benchmark.toml](benchmark.toml) and optional ignored `benchmark.local.toml`. The default pair is `kimix` and `nouphi`. Pass `-Config` or `--config` to use another operator file. Use the installed Kimix virtual environment and the Release net11.0 Nouphi Dev CLI in place. Keep adapter changes in this repository.
* Kimix has two roles. Even when replacing its client, keep one independent loopback Kimix middle process with analyzer and complete session stream logging. Never give clients the real provider credentials. The operator loads the real upstream for the recorder from `paths.provider_config`. Use `--mock-backend` for integration tests. A dry run only writes a plan.
* The only live task bank is the split tree under bench_cases/bank/: metadata.json plus cases/<category>/<task-id>/{question,answer,verify_gate}.json. T01–T30 preserve the imported suite. T31–T54 are original multi-file CLI projects. The old public/private manifests, reference verifier and research notes describe the source corpus only. Keep any local reports private from measured agents.
* All 54 problems are single-turn. Only send task.prompt and materialize the clean task workspace. Keep the task bank, verification data, gold solutions, patches and evaluator artifacts out of agent messages and workspaces. Do not expose API keys in diagnostics or commits.
* All generated state belongs in this checkout. Never use an old batch directory, an external environment root, or a system-wide process sweep. Do not modify operating system settings. Run one batch or preparation process at a time.
* Keep issue plans and per-session evidence away from measured clients. Preserve the Git discovery ceiling and the empty project marker outside each task tree. The evaluator-only bank lives in tracked `bench_cases/bank/` so checkouts are portable across computers and platforms; keep it out of agent messages and workspaces and never copy it into measured clients. Generated toolchains, templates and results under `.be/` and `bench_results/` remain machine-local and ignored. A new checkout gets the bench cases from Git, then rebuilds local toolchains with Prepare.

## Run and review

1. Use `.\bench.ps1 -Mode Plan` for a no-launch check. Use `Prepare` for first installation or repair and `Preflight` for offline rechecks after task or runtime changes. Require a reference pass and an untouched failure. A current full one-seed plan has 108 rows, 104 runnable. T01 and T08 fail reference checks on this host.
2. Preparation and non-dry runs take an exclusive lock and reset `workspaces` and `tmp` under the configured environment root before and after use. For manual cleanup use `python reset_env.py`. Preserve toolchains, templates, Maven cache and finished results.
3. Use `.\bench.ps1 -Mode Verify` after runner changes. Exercise both clients with `Mock` before using a new checkout. Require a successful native shell command, a follow-up model turn, unique sessions and complete logs. Run `Real` only for a requested paid comparison.
4. Grade offline after all agents exit, using only allowlisted candidate source in fresh verifier directories. Require a passing batch audit. A full one-seed run currently yields 52 completions per client and four environment skips. Separate failed grades from infrastructure errors.
5. Compare pass rates and token costs only for audited real runs paired by task and seed. Count prompt plus completion once. Cache reads are inside prompt tokens. Reasoning tokens are inside completion tokens.

## Isolation limits

Windows Job Objects, exclusive evaluator file handles, isolated profiles, offline package settings and fresh workspaces guard against stale state and ordinary file access. They do not provide an OS sandbox or network firewall. Do not run adversarial code under a trusted account. Keep previous result archives private.
