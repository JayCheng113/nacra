# Nacra build plan v0.1 (owner decisions 2026-11-27)

Brand **Nacra** (a Mendota AI project; named after the river that links the Madison lakes). PyPI distribution, import
package and CLI are all `nacra`; daemon `nacrad` (started by `nacra serve`); worker `nacra worker`; home dir `~/.nacra`. License Apache-2.0. Python >= 3.11, managed with uv.

## Binding amendments to docs/design.md
1. **Policy-neutral core.** The core ships mechanisms only (CEL policy hooks, verdict classes, stop_when, placement
   constraints, approval classes). No thresholds, qualification rules, placement rules or model names are built in.
   Users or their agents write `policies/*.cel` and `campaign.yaml`, changeable through MCP (recorded as events).
   Examples use neutral placeholders (model-a, X, Y). No names of the owner's internal projects, customers, hosts
   or models anywhere in this repo (the internal design reference lives outside the repo).
2. **Accounts are the user's own.** Bring-your-own logins: Claude Code + Claude models with the user's own OAuth
   (`CLAUDE_CODE_OAUTH_TOKEN` or its credentials file), Codex with its own `auth.json`, Gemini CLI / Antigravity with
   their own OAuth files, and API keys for Terminus 2 (Harbor's built-in agent) or any harness via OpenRouter,
   Anthropic, OpenAI, Gemini or an OpenAI-compatible endpoint. Nacra only injects the user's credential into a trial
   safely (tmpfs, read-only, one trial, never logged, never in rollouts) and honours a user-set per-account concurrency.
   No quota rotation or evasion features.
3. GPU-free. Users' own GPU inference is just another OpenAI-compatible endpoint.

## v0.1 scope (this build)
Single process `nacrad` (SQLite WAL) + `nacra` CLI + MCP server + `nacra worker`. Event log with op_id dedupe,
if_version, controller lease, trial leases; task store on a bare git repo (TaskVersion = git tree id, dep_keys,
one-task workspaces, if_base commits); rollout bundles (seekable tar.zst + index, CAS for >=1 MiB files, secret
canary scrub/quarantine) on fs and S3 via OpenDAL; Parquet/DuckDB catalog; CEL policy hooks + verdict state machine;
adapters: `command` (any program writing result.json), `harbor` (pinned version in its own uv venv; agents such as
terminus-2, claude-code); credential leases (bring-your-own); MCP tools: brief, events_wait, controller_acquire,
task_get, workspace_open, workspace_commit, workspace_rebase, campaign_apply (dry_run default), trial_cancel,
explain_placement, results_query, rollout_read, verdict_propose, decision_propose (after the first
dogfooding round also task_list, policy_list, trial_list, rollout_search, controller_release,
workspace_close and journal_append). End-to-end test with a toy task on the command adapter.
Out of scope for v0.1: web UI, LiteLLM virtual keys, NeMo Gym/Inspect adapters, delivery packers, Postgres, installers.

Data formats: development versions do not migrate homes. A change to what stored data means (such as the dep-key
formula) bumps the home format (`HOME_FORMAT` in `nacra.control.db`), and a home of another format is refused at
start; [CHANGELOG.md](../CHANGELOG.md) records each such change and what to do.

## Module ownership (one owner per directory during the parallel phase)
- `src/nacra/core/`     shared types, ids, config, errors (scaffold owns; others read only)
- `src/nacra/control/`  event log, projections, op_id, leases, work items, decisions, journal, HTTP API
- `src/nacra/tasks/`    git-backed task store, versions, dep_keys, workspaces
- `src/nacra/store/`    bundles, CAS, OpenDAL backends, scrubber, catalog
- `src/nacra/policy/`   CEL engine, hooks, verdict state machine, stop_when
- `src/nacra/worker/` + `src/nacra/adapters/`  worker loop, host facts, adapters, credential leases
- `src/nacra/mcp/` + `src/nacra/cli/`  MCP server and CLI
- `tests/<module>/` per owner; `tests/e2e/` integration

## Amendment 4 (owner, 2026-11-27): team-ready from v0.1
Teams of several people, each driving their own agents, must be able to share one control plane.
v0.1 (this build) makes the DATA MODEL team-ready; the team features themselves come in v0.2.
- Every event, lease, work item, workspace, task version, decision, verdict and credential reference records its
  principal: the human (user id) and, when an agent acts, the agent session id and harness, plus the role used.
- Tokens are issued per human (with optional per-agent sub-tokens); nothing assumes a single user or a single owner.
- Credential references are owned by one user and usable only for trials that user launches (no cross-user use).
- Leases and the brief show WHO holds them (user + agent), so agents can see each other's work.
v0.2 team features (out of scope now): projects and members with roles; task review flow (drafts per author ->
review by a different human -> head); per-user quotas and fair-share scheduling on shared workers, personal workers;
separation of duties across people (author != auditor, ratify by project lead); team feed and notifications
(events filtered for me, optional Slack/webhook); invite tokens now, OIDC (GitHub/Google) later.

## Amendment 5 (owner, 2026-11-27): more eval frameworks; generic sandbox runtimes; confidentiality guard
- Adapters beyond Harbor are first-class goals. v0.1 ships `command` (any program that writes result.json) and
  `harbor`; next, in this order: Inspect AI (incl. inspect_evals), NVIDIA NeMo Gym (both directions), the SWE-bench
  family (SWE-bench / SWE-agent / mini-swe-agent), lm-evaluation-harness, lighteval, OpenCompass, EvalScope,
  tau-bench, BrowserGym / WebArena, OSWorld. Each adapter maps the framework's results and errors onto Nacra outcomes.
- Sandboxes are described generically: Docker, Podman or any OCI runtime the user configures. Do not name or
  default to any specific hardened runtime in code, docs, examples or tests.
- Confidentiality: a local pre-commit hook rejects staged additions that match a PRIVATE denylist kept outside the
  repo (path from NACRA_PRIVATE_DENYLIST). The denylist's contents never enter the repo.
