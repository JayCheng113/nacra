# Nacra design

Nacra is an open-source, CPU-only control plane for agent evaluation and data generation. It sits
*above* single-trial runners such as Harbor: a
deterministic daemon owns all run state (tasks, trials, rollouts, verdicts and decisions), and
agents (Claude Code, Codex, Gemini CLI, ...) and humans drive it through MCP and a CLI. An agent is
never the controller; it is a client of one.

This document describes the architecture. The v0.1 scope and module ownership are in
[`BUILD_PLAN.md`](BUILD_PLAN.md); the exact contracts are in [`INTERFACES.md`](INTERFACES.md).

## 1. Principles

- **State never lives in an LLM.** Every fact an operator agent needs survives a context reset:
  it lives in an event log and its projections, and agents re-read it through `brief` and
  `events_wait`.
- **Policy-neutral core.** Nacra ships mechanisms: CEL policy hooks, verdict classes, `stop_when`,
  placement constraints and approval classes. It ships no thresholds, qualification rules,
  placement rules or model names. Users (or their agents) write `policies/*.cel` and
  `campaign.yaml`, and can change them through the API; every change is an event. The policies that
  guard agents' own actions (approval, confirm and verdict hooks by default) are written only by
  humans, and the owner of the control host can bind policies to every campaign in `config.yaml`
  (`policies.required`): a spec's author cannot leave them out, a required policy that is not
  defined fails closed, and a policy whose name is listed there (under any hook) is created or
  replaced only by a human owner, so neither an agent nor another user can define or rewrite what a
  required binding enforces.
- **Bring your own accounts.** Users run agents with their own logins and API keys. Nacra only
  injects a user's credential into one trial safely and honours the per-account concurrency the
  user sets. It has no quota-rotation or evasion features.
- **GPU-free.** Model inference is someone else's endpoint; your own vLLM or SGLang server is one
  more OpenAI-compatible route.
- **Adapters, not forks.** Harbor and other engines are wrapped behind a small adapter protocol and
  targeted through their public job-directory and result contracts.
- **Team-ready data.** Every record says which human acted and, when an agent acted for them, which
  agent session and harness. Nothing assumes a single user.

## 2. Architecture

```
 Agents (Claude Code / Codex / Gemini CLI / ...)              Humans
     | MCP: streamable HTTP /mcp, or `nacra mcp` (stdio)        | CLI `nacra` (web UI later)
     v                                                           v
+------------------------------- nacrad (one process, CPU only) --------------------------------+
| Gateway: per-user tokens, op_id dedupe, if_version, dry-run plans, approval classes             |
| Event log (append-only, hash-chained) + projections                 [SQLite WAL]               |
| Reconciler: campaign spec (desired state) -> trials; stop_when                                 |
| Scheduler: CEL placement policies, host slots, account leases                                  |
| Group stats: per-arm verdict counts, user-defined qualify policies                             |
| Audit: verdict state machine, STALE propagation, decisions D-n                                 |
| Task store: bare tasks.git; TaskVersion = git tree id; one-task workspaces                     |
| Rollout catalog: Parquet tables queried with DuckDB                                            |
| Account registry and credential leases (references only)                                      |
| Heartbeats, fenced leases, drain, pause                                                        |
+------------------------------------------------------------------------------------------------+
   ^ workers dial out only (HTTPS long-poll)        | presigned or proxied PUT/GET
   |                                                v
 nacra worker (Linux / macOS / WSL2)          Blob store via OpenDAL (fs, S3-compatible, GCS, ...)
  facts probe (disk kind, fsync p99, cpu, arch, emulation)
  lease -> stage task -> adapter: harbor@version (own uv env) | command
  -> scrub -> bundle -> upload -> commit -> prune
   | model calls
   v
 Providers: Anthropic / OpenAI / Gemini / OpenRouter / any OpenAI-compatible endpoint
```

## 3. Control plane and event log

- **nacrad** is one Python process on SQLite in WAL mode (Postgres later): one write connection,
  and pooled read-only connections so reads never wait for writes. Every mutation follows
  one path: authenticate -> validate -> CEL policy check -> append one hash-chained event and update
  the projections in the same transaction. Projections can be rebuilt from the events; that rebuild
  is a CI test rather than a runtime dependency.
- **Campaigns are desired state in YAML**: a task selector, arms (harness and version, agent, model,
  the launching user's accounts, `k`), policy bindings, user-chosen `params`, a budget and
  `stop_when`. The reconciler converges on the spec, so applying the same spec again does nothing.
- **Safety mechanisms:**
  - A mandatory `op_id` on every mutation, derived from the intent and its inputs, scoped to the
    user and deduplicated for 14 days; a repeat replays the original result.
  - `if_version` for optimistic concurrency on mutable rows.
  - One controller lease per campaign with a fencing epoch: a second session is told who holds it
    and stays read-only.
  - Worker trial leases (TTL about 75 s, heartbeat every 15 s); a stale epoch is rejected, so a host
    that wakes from sleep cannot report twice. After a restart, trial leases get one TTL of grace
    and longer leases (task edits, controllers, work items) the length of the outage. A host
    that stops calling goes offline (not schedulable, flagged in `brief`) until it calls again.
  - Trials that run out of attempts or are quarantined are done (never counted as pending); a
    human or the controller retries them explicitly as a new attempt, keeping the old ones for audit.
  - Plans and approval classes (`auto`, `controller`, `owner`) chosen by the user's approval
    policies. The controller lease holder applies `auto` and `controller` plans alike (nothing
    applies a plan on its own); an `owner` plan needs a human owner's approval first.
- **Agent coordination:** work items with claim leases (a dead agent's item returns to the queue),
  journal notes and checkpoints, and decisions `D-n` that agents propose and humans ratify. Each
  decision can link to the policies it justifies.
- *Design choice:* writing the event and the projection in one transaction gives an audit trail and
  an agent cursor without making event replay a runtime dependency. `nacra events verify` re-checks
  the whole hash chain (after a crash or a restore) and names the first broken seq. A backup takes
  the database first (SQLite's online backup while nacrad runs), then the append-only task store
  and rollout store, so they hold everything the snapshot refers to (README "Backup and restore").
- *Design choice:* Python with uv. Every engine Nacra wraps is Python, uv is needed on every worker
  anyway, and BLAKE3 and seekable zstd already ship wheels.

## 4. Principals, users and tokens

- A **principal** is always a human user, plus the agent session and harness when an agent acts for
  that user, plus the role the token used. It is recorded on every event, lease, work item,
  workspace, task version, decision, verdict and account.
- **Tokens** are issued per user; agents get per-agent sub-tokens of their user. A token minted
  by a capped token (agent or not) is its child: caps count across the whole subtree, and revoking
  a token revokes its subtree. Roles: owner,
  controller, builder, auditor, deliverer, viewer, worker. Several users may hold any role. An agent
  session may revoke only its own token and lists only its own token. The last owner token is
  revoked only with `--force`, and `nacra init --recover-owner` on the control host mints a new
  one, since file access to the home directory is the root of trust.
- **Accounts** belong to one user and are used only for trials that user launched.
- **Hosts** run the trials of the user who registered them, plus those of the users their worker
  lists in `worker.accept_from` (`"*"`: anyone); a trial runs code as the worker's OS user. Draining
  and resuming a host is its user's or a human owner's call. A launcher who wants their trials on
  their own hosts only says so in a placement policy (`host.user == launcher.user`); the core does
  not decide it for them.
- **Campaigns** belong to the user who first applied them; other users control one only as listed
  `members` or as a human owner.
- **Tasks** are shared in v0.1: every builder and owner (agent sessions included) may open a
  workspace on any task and commit to it, and a commit makes every user's dependent evidence STALE.
  `task_import` is human-only. Per-task ownership is not modelled.
- **Owners** may mint tokens for other users (`token create --user`); a holder of such a token acts
  as that user, that user's accounts included. The owner role is trusted with every user.
- **Policies** a user wrote last may be rewritten by that user's agent sessions unless they are
  human-only (`control.human_only_policy_hooks`: approval, confirm and verdict by default) or named
  in `policies.required` (human-only under any hook, and bound to every campaign). A placement guard
  such as `examples/policies/own_hosts_only.cel` holds against the user's own agents only when it is
  required that way.
- **Visibility:** `brief` and lease listings show who holds what (user and agent), so agents working
  for different people can see each other's work.

## 5. Tasks and versions

- **One bare `tasks.git`.** Each task has its own ref (`refs/tasks/<name>/head`, plus drafts). A
  TaskVersion id is the git tree id of the task directory, and the version also records the subtree
  ids of `instruction.md`, `task.toml`, `environment/`, `tests/` and `solution/`, plus `other`: the
  tree of every remaining top-level entry. A tree-identical merge keeps the same id, so its evidence
  survives.
- **Dependency keys.** Each piece of evidence has a `dep_key`, the hash of only the subtrees it
  depends on: oracle = environment + tests + solution; nop = environment + tests; agent trial =
  instruction + environment + tests + task.toml; every kind also depends on `other`. Editing
  `solution/` leaves agent trials valid; editing `tests/` marks exactly the dependent evidence STALE.
  A top-level file outside the named subtrees (such as the program a `command` harness runs) may
  affect any evidence, so changing it marks every kind STALE: stale evidence is re-run rather than
  reported as current. Adding `other` changed every dep key, so homes record a format
  (`meta.home_format`); a home made before it is refused at start with what to do instead of having
  its evidence silently turned STALE (v0.1 migrates no development homes).
- **Workspaces.** A workspace materializes one task directory at `~/.nacra/ws/<id>` under a task
  edit lease. Big files are reflinked from a blob cache where the filesystem supports it, otherwise
  copied (never hardlinked: an in-place edit would change every other copy). A commit requires `if_base == head`; on a mismatch it returns
  a conflict with a three-way preview, and `workspace_rebase` writes conflict markers to resolve (paths git cannot mark keep the workspace's version and are listed as unmerged).
  A workspace whose lease lapsed is announced (`workspace.expired`, `brief`, `ws list`) and keeps its
  files until its holder closes it. Imports respect the same lease and never silently replace a
  workspace commit. The repository is plain git, so it can be pushed for human review and CI.
- *Design choice:* git tree ids instead of a custom Merkle format: diffs and merges come free and
  there is no new format to maintain.

## 6. Rollout storage

- **Format:** one seekable `tar.zst` bundle per trial attempt plus an `index.json` with path, offset,
  size and BLAKE3 digest per file. `result.json` and the trajectory are also stored as small separate
  objects. Files of 1 MiB or more are stored once as content-addressed blobs and referenced from the
  index, which dedupes agent installs and tarballs across trials. Millions of small files become one
  object per trial, and a range read fetches a single file.
- **Write path on the worker:** spool -> scrub -> bundle -> upload (presigned PUT, or proxied through
  nacrad; workers never hold bucket credentials) -> nacrad verifies every digest ->
  `trial.committed` -> only then does the worker prune.
- **Sync compares hash sets, never paths.** Pulling a selection of rollouts is a projection of the
  catalog, so re-downloading what you already have cannot happen by construction.
- **Catalog:** Parquet tables (trials, attempts, verdicts, files) queried with DuckDB locally or
  directly on object storage. They answer most questions without opening a bundle. The catalog is a
  projection: an unreadable part is moved aside, missing trials are re-queued at start, and
  `nacra catalog rebuild` writes it again from the control plane's state.
- **Integrity:** every digest is verified at commit; a committed index is checked against its digest
  whenever it is loaded and whole-member reads against the member digest. A corrupt CAS blob is moved
  to quarantine (never deleted), reported in `brief` with the trials that reference it, and uploaded
  again by the next worker that has it; `nacra store verify` re-checks stored bundles (committed
  and release bundles) on demand.
- **Backends:** Apache OpenDAL (filesystem, S3-compatible stores, GCS, Azure, ...). Tiers are
  declarative: the first hot tier takes writes, reads fall back to the other hot and warm tiers, and
  every call is bounded by the tier's timeout; blob I/O never runs inside a database transaction, so
  a stalled store fails only the uploads and commits that need it. Slow consumer drives are cold
  tier only and receive large roll-up packs (later).
- **Secrets:** credentials live in a tmpfs outside the spool; paths an adapter declares as
  credential paths are excluded; every injected secret is searched as an exact-value canary in raw,
  JSON-escaped, base64, hex, case-changed, UTF-16, UTF-32 and percent-encoded forms, plus
  token-pattern regexes (the user picks the default or extended set, adds patterns and allows known
  false positives in `worker.scrub`). A hit
  quarantines the bundle; it is never uploaded.
- *Design choice:* one bundle per trial plus large-blob dedup instead of chunk-level dedup: less
  dedup, much lower format risk.

## 7. Adapters and harnesses

- **Adapter contract:** a program that speaks JSON-RPC 2.0 over stdio with the methods `describe`,
  `prepare`, `run`, `collect` and `classify`. It runs in a uv environment keyed by its lockfile hash,
  so several harness versions coexist on one host.
- **Harbor** is the primary engine. Each arm pins an exact version; the lock hash is recorded on
  every trial. Version quirks become named, tested staging transforms that are recorded on the
  trial. Harbor's retry and grading signals map onto Nacra's classification.
- **command** covers anything that writes a `result.json`; it is also the adapter used by the
  end-to-end tests.
- **Third-party adapters** are registered per worker (`worker.adapters: {kind: argv}`). Workers
  advertise the kinds and programs they can run, so the scheduler leases each trial only to a worker
  that can run it.
- **Agents under test** are whatever the harness supports (for example terminus-2, claude-code,
  codex, gemini-cli, openhands).
- **Accounts:** Claude Code with the user's own OAuth token or credentials file, Codex with its own
  `auth.json`, Gemini CLI or Antigravity with their own OAuth files, or API keys (Anthropic, OpenAI,
  Gemini, OpenRouter, any OpenAI-compatible endpoint). A credential lease mounts the value
  read-only in a tmpfs for one trial; refreshed files can be written back with compare-and-swap;
  concurrency defaults to 1 per account. Where a provider exposes an identity claim, the worker
  checks it against the registry so a copied token cannot silently use a different account.
- **Quota failures:** `classify` maps rate-limit and usage-limit failures to `infra` with
  reason `quota`, whatever the reward (counting rate-limited passes while retrying rate-limited
  failures would bias pass rates upwards). The trial is requeued and never counted, and the
  account cools down until the parsed reset time.

## 8. Audit and verdicts

- **Outcome and verdict are separate.** The adapter reports an outcome; the audited verdict is one of
  GENUINE_PASS, GENUINE_FAIL, VOID(reason), INFRA(reason), STALE or PENDING. **VOID and INFRA carry no
  reward; it is absent, never 0.** Only a completed run proposes GENUINE_*: a run that timed out or
  was cancelled is PENDING whatever the program reported (its report is kept as data), left to the
  user's confirm or verdict policies or a human.
- **Invariants in code:** overturning a genuine verdict needs a ratified decision; only human owners
  or explicit confirm policies ratify (never an agent session); a human ratifies a named verdict
  (the open proposal must be the one they mean), and a proposal never silently replaces another
  principal's. Separation of duties (nobody ratifies verdicts on a task version they authored) is a
  user verdict policy (`examples/policies/ratify_by_another_user.cel`).
- **Rules are user-written CEL policies.** Each records its hash on every evaluation and can link to
  a decision. The core provides the variables (task labels, host facts, per-arm verdict counts,
  campaign `params`) and the hook points (placement, qualify, verdict, confirm, approval).
  Illustrative shapes, with names and numbers chosen by the user:
  - placement: `!("timing" in task.labels && task.labels.timing == "sensitive") || host.facts.work_disk.kind == "ssd"`
  - qualify: `arm("model-a").genuine_pass_rate <= params.x || arm("model-b").genuine_pass_rate <= params.y`

  These are examples only; a campaign without a qualify policy simply reports per-arm counts.
- **Early stop:** `stop_when: decided` stops a task as soon as the result of the user's own qualify
  policy for it can no longer change, whatever the remaining trials return: the task's queued
  trials are cancelled in every arm and it gets no new ones (it acts per task, never per arm).
- **Test changes:** a change to `tests/` marks dependent counted trials STALE; a replay plan
  (later: `replay_stale`) regrades or reruns them. Exploit checks are work items that only propose.

## 9. MCP interface

Served at `/mcp` (streamable HTTP, official MCP Python SDK) or through the `nacra mcp` stdio shim.
Tool annotations (read-only, destructive, idempotent) are truthful and outputs are structured.

| Tool | Purpose | Guardrail |
|---|---|---|
| `brief(scope, budget_tokens)` | progress, attention items, my and others' leases and work, last checkpoint, cursor | read-only; fits the token budget; items that quote trial or principal text marked untrusted |
| `events_wait(since_seq, kinds, timeout_s<=55, linger_s=0.5)` | long-poll instead of sleep loops; collects the events of `linger_s` after the first | read-only; large events shortened; events carrying text a trial or a principal wrote marked untrusted |
| `task_list(labels)` / `task_get(task, version)` | tasks; one version's subtree ids, labels, decisions, evidence, STALE list | read-only; other principals' decisions marked untrusted |
| `policy_list()` | policies to bind in a spec (name, hook, CEL, fix) | read-only; policies other principals wrote marked untrusted |
| `trial_list(campaign, state, verdict, limit, after)` | compact trial rows (queued ones included), paged | read-only; row and byte caps |
| `controller_acquire(campaign)` / `controller_release` | campaign controller lease plus epoch | a second session gets `campaign_controlled{holder, expires_at, fix}`; another user's campaign needs membership (`core.campaign.owner`) |
| `workspace_open` / `workspace_commit(ws, msg, if_base, op_id)` / `workspace_close` | edit one task; commit returns the evidence it invalidated | task edit lease; conflict on `if_base` mismatch |
| `workspace_rebase(ws, op_id)` | move a workspace onto the head after a conflict; conflicting text files get markers, unmarkable paths keep the workspace's version | task edit lease |
| `campaign_apply(spec, dry_run=true, op_id)` | desired-state diff: new and cancelled trials, approval class | controller lease; dry run by default; lists capped, totals complete; members, loosened guard bindings and, on a guarded campaign, params and budget are a human's (`core.principal.human_only`; a dry run lists them in `human_only`) |
| `trial_cancel(ids, reason, op_id)` | stop trials | campaigns you created or are a member of (`core.campaign.owner`); kills by process group and container label |
| `trial_retry(ids, reason, quarantined, op_id)` | requeue failed trials (and committed ones classified infra) on their planned task version once a cause outside the task is fixed (a task fix needs a new plan) | controller lease and campaign membership (`core.campaign.owner`); quarantined ones only with `quarantined=true` |
| `explain_placement(trial or request)` | per host: state, last contact, eligible or not, violated policies, score; the host it would choose and, for a trial that ran, where | read-only |
| `results_query(sql)` | DuckDB over catalog views | read-only; row, byte and time caps; always marked untrusted |
| `rollout_read(trial, path, offset, limit, attempt)` / `rollout_search(trial, path, pattern, attempt)` | range read and literal line search in a bundle file (default: the committed bundle, else the newest ended attempt's) | wrapped as untrusted; size caps |
| `verdict_propose(trial, verdict, reason, evidence, op_id, supersedes)` | audit | forbidden transitions return `policy_denied{rule, fix}`; replacing another principal's open proposal needs `supersedes` |
| `decision_propose(text, scope, links)` | propose a decision D-n | ratification is never exposed to agents; the scope names an applied campaign or an existing task, and trial and decision links must exist |
| `journal_append(text, kind, campaign)` | notes and checkpoints for successors | secret-shaped text refused; a campaign's journal needs membership (`core.campaign.owner`) |

The tool list is a convenience, not the boundary: `tools/list` shows a caller only the tools its
role may call, and an agent's sub-token can call every HTTP route its role allows, so the control
plane enforces the role table and the human-only checks (ratify, approve,
pause, accounts, users and tokens, guard-policy writes) on every route.

Universal rules: every mutation needs an `op_id` (the server warns when it lacks an intent prefix);
there is no shell tool and no tool returns a secret; every call is an event with its principal;
every result is bounded (`limits.mcp_result_max_bytes`) and `tools/list` stays small (short
descriptions, slim output schemas); `pause` is human-only. An agent's session is its sub-token
(`ses_<ULID of the token>`, or an `X-Nacra-Session` bound to that token), so a reconnect keeps its
leases and op_ids and no other token can act under it. `AGENTS.md` teaches agents the protocol: start
with `brief`, use `events_wait` instead of sleep, derive op_ids from intent, edit only inside
workspaces.

## 10. Deployment

The only prerequisite is uv, plus Docker (or another container runtime) on hosts that run trials.

- **Laptop, all in one:** `uv tool install nacra && nacra init && nacra serve` starts nacrad on
  127.0.0.1 with SQLite and a local store and prints the MCP hookup line. Mac workers use a local
  Docker runtime and are best tagged `profile=dev`; emulated architectures are flagged in host
  facts.
- **Windows:** the control plane, CLI and MCP run natively; workers that run container tasks run in
  WSL2.
- **Server control plane** (recommended so a sleeping laptop stalls nothing): run nacrad behind a
  TLS reverse proxy (container image or systemd unit later).
- **Any worker:** `nacra --url https://cp.example.org worker --work-dir /mnt/ssd/nacra` (`--url` is a
  global option, or set `NACRA_URL`) with a worker token in `--token-file` or `NACRA_TOKEN`. Workers
  only dial out, so NAT and campus firewalls are fine.
- **Hooking up agents** (each with its own sub-token from `nacra token create --agent ...`;
  `nacra hookup` prints every snippet):
  - Claude Code: `claude mcp add --transport http nacra https://cp.example.org/mcp --header "Authorization: Bearer $(cat ~/.nacra/agents/claude-code.token)"`
  - Codex: an `[mcp_servers.nacra]` entry in `~/.codex/config.toml`
  - Gemini CLI: `mcpServers.nacra.httpUrl` in its settings
  - Antigravity CLI: a stdio `command` entry (`nacra --url ... mcp --harness antigravity
    --token-file ...`) in `~/.gemini/config/mcp_config.json`; it does not take `httpUrl`

## 11. Roadmap

- **v0.1 (this build):** nacrad (SQLite WAL) + CLI + MCP server + worker; event log with op_id dedupe,
  `if_version`, controller and trial leases; git task store with dep keys and workspaces; bundles
  with CAS and secret scrubbing on fs and S3 via OpenDAL; Parquet/DuckDB catalog; CEL policy hooks and
  the verdict state machine; `command` and `harbor` adapters; bring-your-own credential leases; the
  MCP tools above; a team-ready data model; an end-to-end test on the `command` adapter.
- **v0.2: teams and safe multi-agent operation.** Projects and members with roles; a task review flow
  (drafts per author, review by a different person, then head); per-user quotas and fair-share
  scheduling on shared workers, personal workers; separation of duties across people; a team feed
  and notifications; invite tokens, then OIDC sign-in. Also replay plans for STALE evidence, ad-hoc
  trial plans, a minimal web UI for approvals, database replication for point-in-time recovery, cold
  storage tiers, and garbage collection through approved plans.
- **v1.0: delivery, data and ecosystem.** Deterministic delivery packers with a preflight variance
  matrix and an external-id ledger (sinks as plugins); dataset export (ATIF, JSONL, Parquet) with
  pass@k and group statistics; optional metering gateway with virtual keys; NeMo Gym and Inspect
  adapters; contract tests across harness versions; build-once environment images pulled by digest;
  Postgres; installers; a fuller plugin SDK (a one-file adapter SDK with no dependencies and
  JSON Schemas of the adapter protocol ship already: `nacra.sdk`).

## 12. Risks and trade-offs

- **Scope creep.** One process on SQLite, a reconciler limited to trials, no workflow engine; each
  feature must replace a manual step.
- **Overlap with upstream.** Harbor moves fast. Nacra targets its job-dir contract through adapters
  and contributes upstream what belongs there.
- **Provider terms.** Running the official CLI with your own login is the defensible path; rotating
  many consumer accounts to stretch quota is not supported. Prefer API keys, enterprise plans or
  OpenRouter for scale.
- **Secret leakage.** Scanners miss transformed echoes of a token (reversed, split, re-encoded beyond
  base64, hex and letter case), so real keys stay off workers where possible, values live in tmpfs,
  canaries are checked, and quarantine is the default.
- **Prompt injection** from adversarial trajectories into operator agents: rollout content, query
  results, and events, brief items, decisions and policies that hold text a trial or another
  principal wrote (outcome errors, reasons, notes, decisions, work items, policy fixes), are marked
  untrusted (brief quotes such text after its own words), a policy's fix in a denial names its
  writer, no tool executes rollout content, approvals gate risky changes, and auditors propose but
  never ratify.
- **Single point of failure** (SQLite on one machine): leases get grace after a restart, workers
  keep finished results and retry their upload and commit through store and control-plane
  outages (`worker.result_retry_s`), and replication and Postgres come later.
- **Noisy performance probes:** repeated probes with hysteresis and a facts snapshot on every trial.
- **"Runs everywhere" is not "runs every task everywhere":** Mac and Windows workers are dev-class;
  timing-sensitive tasks belong on Linux hosts whose facts match the user's placement policies.
- **MCP usability:** a small tool set, a budgeted `brief`, and every denial names the rule and the fix
  so agents do not route around policy.
