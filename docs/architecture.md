# Nacra 架构说明 · Architecture Overview

> **一句话**：Nacra 是一个开源、纯 CPU 的控制平面，用来跑**评测**和**造数据（rollout）**。状态由一个确定性的服务（`nacrad`）掌握，人和 AI agent 都通过 **MCP** 或命令行来操作它，**LLM 永远不当控制器**。
>
> **In one line**: Nacra is an open-source, CPU-only control plane for **evaluation** and **rollout / data generation**. A deterministic service (`nacrad`) owns all state; humans and AI agents drive it through **MCP** or the CLI, and **an LLM is never the controller**.

名字来自 Nacra 河，它把麦迪逊的几个湖串成一条链，就像数据在 pipeline 里一站一站流过去。
*Named after the Nacra River, which links the Madison lakes into one chain, the way data flows stage by stage through the pipeline.*

---

## 1. 总体架构 · Overall architecture

![Nacra 架构 · Architecture](architecture.png)

编号对应 · Numbered parts: ① 控制面 Control plane · ② 评测与审计 Eval & audit · ③ 执行机器 Workers · ④ 模型 Models · ⑤ 环境 Environments · ⑥ 数据集与交付 Datasets & delivery.

下面是可交互的 Mermaid 版本 · Interactive Mermaid version below:

```mermaid
flowchart TB
    subgraph CLIENTS["使用者 · Clients"]
        A1["AI agents<br/>Claude Code / Codex / Gemini CLI …"]
        H1["人 · Humans<br/>CLI <code>nacra</code> / 审批 · approvals"]
    end

    subgraph CP["控制面 nacrad · Control plane (CPU only, one process)"]
        GW["网关 · Gateway<br/>身份与角色 token · identity & role tokens<br/>op_id 去重 · dedupe · dry-run · 审批 · approvals"]
        EV["事件日志 + 投影 · Event log + projections<br/>SQLite WAL → 备份 · replica (S3)"]
        RC["对账器 · Reconciler<br/>期望状态 → 试验 · desired state → trials"]
        SC["调度器 · Scheduler<br/>放置策略 · placement policies · 租约 · leases"]
        PO["策略引擎 · Policy engine (CEL)<br/>用户自己写规则 · user-written rules"]
        AU["审计 · Audit<br/>判定状态机 · verdict state machine · 重放 · replays"]
        TS["任务库 · Task store<br/>git tree id 版本 · versions · 单任务工作区 · one-task workspaces"]
        CAT["Rollout 目录 · Catalog<br/>Parquet + DuckDB"]
        CRED["凭证代理 · Credential broker<br/>用户自己的账号 · bring-your-own accounts"]
    end

    subgraph WORKERS["执行机器 · Workers (laptop / VPS / bare metal / cloud)"]
        W1["nacra worker<br/>机器探测 · host facts → 领租约 · lease<br/>→ 准备任务 · stage → 运行 · run<br/>→ 脱敏 · scrub → 打包 · bundle → 上传 · upload"]
        AD["适配器 · Adapters<br/>Harbor@版本 · version / Inspect / NeMo Gym / command"]
        SB["沙箱 · Sandboxes<br/>Docker / Podman"]
    end

    subgraph STORAGE["存储 · Storage (pluggable via OpenDAL)"]
        HOT["热/温层 · Hot / warm<br/>本地盘 · local disk / S3 / R2 / B2"]
        COLD["冷层 · Cold<br/>Google Drive / Dropbox / SFTP"]
        REG["镜像仓库 · Image registry<br/>按内容哈希 · by digest"]
    end

    subgraph MODELS["模型 · Models (no GPU inside Nacra)"]
        API["API：OpenRouter / Anthropic / OpenAI / Gemini"]
        SUB["订阅登录 · Subscription logins<br/>用户自己的 OAuth · user's own OAuth"]
        OWN["自建端点 · Your own endpoint<br/>vLLM / SGLang / Ollama (OpenAI-compatible)"]
    end

    A1 -- "MCP" --> GW
    H1 -- "CLI / HTTP" --> GW
    GW --> EV
    EV --- RC & SC & PO & AU & TS & CAT & CRED
    W1 -- "只向外连接 · dial out only (HTTPS)" --> GW
    W1 --> AD --> SB
    W1 -- "预签名上传 · presigned upload" --> HOT
    HOT -- "合包下沉 · roll-up packs" --> COLD
    SB -- "按 digest 拉取 · pull by digest" --> REG
    SB -- "模型调用 · model calls" --> API & SUB & OWN
    CAT -.-> HOT
```

**终端里看不到图时 · Plain-text version:**

```
 AI agents (MCP)          人 Humans (CLI / 审批 approvals)
        │                         │
        ▼                         ▼
┌──────────── nacrad 控制面 · Control plane（纯 CPU · CPU only）────────────┐
│ 网关 Gateway：身份 identity · 角色 roles · op_id · dry-run · 审批 approvals │
│ 事件日志 Event log + 投影 projections（SQLite → 备份 replica）             │
│ 对账器 Reconciler · 调度器 Scheduler · 策略 Policies (CEL, 用户自写)         │
│ 审计 Audit · 任务库 Task store (git tree id) · 目录 Catalog (DuckDB)        │
│ 凭证代理 Credential broker（用户自己的账号 · bring-your-own）               │
└───────────────────────────────▲───────────────────────────────────────────┘
                                │ worker 只向外连接 · workers dial out only
        ┌───────────────────────┴───────────────────────┐
        │ nacra worker（笔记本/VPS/服务器/云 laptop/VPS/server/cloud）│
        │ 探测 probe → 租约 lease → 准备 stage → 运行 run → 脱敏 scrub │
        │ → 打包 bundle → 上传 upload → 确认 commit → 清理 prune       │
        │ 适配器 Adapters: Harbor@版本 · Inspect* · NeMo Gym* · command   │
        └───────┬──────────────────────────┬───────────────────────┘
                ▼                          ▼
   存储 Storage（OpenDAL）           模型 Models（Nacra 内无 GPU · no GPU）
   热 hot: 本地 local / S3          API: OpenRouter / Anthropic / OpenAI / Gemini
   冷 cold: Drive / Dropbox         订阅 Subscriptions: 用户自己的 OAuth · own OAuth
   镜像 Images: 按 digest           自建 Own: vLLM / SGLang / Ollama
```
\* 计划中 · planned

---

## 2. 一次试验的生命周期 · Lifecycle of one trial

```mermaid
sequenceDiagram
    autonumber
    participant AG as Agent / 人 Human
    participant CP as nacrad 控制面
    participant WK as nacra worker
    participant AD as 适配器 Adapter (Harbor)
    participant ST as 存储 Storage

    AG->>CP: campaign_apply(spec, dry_run=true) 先看计划 · preview the plan
    CP-->>AG: 将新增的试验、成本、审批级别 · new trials, cost, approval class
    AG->>CP: campaign_apply(spec, op_id) 正式提交 · apply
    CP->>CP: 对账器生成试验，策略决定放置 · reconciler creates trials, policies decide placement
    WK->>CP: 领取试验租约 · lease a trial (heartbeat 15 s)
    CP-->>WK: 任务版本 + 一次性凭证 · task version + one-trial credential
    WK->>AD: prepare / run（固定版本 · pinned version）
    AD-->>WK: result.json + 轨迹 · trajectory
    WK->>WK: 脱敏扫描（命中即隔离）· scrub (quarantine on a hit)
    WK->>ST: 上传 bundle · upload (presigned)
    WK->>CP: 提交结果 · commit (digest verified)
    CP->>CP: 写入目录，判定 PENDING · catalog row, verdict PENDING
    AG->>CP: events_wait / brief 看进度 · follow progress
    AG->>CP: verdict_propose(...) 审计提议 · audit proposal
    CP-->>AG: 人批准后生效 · takes effect once a human ratifies
```

要点 · Key points:
- **中途断线不怕**：agent 掉线、上下文被压缩、机器重启，状态都在控制面里；用同一个 `op_id` 重试不会产生重复试验。
  *Crashes are safe: state lives in the control plane, and retrying with the same `op_id` never duplicates a trial.*
- **worker 不持有存储密钥**，只拿预签名的上传地址；**模型凭证只给这一次试验**，用完即删，不进日志、不进 rollout。
  *Workers hold no storage keys, only presigned URLs; a model credential is lent to one trial only and never logged or stored.*

---

## 3. 数据血缘 · Data lineage

```mermaid
flowchart LR
    TV["任务版本 · Task version<br/>git tree id"] --> IMG["环境镜像 · Environment image<br/>按 env 子树构建 · built per env subtree"]
    TV --> TR["试验 · Trial<br/>arm = harness + 模型 model + 账号 account"]
    IMG --> TR
    TR --> RB["Rollout bundle<br/>tar.zst + 索引 · index"]
    RB --> GR["评分 · Grade<br/>result / reward"]
    GR --> VD["判定 · Verdict<br/>GENUINE_PASS / GENUINE_FAIL / VOID / INFRA / STALE"]
    VD --> DS["数据集 · Dataset<br/>ATIF / JSONL / Parquet / HF"]
    TV -. "测试变了 → 依赖它的判定变 STALE · tests changed → dependent verdicts go STALE" .-> VD
```

- **任务版本 = 任务目录的 git tree id**：内容不变，版本号就不变。
  *A task version is the git tree id of the task directory, so identical content always has the same id.*
- **证据只依赖它用到的部分**：改了参考解不影响 agent 试验；改了测试，只有依赖测试的结果被标成 STALE 并安排重放。
  *Evidence depends only on the parts it uses: editing the reference solution keeps agent trials valid; editing tests marks only dependent results STALE.*
- **VOID 和 INFRA 不计分**（不是 0 分）。*VOID and INFRA carry no reward (they are not zero).*

---

## 4. 团队协作 · Team collaboration

```mermaid
flowchart TB
    subgraph TEAM["团队 · Team"]
        U1["Alice + 她的 Claude Code<br/>Alice + her Claude Code"]
        U2["Bob + 他的 Codex<br/>Bob + his Codex"]
        U3["Carol + 她的 Gemini CLI<br/>Carol + her Gemini CLI"]
    end
    CP["共享控制面 · Shared control plane (nacrad on a VPS)"]
    U1 -- "个人 token · personal token" --> CP
    U2 -- "个人 token · personal token" --> CP
    U3 -- "个人 token · personal token" --> CP
    CP --- L1["campaign 控制器租约：一次只有一个 · one controller per campaign"]
    CP --- L2["任务编辑租约 + 冲突预览 · task edit lease + conflict preview"]
    CP --- L3["凭证只属于本人 · credentials belong to their owner"]
    CP --- L4["审核：作者 ≠ 审核人 · review: author ≠ reviewer"]
    CP --- POOL["共享 / 个人 worker · shared or personal workers<br/>按人配额 · per-user quotas"]
```

- 每个操作都记录"**谁 + 哪个 agent 会话**"，`brief` 能看到别人正拿着哪些租约、在跑什么。
  *Every action records who and which agent session; `brief` shows others' leases and running work.*
- 两个 agent 不会同时派发同一个 campaign，也不会同时改同一个任务。
  *Two agents can never dispatch the same campaign or edit the same task at once.*
- 谁发起试验就用谁的账号；团队可以另设共享 API key 和预算。
  *Trials run on the launcher's own account; a team may add shared API keys with budgets.*

---

## 5. 组件一览 · Components

| 组件 · Component | 作用 · What it does |
|---|---|
| `nacrad` 控制面 · control plane | 唯一的状态来源：事件日志、租约、调度、策略、审计、目录。*The single source of truth: events, leases, scheduling, policies, audit, catalog.* |
| `nacra` CLI | 人用的命令：`nacra up / serve / worker join / mcp / query / approve / pause`。*Human commands.* |
| MCP 接口 · MCP server | 给 agent 的工具：`brief`、`events_wait`、`campaign_apply`、`results_query`、`rollout_read`、`verdict_propose` 等。所有改动要带 `op_id`；没有 shell 工具；批准权不开放给 agent。*Agent tools; every mutation needs an `op_id`; no shell tool; ratification is never exposed to agents.* |
| `nacra worker` | 在任意机器上跑试验，只向外连，所以 NAT 和防火墙后面也能用。*Runs trials anywhere and only dials out, so it works behind NAT and firewalls.* |
| 适配器 · Adapters | Harbor（可固定版本）、通用 command，计划支持 NeMo Gym、Inspect。*Harbor (pinned versions), generic command; NeMo Gym and Inspect planned.* |
| 任务库 · Task store | 一个 bare git 仓库，单任务工作区，不再需要每个任务一个完整 worktree。*One bare git repo with one-task workspaces instead of a full worktree per task.* |
| Rollout 存储 · Rollout store | 每个试验一个 `tar.zst` 包，大文件按内容去重，按哈希同步，可接 S3/Drive/Dropbox。*One bundle per trial, large files deduplicated, hash-based sync, pluggable backends.* |
| 策略引擎 · Policy engine | **不内置任何规则**，达标规则、放置规则都由用户或其 agent 自己写（CEL）。*Ships no rules; users or their agents write them in CEL.* |
| 凭证代理 · Credential broker | 用户自己的订阅登录或 API key，只借给一次试验，用完即删。*The user's own logins or API keys, lent to one trial and removed afterwards.* |

---

## 6. 设计原则 · Design principles

1. **状态不在 LLM 里** · *State never lives in an LLM.* Agent 是客户端，不是控制器。
2. **策略中立** · *Policy-neutral.* 框架只提供机制，规则和门槛由用户定。
3. **自带账号** · *Bring your own accounts.* 用自己的 OAuth（如 Claude Code + Claude）或 API key（如 Terminus 2 + OpenRouter），不做额度轮换。
4. **不碰 GPU** · *GPU-free.* 自己的推理服务只是一个 OpenAI 兼容的端点。
5. **只做适配，不 fork** · *Adapters, not forks.* 复用 Harbor、NeMo Gym、Inspect。
6. **到处都能装** · *Runs anywhere.* Mac、Windows（worker 在 WSL2）、任何 VPS，一条命令。

---

## 7. 部署 · Deployment

| 场景 · Scenario | 命令 · Command |
|---|---|
| 单机试用 · Try it on one machine | `uv tool install nacra && nacra up` |
| 团队控制面 · Team control plane (VPS) | `nacra serve`，前面放一个你配置的 TLS 反向代理 · behind a TLS reverse proxy you configure（nacrad 本身只讲 HTTP · nacrad itself speaks plain HTTP） |
| 加入一台执行机器 · Add a worker | `nacra --url https://cp.example.org worker join --token-file … --work-dir /mnt/ssd/nacra` |
| 接入 Claude Code · Connect Claude Code | `claude mcp add --transport http nacra https://cp.example.org/mcp --header "Authorization: Bearer $NACRA_TOKEN"` |

---

## 8. 术语 · Glossary

| 中文 | English | 含义 · Meaning |
|---|---|---|
| 试验 | Trial | 一个 agent 在一个任务版本上跑一次。*One agent run on one task version.* |
| Arm | Arm | 一组试验配置：harness + 模型 + 账号 + 次数。*A trial configuration: harness, model, account, count.* |
| Campaign | Campaign | 一批任务 × 若干 arm 的期望状态。*Desired state: tasks × arms.* |
| 租约 | Lease | 有时限的独占权（控制器、试验、编辑）。*A time-limited exclusive right.* |
| 判定 | Verdict | 审计后的结论（真通过、真失败、作废……）。*The audited outcome.* |
| 策略 | Policy | 用户写的 CEL 规则（放置、达标、审批）。*A user-written CEL rule.* |
| Bundle | Bundle | 一个试验的全部 rollout 打成的包。*All of one trial's rollout files in one archive.* |
