# Changelog

All notable changes to **Nacra** are documented in this file.

## [0.1.0] - Initial Open-Source Release

### Added
- Deterministic, single-process control plane (`nacrad`) backed by SQLite WAL and an append-only, BLAKE3 hash-chained event log.
- Dual control surfaces: `nacra` CLI / `/v1` HTTP API for human operators and a compact, role-filtered 22-tool MCP interface (`/mcp` + stdio shim) for AI coding agents, with 10 human-only ratification and approval gates.
- Policy-neutral [CEL](https://cel.dev) engine (`placement`, `qualification`, `confirm`, `audit`, `verdict`, `approval`) with bounded, fail-closed execution.
- Six-state verdict machine (`GENUINE_PASS`, `GENUINE_FAIL`, `PENDING`, `VOID`, `INFRA`, `STALE`) enforcing `reward = None` on non-genuine states.
- Bare-Git task store with six-subtree dependency hashing for targeted `STALE` invalidation.
- Dial-out workers (`nacra worker`) with fenced leases, `tmpfs` credential isolation, multi-encoding secret-canary scrubbing, and seekable `tar.zst` + BLAKE3 CAS rollout bundles over Apache OpenDAL.
- Rebuildable Parquet / DuckDB SQL analytics catalog (`nacra query`).
- Native built-in JSON-RPC 2.0 adapters for **Harbor**, **OpenEnv**, **NVIDIA NeMo Gym**, and **Command**, plus a 294-LOC zero-dependency Python SDK (`nacra.sdk`).
