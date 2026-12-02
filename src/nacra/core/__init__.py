"""Shared core of Nacra: ids, models, config, errors, wire contracts and module interfaces.

Owned by the scaffold; every other module imports from here and never from each other's internals.

* :mod:`nacra.core.ids`          ULID entity ids, op_id helpers, BLAKE3 digests, canonical JSON
* :mod:`nacra.core.clock`        UTC time helpers and a fake clock for tests
* :mod:`nacra.core.errors`       error classes with stable codes and a wire form
* :mod:`nacra.core.types`        base models and annotated field types
* :mod:`nacra.core.models`       domain models (tasks, trials, verdicts, leases, events, ...)
* :mod:`nacra.core.events`       event kind catalog
* :mod:`nacra.core.bundle`       rollout bundle format and blob key layout
* :mod:`nacra.core.adapter_rpc`  adapter JSON-RPC protocol ``nacra-adapter/1``
* :mod:`nacra.core.api`          HTTP request/response models, route table, MCP tool list
* :mod:`nacra.core.config`       home directory and configuration loading
* :mod:`nacra.core.secrets`      the canary type (the only in-memory holder of secret values)
* :mod:`nacra.core.interfaces`   Protocols for each module's public surface
"""
