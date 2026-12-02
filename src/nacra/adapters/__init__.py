"""Adapters: the ``command`` adapter (in-process) and the ``harbor`` adapter (JSON-RPC subprocess
running a pinned Harbor version from its own uv environment), speaking ``nacra-adapter/1``
(:mod:`nacra.core.adapter_rpc`).

Owner: worker+adapters. Implements ``Adapter`` and ``AdapterFactory`` from :mod:`nacra.core.interfaces`.

* :mod:`nacra.adapters.factory`     :class:`DefaultAdapterFactory` (kind -> adapter)
* :mod:`nacra.adapters.command`     :class:`CommandAdapter` (any program writing ``result.json``)
* :mod:`nacra.adapters.harbor`      ``HarborAdapter`` and its program entry point
* :mod:`nacra.adapters.harbor_env`  pinned Harbor environments keyed by lock hash
* :mod:`nacra.adapters.rpc`         JSON-RPC server (adapter programs) and :class:`SubprocessAdapter`
* :mod:`nacra.adapters.quota`       quota / usage-limit recognition and reset-time parsing
* :mod:`nacra.adapters.transforms`  named, verified staging transforms
* :mod:`nacra.adapters.process`     process-group ownership and label-based container cleanup
"""

from nacra.adapters.base import AdapterError, passthrough_env, trial_env
from nacra.adapters.command import CommandAdapter
from nacra.adapters.factory import DefaultAdapterFactory
from nacra.adapters.process import ContainerReaper, ManagedProcess, trial_labels
from nacra.adapters.rpc import RpcTimeouts, SubprocessAdapter, serve_stdio

__all__ = [
    "AdapterError",
    "CommandAdapter",
    "ContainerReaper",
    "DefaultAdapterFactory",
    "ManagedProcess",
    "RpcTimeouts",
    "SubprocessAdapter",
    "passthrough_env",
    "serve_stdio",
    "trial_env",
    "trial_labels",
]
