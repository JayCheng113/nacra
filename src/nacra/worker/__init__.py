"""Worker: lease loop, heartbeats, host facts probe, staging, scrub, bundle, upload, commit, prune.

Owner: worker+adapters. Implements ``HostProbe`` and ``CredentialBroker`` from :mod:`nacra.core.interfaces`
and the ``nacra worker`` loop on top of ``WorkerAPI``.

* :mod:`nacra.worker.main`         :func:`run_worker` (the ``nacra worker`` entry point)
* :mod:`nacra.worker.loop`         :class:`Worker` (the pull loop) and :class:`WorkerOptions`
* :mod:`nacra.worker.facts`        :class:`LocalHostProbe` (``HostProbe``)
* :mod:`nacra.worker.credentials`  :class:`LocalCredentialBroker` (``CredentialBroker``, bring your own)
* :mod:`nacra.worker.heartbeat`    trial lease heartbeats and loss detection
* :mod:`nacra.worker.staging`      safe task archive extraction, read-only staging, removal
"""

from nacra.worker.credentials import CredentialUnavailable, KeyringReader, LocalCredentialBroker
from nacra.worker.facts import LocalHostProbe
from nacra.worker.heartbeat import Heartbeat
from nacra.worker.loop import TrialReport, Worker, WorkerAdapterFactory, WorkerOptions
from nacra.worker.main import run_worker

__all__ = [
    "CredentialUnavailable",
    "Heartbeat",
    "KeyringReader",
    "LocalCredentialBroker",
    "LocalHostProbe",
    "TrialReport",
    "Worker",
    "WorkerAdapterFactory",
    "WorkerOptions",
    "run_worker",
]
