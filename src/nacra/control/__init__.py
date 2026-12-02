"""Control plane: event log, projections, op_id ledger, leases, work items, decisions, journal, HTTP API.

Owner: control. Implements ``EventLog``, ``OpLedger``, ``LeaseManager``, ``ControlAPI`` and ``WorkerAPI``
from :mod:`nacra.core.interfaces`, the FastAPI app serving ``nacra.core.api.ROUTES``, the HTTP client
``nacra.control.client.HttpControlClient`` and the daemon entry point ``nacra.control.daemon:main``.

* :mod:`nacra.control.db`          SQLite (WAL) connection, schema, transactions
* :mod:`nacra.control.eventlog`    append-only, hash-chained event log (``EventLog``)
* :mod:`nacra.control.projector`   projections derived from events (live and rebuild)
* :mod:`nacra.control.oplog`       op_id ledger (``OpLedger``)
* :mod:`nacra.control.leases`      fenced leases (``LeaseManager``)
* :mod:`nacra.control.auth`        tokens, principals, role gates
* :mod:`nacra.control.reconciler`  campaign spec -> trial requests (desired-state diff)
* :mod:`nacra.control.scheduler`   placement for ``lease_trial`` and ``explain_placement``
* :mod:`nacra.control.service`     ``ControlAPI`` + ``WorkerAPI`` bound to one principal
* :mod:`nacra.control.plane`       ``ControlPlane``: shared state, authentication, bootstrap
* :mod:`nacra.control.brief`       the budgeted ``brief``
* :mod:`nacra.control.app`         FastAPI app
* :mod:`nacra.control.client`      ``HttpControlClient``
* :mod:`nacra.control.wiring`      component construction for the daemon
* :mod:`nacra.control.daemon`      ``nacrad``

Heavy modules (FastAPI, httpx) are imported lazily: ``from nacra.control.plane import ControlPlane``.
"""
