"""Trial lease heartbeats (:class:`Heartbeat`).

A background thread renews the trial lease every ``heartbeat_s`` and reports the trial phase (a
phase change is sent at once; the control plane records only changes). Phase changes are queued and
sent oldest first; a change whose renewal failed stays queued and goes out with the next beat, so
every change reaches the control plane in order. :meth:`Heartbeat.flush` sends the queue from the
calling thread (the worker calls it before its terminal write, so no phase arrives after a commit).

Two ways a lease can end for the worker:

* **lost** (definitive): the control plane answers ``LeaseLost`` (expired, cancelled, or a stale
  fencing epoch), or no longer knows the trial or lease. ``on_lost`` runs once, from the heartbeat
  thread; after that the worker makes no further writes for the trial and discards its spool.
* **fenced** (local): no renewal succeeded for a whole lease TTL, because the control plane could
  not be reached. The lease has probably expired, and another worker may run the trial, so
  ``on_fenced`` runs once and the worker stops work that needs a live lease (a running adapter). The
  heartbeat keeps trying: once the control plane answers again, its fencing epochs decide whether
  the worker's writes (a finished result, or a release of the abandoned lease) are still accepted.

The first renewal that succeeds after a failed one calls ``on_reachable``: the control plane answers
again, so the worker retries a pending write (upload, commit, quarantine, release) at once instead
of sleeping out its backoff.

:meth:`Heartbeat.finish` marks the start of the terminal write (commit, quarantine or release):
from then on that write's own answer decides, and a ``LeaseLost`` seen by a heartbeat that raced
past it is ignored quietly.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable

from nacra.core.errors import LeaseLost, NacraError
from nacra.core.interfaces import WorkerAPI
from nacra.core.models import Lease, TrialPhase

__all__ = ["Heartbeat"]

log = logging.getLogger("nacra.worker.heartbeat")


LOST_MESSAGE_MAX = 200
"""Characters of the control plane's ``LeaseLost`` message kept in a lost reason."""


def lost_reason(exc: LeaseLost) -> str:
    """``lease_lost: '<message>'``: the code and the control plane's message (whether the trial was
    cancelled, the lease lapsed and was granted again, ...), bounded and quoted so a log line keeps
    its shape. Before (round 9, C23) a cancel was logged as ``lease lost (lease_lost)``."""
    message = " ".join(str(exc.message).split())[:LOST_MESSAGE_MAX]
    return f"{exc.code}: {message!r}" if message else exc.code


class Heartbeat:
    """Keeps one trial lease alive and notices when it is gone."""

    def __init__(
        self,
        api: WorkerAPI,
        trial_id: str,
        lease: Lease,
        interval_s: float,
        *,
        on_lost: Callable[[str], None] | None = None,
        on_fenced: Callable[[], None] | None = None,
        on_reachable: Callable[[], None] | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if interval_s <= 0:
            raise ValueError("heartbeat interval must be positive")
        self.api = api
        self.trial_id = trial_id
        self.lease = lease
        self.interval_s = interval_s
        self._on_lost = on_lost
        self._on_fenced = on_fenced
        self._on_reachable = on_reachable
        self._monotonic = monotonic
        self.lost = threading.Event()
        self.lost_reason: str | None = None
        self.fenced = threading.Event()
        self._finishing = False
        self._done = False  # refused after finish(): nothing more to send
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._lock = threading.Lock()
        self._send_lock = threading.Lock()  # one sender at a time: the thread or flush()
        self._phase: TrialPhase | None = None
        self._message = ""
        self._pending: list[tuple[TrialPhase, str]] = []  # phase changes not reported yet, in order
        self._last_ok = monotonic()
        self._failing = False  # the last renewal failed transiently
        self.beats = 0
        self._thread = threading.Thread(target=self._loop, name=f"heartbeat-{trial_id}", daemon=True)

    # -------------------------------------------------------------------------------- control
    def start(self) -> Heartbeat:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=max(5.0, self.interval_s))

    @property
    def phase(self) -> TrialPhase | None:
        with self._lock:
            return self._phase

    @property
    def pending(self) -> int:
        """Phase changes not reported yet."""
        with self._lock:
            return len(self._pending)

    def set_phase(self, phase: TrialPhase, message: str = "") -> None:
        """Record the current phase; a change is reported right away, and every change is reported
        (in order) even when several happen between two beats or a beat fails."""
        with self._lock:
            changed = phase != self._phase
            self._phase = phase
            self._message = message[:500]
            if changed:
                self._pending.append((phase, self._message))
        if changed:
            self._wake.set()

    def flush(self) -> bool:
        """Send the queued phase changes now, from the calling thread. Returns whether none is left
        (False after a transient failure: they stay queued for the next beat)."""
        if self.pending == 0:
            return True
        self.beat()
        return self.pending == 0

    def finish(self) -> None:
        """The worker is about to make its terminal write: from now on the answer to that write
        decides, and a ``LeaseLost`` answer to a heartbeat (one that raced past the commit or
        release) only stops the heartbeat, quietly."""
        with self._lock:
            self._finishing = True

    # ---------------------------------------------------------------------------------- beats
    def mark_lost(self, reason: str) -> None:
        """Mark the lease lost (also used by the worker when a write is refused with LeaseLost)."""
        self._mark_lost(reason)

    def _mark_lost(self, reason: str) -> None:
        with self._lock:
            if self.lost.is_set():
                return
            self.lost_reason = reason
            self.lost.set()
        log.warning("trial %s: lease lost (%s); abandoning it", self.trial_id, reason)
        if self._on_lost is not None:
            try:
                self._on_lost(reason)
            except Exception:
                log.exception("trial %s: on_lost callback failed", self.trial_id)

    def _refused(self, reason: str) -> bool:
        """The control plane refused a heartbeat for good. Returns False (stop beating)."""
        with self._lock:
            finishing = self._finishing
        if finishing:
            log.debug("trial %s: heartbeat after the terminal write refused (%s)", self.trial_id, reason)
            self._done = True
            self._stop.set()
            return False
        self._mark_lost(reason)
        return False

    def beat(self) -> bool:
        """Send the queued phase changes (oldest first) and renew once with the current phase.
        Returns False once the lease is lost or the heartbeat was stopped by a refusal."""
        with self._send_lock:
            if self.lost.is_set() or self._done:
                return False
            with self._lock:
                pending = list(self._pending)
                current = (self._phase, self._message)
            sent = 0
            # The last queued change is the current phase: renewing with it reports it.
            for phase, message in pending[:-1]:
                ok = self._renew(phase, message)
                if ok is not True:
                    self._delivered(sent)
                    return ok is None
                sent += 1
            ok = self._renew(*current)
            self._delivered(len(pending) if ok is True else sent)
            return ok is not False

    def _delivered(self, n: int) -> None:
        """Drop the ``n`` oldest queued changes (they reached the control plane)."""
        if n > 0:
            with self._lock:
                del self._pending[:n]

    def _renew(self, phase: TrialPhase | None, message: str) -> bool | None:
        """True: renewed. None: a transient failure (keep trying). False: refused for good."""
        with self._lock:
            lease = self.lease
        try:
            renewed = self.api.heartbeat(self.trial_id, lease.id, lease.epoch, phase, message)
        except LeaseLost as exc:
            return self._refused(lost_reason(exc))
        except NacraError as exc:
            if exc.http_status in (401, 403, 404, 409):
                return self._refused(f"{exc.code}")
            self._transient(exc)
            return None
        except Exception as exc:  # transport errors: keep trying; fence after a whole TTL
            self._transient(exc)
            return None
        with self._lock:
            if renewed.id == lease.id and renewed.epoch == lease.epoch:
                self.lease = renewed
            self._last_ok = self._monotonic()
            self.beats += 1
            recovered, self._failing = self._failing, False
        if recovered:
            log.info("trial %s: the control plane answers heartbeats again", self.trial_id)
            if self._on_reachable is not None:
                try:
                    self._on_reachable()
                except Exception:
                    log.exception("trial %s: on_reachable callback failed", self.trial_id)
        return True

    def _transient(self, exc: BaseException) -> None:
        with self._lock:
            self._failing = True
        elapsed = self._monotonic() - self._last_ok
        log.info(
            "trial %s: heartbeat failed (%s), %.0fs since the last renewal",
            self.trial_id,
            getattr(exc, "code", None) or type(exc).__name__,
            elapsed,
        )
        if elapsed < self.lease.ttl_s or self.fenced.is_set():
            return
        self.fenced.set()
        log.warning(
            "trial %s: no lease renewal for %.0fs (lease TTL %gs); stopping work that needs the lease "
            "and waiting for the control plane to decide",
            self.trial_id,
            elapsed,
            self.lease.ttl_s,
        )
        if self._on_fenced is not None:
            try:
                self._on_fenced()
            except Exception:
                log.exception("trial %s: on_fenced callback failed", self.trial_id)

    def _loop(self) -> None:
        while not self._stop.is_set():
            if not self.beat():
                return
            self._wake.wait(self.interval_s)
            self._wake.clear()
