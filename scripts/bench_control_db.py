"""Micro-benchmark of the control plane's SQLite and catalog paths (in-process, no HTTP).

Run from a source checkout::

    uv run python scripts/bench_control_db.py            # every scenario, default sizes
    uv run python scripts/bench_control_db.py --trials 500 --scenarios write,reads

It uses the control-plane test fakes (``tests/control/control_fakes.py``) for the task store, policy
engine, verdict machine and blob store, a real :class:`~nacra.control.db.Database` in a temporary
home, and (for ``query``) a real :class:`~nacra.store.catalog.ParquetCatalog`. Scenarios:

``write``       trials per second through lease -> 7 phase heartbeats -> upload -> commit, and the
                events and SQLite commits (write transactions) per trial.
``reads``       latency of ``campaign_get``, ``campaign_list``, ``trial_list`` (default and largest
                page) and ``brief`` on a campaign of ``--trials`` trials and ``--plans`` stored dry-run
                plans, and how many ``Trial`` JSON documents each call parses.
``contention``  write throughput while ``--readers`` threads loop over the read calls above.
``query``       ``results_query`` latency of a small query, repeated, on the catalog of those trials.
``rss``         resident memory before and after ``--rss-rounds`` rounds of ``--rss-seconds`` in which
                ``--rss-threads`` threads (8; nacrad serves requests on up to 256) loop over the read
                calls (and ``results_query`` with the Parquet catalog), while one writer commits
                trials (``--rss-write-pause-ms`` between them; negative: no writer). Each round
                reports where the memory is (:func:`memory`): RSS and its high-water mark, anonymous
                and file-backed RSS, the Python heap (``tracemalloc`` with ``--rss-tracemalloc``,
                else the allocated block count), glibc malloc's in-use and free-but-held bytes and
                its arenas, and threads. It is a soak check, not a gate: compare the rounds (and runs
                with ``MALLOC_ARENA_MAX=2`` in the environment) on the same host.
``unplaceable`` the cost of lease polls while higher-priority campaigns hold ``--unplaceable``
                queued trials that no host can run (a placement policy that is false) and as many
                that a token cap holds back (``max_concurrent_trials`` 0): milliseconds, trial
                parses and placement policy evaluations per scan, and the rate of a placeable
                campaign behind them (``--victims`` trials) against the same campaign without them.

Numbers depend on the machine; compare runs on the same host. The temporary home is in the system
temp dir unless ``--dir`` puts it elsewhere: a tmpfs hides the cost of ``fsync`` (compare
``--set server.db_synchronous=FULL`` and ``NORMAL`` on a real disk).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import re
import statistics
import sys
import tempfile
import threading
import time
import tracemalloc
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "control"))

from control_fakes import (  # noqa: E402
    ALICE,
    ALICE_AGENT,
    WORKER,
    Env,
    FakeBlobStore,
    FakeBundleReader,
    FakeCatalog,
    FakePolicyEngine,
    FakeTaskStore,
    FakeVerdictMachine,
    spec,
)

from nacra.control.memory import malloc_trim  # noqa: E402
from nacra.control.plane import Components, ControlPlane  # noqa: E402
from nacra.core.clock import FakeClock  # noqa: E402
from nacra.core.config import ensure_home, load_config  # noqa: E402
from nacra.core.models import Principal, Role, Trial, TrialPhase  # noqa: E402
from nacra.store.catalog import ParquetCatalog  # noqa: E402

PHASES = (
    TrialPhase.STAGING,
    TrialPhase.PREPARING,
    TrialPhase.RUNNING,
    TrialPhase.COLLECTING,
    TrialPhase.SCRUBBING,
    TrialPhase.BUNDLING,
    TrialPhase.UPLOADING,
)


class ParseCounter:
    """Counts ``Trial.model_validate_json`` calls (the per-trial parse cost of a read)."""

    def __init__(self) -> None:
        self.n = 0
        self._orig = Trial.model_validate_json
        self._lock = threading.Lock()

    def __enter__(self) -> ParseCounter:
        orig = self._orig
        counter = self

        def counted(data: Any, *a: Any, **kw: Any) -> Trial:
            with counter._lock:
                counter.n += 1
            return orig(data, *a, **kw)

        Trial.model_validate_json = counted  # type: ignore[method-assign]
        return self

    def __exit__(self, *exc: object) -> None:
        Trial.model_validate_json = self._orig  # type: ignore[method-assign]


class CommitCounter:
    """Counts the commits of the control plane's write connection (one per write transaction)."""

    def __init__(self, env: Env) -> None:
        self.n = 0
        self._conn = env.plane.db._conn  # the single write connection

    def _trace(self, sql: str) -> None:
        if sql.lstrip()[:6].upper() == "COMMIT":
            self.n += 1

    def __enter__(self) -> CommitCounter:
        self._conn.set_trace_callback(self._trace)
        return self

    def __exit__(self, *exc: object) -> None:
        self._conn.set_trace_callback(None)


def make_env(home: Path, *, parquet: bool, overrides: dict[str, Any] | None = None) -> Env:
    cfg = load_config(home, env={})
    if overrides:
        cfg = cfg.model_validate({**cfg.model_dump(), **overrides})
    ensure_home(cfg)
    clock = FakeClock(datetime(2026, 1, 1, tzinfo=UTC))
    tasks = FakeTaskStore(clock)
    engine = FakePolicyEngine()
    blobs = FakeBlobStore()
    bundles = FakeBundleReader(blobs, clock)
    catalog: Any = ParquetCatalog(cfg.catalog_dir) if parquet else FakeCatalog()
    components = Components(
        tasks=tasks,
        policy=engine,
        verdicts=FakeVerdictMachine(engine),
        catalog=catalog,
        blobs=blobs,
        bundles=bundles,
    )
    plane = ControlPlane(cfg, components, clock=clock)
    plane.start()
    plane.bootstrap("alice")
    return Env(plane, clock, tasks, engine, blobs, bundles, catalog)


def setup_campaign(env: Env, trials: int, tasks: int = 20) -> str:
    for i in range(tasks):
        env.task(f"t{i:03d}")
    host = env.host("host-a", slots=1000)
    env.apply(spec("camp", k=max(1, trials // tasks)))
    return host


def run_trial(env: Env, host: str) -> bool:
    assignment = env.lease(host)
    if assignment is None:
        return False
    api = env.api(WORKER)
    for phase in PHASES:
        api.heartbeat(assignment.trial.id, assignment.lease.id, assignment.lease.epoch, phase=phase)
    env.commit(assignment)
    return True


def bench_write(env: Env, host: str, n: int, counted: int = 20) -> dict[str, Any]:
    head = env.plane.events.head_seq()
    start = time.perf_counter()
    done = 0
    while done < n and run_trial(env, host):
        done += 1
    elapsed = time.perf_counter() - start
    events = env.plane.events.head_seq() - head
    counted_done = 0
    with CommitCounter(env) as commits:  # counted apart: tracing statements slows the write path
        while counted_done < counted and run_trial(env, host):
            counted_done += 1
    return {
        "trials": done,
        "trials_per_s": round(done / elapsed, 1),
        "trials_per_min": round(done / elapsed * 60),
        "ms_per_trial": round(elapsed * 1000 / max(1, done), 2),
        "events_per_trial": round(events / max(1, done), 2),
        "commits_per_trial": round(commits.n / max(1, counted_done), 2),
    }


def _timed(fn: Callable[[], Any], repeat: int) -> dict[str, Any]:
    samples = []
    with ParseCounter() as counter:
        for _ in range(repeat):
            t0 = time.perf_counter()
            fn()
            samples.append((time.perf_counter() - t0) * 1000)
    return {
        "p50_ms": round(statistics.median(samples), 2),
        "max_ms": round(max(samples), 2),
        "trial_parses_per_call": counter.n // repeat,
    }


def read_calls(env: Env) -> dict[str, Callable[[], Any]]:
    api = env.api(ALICE_AGENT)
    owner = env.api(ALICE)
    return {
        "campaign_get": lambda: api.campaign_get("camp"),
        "campaign_list": lambda: api.campaign_list(),
        "trial_list_default": lambda: api.trial_list(campaign="camp"),
        "trial_list_max": lambda: api.trial_list(campaign="camp", limit=10000),
        "brief": lambda: owner.brief(),
    }


def add_plans(env: Env, plans: int) -> None:
    api = env.api(ALICE_AGENT)
    for i in range(plans):
        api.campaign_apply(spec("camp", k=1 + i % 3), env.op("dry"), dry_run=True)


def bench_reads(env: Env, repeat: int) -> dict[str, Any]:
    return {name: _timed(fn, repeat) for name, fn in read_calls(env).items()}


def bench_contention(env: Env, host: str, n: int, readers: int, pause_s: float) -> dict[str, Any]:
    stop = threading.Event()
    calls = list(read_calls(env).values())
    done_reads = [0] * readers

    def loop(i: int) -> None:
        while not stop.is_set():
            calls[(i + done_reads[i]) % len(calls)]()
            done_reads[i] += 1
            if pause_s:
                stop.wait(pause_s)  # a client's think time between calls

    threads = [threading.Thread(target=loop, args=(i,), daemon=True) for i in range(readers)]
    for t in threads:
        t.start()
    try:
        result = bench_write(env, host, n)
    finally:
        stop.set()
        for t in threads:
            t.join()
    result["reads_done"] = sum(done_reads)
    return result


def bench_query(env: Env, repeat: int) -> dict[str, Any]:
    api = env.api(ALICE_AGENT)
    sql = "SELECT verdict, count(*) AS n FROM trials GROUP BY verdict"
    samples, server = [], []
    for _ in range(repeat):
        t0 = time.perf_counter()
        result = api.results_query(sql)
        samples.append((time.perf_counter() - t0) * 1000)
        server.append(result.elapsed_ms)
    return {
        "p50_ms": round(statistics.median(samples), 2),
        "server_p50_ms": round(statistics.median(server), 2),
        "overhead_p50_ms": round(statistics.median(samples) - statistics.median(server), 2),
    }


def _placeable_rate(env: Env, host: str, n: int) -> float:
    """Trials per minute through lease -> heartbeats -> commit for the next ``n`` placeable trials."""
    start = time.perf_counter()
    done = 0
    while done < n and run_trial(env, host):
        done += 1
    return round(done / (time.perf_counter() - start) * 60)


def bench_unplaceable(env: Env, host: str, trials: int, repeat: int, victims: int) -> dict[str, Any]:
    tasks = max(1, len(env.tasks.list(None)))
    env.api(ALICE_AGENT).trial_cancel(  # only the victim campaign is placeable here
        [t.id for t in env.plane.repo.trials(campaign="camp", state="queued", limit=100000)],
        "bench",
        env.op("cancel"),
    )
    env.apply(spec("victim", k=max(1, 2 * victims // tasks)))
    alone = _placeable_rate(env, host, victims)
    env.policy("never_here", "placement", "host.labels.get('bench') == 'never'")
    env.apply(spec("blocked", k=max(1, trials // tasks), priority=10, policies={"placement": ["never_here"]}))
    issued = env.api(ALICE).token_create(Role.CONTROLLER, env.op("token"), max_concurrent_trials=0).result
    capped = Principal(user="alice", role=Role.CONTROLLER, token_id=issued.info.id)
    env.apply(spec("held", k=max(1, trials // tasks), priority=10), principal=capped)
    svc = env.api(WORKER)
    samples = []
    found = None
    before = env.engine.evaluations
    with ParseCounter() as parses:
        for _ in range(repeat):
            t0 = time.perf_counter()
            with env.plane.db.read():
                found = svc._find_candidate(host, 1)
            samples.append((time.perf_counter() - t0) * 1000)
    behind = _placeable_rate(env, host, victims)
    queued = env.plane.repo.queued_campaigns()
    return {
        "blocked_trials": len(env.plane.repo.trials(campaign="blocked", state="queued", limit=trials * 2)),
        "held_trials": len(env.plane.repo.trials(campaign="held", state="queued", limit=trials * 2)),
        "scan_p50_ms": round(statistics.median(samples), 2),
        "scan_max_ms": round(max(samples), 2),
        "trial_parses_per_scan": round(parses.n / repeat, 2),
        "policy_evaluations_per_scan": round((env.engine.evaluations - before) / repeat, 2),
        "found_victim": found is not None and found.trial.spec.campaign == "victim",
        "victim_trials_per_min_alone": alone,
        "victim_trials_per_min_behind": behind,
        "queued_campaigns": [name for name, _, _ in queued],
    }


_MALLOC_TOTAL = re.compile(r'<(total|system) type="(\w+)"(?: count="\d+")? size="(\d+)"/>')


def _malloc() -> dict[str, Any] | None:
    """glibc malloc's totals over all its arenas, from ``malloc_info`` (``None`` on other C
    libraries), in MB: ``system`` (what the arenas took from the system), ``free_held`` (free chunks
    they keep: fragmentation, what ``MALLOC_ARENA_MAX`` and ``malloc_trim`` act on), ``mmapped``
    (large allocations outside the arenas) and the number of ``arenas``."""
    try:
        libc = ctypes.CDLL("libc.so.6")
        open_memstream, malloc_info = libc.open_memstream, libc.malloc_info
    except (OSError, AttributeError):
        return None
    buf, size = ctypes.c_char_p(), ctypes.c_size_t()
    open_memstream.restype = ctypes.c_void_p
    stream = open_memstream(ctypes.byref(buf), ctypes.byref(size))
    if not stream:
        return None
    malloc_info(0, ctypes.c_void_p(stream))
    libc.fclose(ctypes.c_void_p(stream))
    text = ctypes.string_at(buf, size.value).decode("ascii", "replace")
    libc.free(buf)
    tail = text[text.rfind("</heap>") :]  # the totals over every arena follow the last heap
    totals = {(tag, kind): int(size) for tag, kind, size in _MALLOC_TOTAL.findall(tail)}
    mb = 1 << 20
    return {
        "system_mb": round(totals.get(("system", "current"), 0) / mb, 1),
        "free_held_mb": round((totals.get(("total", "fast"), 0) + totals.get(("total", "rest"), 0)) / mb, 1),
        "mmapped_mb": round(totals.get(("total", "mmap"), 0) / mb, 1),
        "arenas": text.count("<heap nr="),
    }


def memory() -> dict[str, Any]:
    """Where this process's memory is (Linux ``/proc`` and glibc; missing parts are left out)."""
    out: dict[str, Any] = {}
    keys = {
        "VmRSS": "rss_mb",
        "VmHWM": "hwm_mb",
        "RssAnon": "anon_mb",
        "RssFile": "file_mb",
        "Threads": "threads",
    }
    try:
        with open("/proc/self/status", encoding="ascii") as f:
            for line in f:
                name, _, value = line.partition(":")
                if name in keys:
                    number = int(value.split()[0])
                    out[keys[name]] = number if name == "Threads" else round(number / 1024, 1)
    except OSError:
        pass
    if tracemalloc.is_tracing():
        out["python_heap_mb"] = round(tracemalloc.get_traced_memory()[0] / (1 << 20), 1)
    else:
        out["python_blocks"] = sys.getallocatedblocks()
    malloc = _malloc()
    if malloc is not None:
        out["malloc"] = malloc
    return out


def bench_rss(
    env: Env,
    host: str,
    rounds: int,
    seconds: float,
    threads: int = 8,
    write_pause_s: float = 0.05,
    trim: bool = False,
) -> dict[str, Any]:
    calls = list(read_calls(env).values())
    if isinstance(env.catalog, ParquetCatalog):
        api = env.api(ALICE_AGENT)
        calls.append(lambda: api.results_query("SELECT arm, verdict, count(*) FROM trials GROUP BY ALL"))
    start = memory()
    out: dict[str, Any] = {"start_mb": start.get("rss_mb", 0.0), "after_round_mb": [], "start": start}
    rows: list[dict[str, Any]] = []
    for _ in range(rounds):
        stop = threading.Event()
        committed = [0]

        def loop(i: int, stop: threading.Event = stop) -> None:
            k = 0
            while not stop.is_set():
                calls[(i + k) % len(calls)]()
                k += 1

        def writer(stop: threading.Event = stop, committed: list[int] = committed) -> None:
            while not stop.is_set() and run_trial(env, host):
                committed[0] += 1
                stop.wait(write_pause_s)

        pool = [threading.Thread(target=loop, args=(i,), daemon=True) for i in range(threads)]
        if write_pause_s >= 0:
            pool.append(threading.Thread(target=writer, daemon=True))
        for t in pool:
            t.start()
        stop.wait(seconds)
        stop.set()
        for t in pool:
            t.join()
        row = memory()
        row["committed"] = committed[0]
        if trim:  # what glibc gives back when asked (nacrad's sweeper does this every minute)
            row["after_trim"] = {"trimmed": malloc_trim(), **memory()}
        rows.append(row)
        out["after_round_mb"].append(row.get("rss_mb", 0.0))
    out["rounds"] = rows
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--trials", type=int, default=2000, help="trials in the campaign")
    parser.add_argument("--write-trials", type=int, default=300, help="trials timed by 'write'")
    parser.add_argument("--plans", type=int, default=50, help="stored dry-run plans for 'reads'")
    parser.add_argument("--readers", type=int, default=4, help="reader threads for 'contention'")
    parser.add_argument("--repeat", type=int, default=20, help="calls per read measurement")
    parser.add_argument("--reader-pause-ms", type=float, default=0, help="pause of each reader between calls")
    parser.add_argument(
        "--catalog", choices=("fake", "parquet"), help="catalog (default: parquet only for 'query')"
    )
    parser.add_argument(
        "--dir", type=Path, help="parent of the temporary home (default: the system temp dir)"
    )
    parser.add_argument("--rss-rounds", type=int, default=3, help="stress rounds for 'rss'")
    parser.add_argument("--rss-seconds", type=float, default=10, help="seconds per 'rss' round")
    parser.add_argument("--rss-threads", type=int, default=8, help="reader threads for 'rss'")
    parser.add_argument(
        "--rss-write-pause-ms",
        type=float,
        default=50,
        help="pause of the 'rss' writer between trials (negative: no writer)",
    )
    parser.add_argument(
        "--rss-tracemalloc", action="store_true", help="trace the Python heap in 'rss' (slower)"
    )
    parser.add_argument(
        "--rss-trim", action="store_true", help="also report 'rss' rounds after glibc's malloc_trim"
    )
    parser.add_argument(
        "--unplaceable",
        type=int,
        default=2000,
        help="unplaceable (and as many held) queued trials for 'unplaceable'",
    )
    parser.add_argument("--victims", type=int, default=200, help="placeable trials timed by 'unplaceable'")
    parser.add_argument("--scenarios", default="write,reads,contention,query")
    parser.add_argument(
        "--set", action="append", default=[], metavar="SECTION.KEY=VALUE", help="config override"
    )
    args = parser.parse_args(argv)
    wanted = set(args.scenarios.split(","))
    overrides: dict[str, Any] = {}
    for item in args.set:
        key, _, value = item.partition("=")
        section, _, name = key.partition(".")
        overrides.setdefault(section, {})[name] = (
            json.loads(value) if value[:1] in "0123456789[{tf" else value
        )
    out: dict[str, Any] = {}
    parquet = args.catalog == "parquet" if args.catalog else bool(wanted & {"query", "rss"})
    if args.dir is not None:
        args.dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="nacra-bench-", dir=args.dir) as tmp:
        env = make_env(Path(tmp) / "home", parquet=parquet, overrides=overrides)
        try:
            extra = 0
            if "rss" in wanted and args.rss_write_pause_ms >= 0:  # trials for the rss writer
                extra = int(args.rss_rounds * args.rss_seconds / max(0.001, args.rss_write_pause_ms / 1000))
            host = setup_campaign(env, args.trials + args.write_trials * 2 + 40 + min(extra, 20_000))
            if "write" in wanted:
                out["write"] = bench_write(env, host, args.write_trials)
            done = out.get("write", {}).get("trials", 0)
            # Commit the rest of the campaign's first --trials trials for the read scenarios.
            while done < args.trials and run_trial(env, host):
                done += 1
            if wanted & {"reads", "contention", "rss"}:
                add_plans(env, args.plans)
            if "reads" in wanted:
                out["reads"] = bench_reads(env, args.repeat)
            if "contention" in wanted:
                out["contention"] = bench_contention(
                    env, host, args.write_trials, args.readers, args.reader_pause_ms / 1000
                )
            if "query" in wanted:
                out["query"] = bench_query(env, args.repeat)
            if "rss" in wanted:
                if args.rss_tracemalloc:
                    tracemalloc.start()
                pause = args.rss_write_pause_ms / 1000 if args.rss_write_pause_ms >= 0 else -1.0
                out["rss"] = bench_rss(
                    env, host, args.rss_rounds, args.rss_seconds, args.rss_threads, pause, args.rss_trim
                )
            if "unplaceable" in wanted:
                out["unplaceable"] = bench_unplaceable(env, host, args.unplaceable, args.repeat, args.victims)
        finally:
            env.plane.close()
    sys.stdout.write(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
