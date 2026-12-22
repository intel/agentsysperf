#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""l3_cgroup: hardware counters for the task pod's own cgroup, per phase span.

Emitted as layer ``l3`` so the analyzers that read counters (CPUBound, Cache,
MemoryBandwidth, PhaseProfiler) consume it unchanged, with ``measured_scope =
"environment_cgroup"`` so the attribution guard knows the scope is the pod, not the node.

**Who counts.** Not this process. The driver runs on one node and the task pod on another,
so a counter opened here would describe the driver's node. The role observer on the pod's
node opens the counters on the pod's cgroup (:mod:`agentsysperf.pmu`), and this layer only
asks it for a reading at each phase boundary (``/pmu/mark``, ~8 ms over the pod network,
not on the exec channel the agent uses). Opening a set costs ~0.85 s on a 384-CPU node, so
it is opened on a thread of this layer's own as soon as the pod is up on its node: the
environment says so while it provisions (:meth:`CgroupPmuMeasurement.observe_env_pod`; in
image mode before the runtime boots, so the open overlaps ``runtime_ready``), or, for one
that cannot, at the first span boundary after the pod exists. Closing the previous pod's
set and finding the node's observer happen on that thread too, never on a span's. A span
that opens before the set is ready waits at most :attr:`start_wait_s` for it and is
recorded as unmeasured if it is still not ready, never blocked longer; one whose pod the
observer has not listed yet does not wait at all (the listing is seconds away).

**What a record carries.** The nine counters as deltas over the span, IPC, cache-miss and
branch-miss rates, LLC misses per second, instructions per second, the cgroup's own CPU
seconds over the same window and from it the effective frequency (cycles per CPU-second),
and ``running_fraction`` (1.0 = nothing multiplexed), also written as
``counter_enabled_pct_min`` for the guard. Absence is recorded: an observer that refuses
(cap reached, paranoid > 0, unknown pod) is logged once per run and named by
:attr:`skip_reason`, and no record is written rather than a zero.
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

from agentsysperf.measurements.net.probe import PHASE_NODE_IDS
from agentsysperf.pmu import perf_event as P
from agentsysperf.protocols import MeasurementRecord, NullMeasurement

logger = logging.getLogger(__name__)

__all__ = ["CgroupPmuMeasurement", "ObserverClient"]


class ObserverClient:
    """The two calls this layer makes, as an object so tests can replace them."""

    def observers(self) -> Dict[str, str]:
        from agentsysperf.streams import role_load
        return role_load.observers()

    def call(self, ip: str, method: str, path: str, **params: str) -> Dict[str, Any]:
        from agentsysperf.streams import role_load
        return role_load.pmu_call(ip, method, path, **params)


class _Session:
    """One pod's counter set on its node's observer."""

    def __init__(self, pod: str, node: str, key: str) -> None:
        self.pod, self.node, self.key = pod, node, key
        self.ip = ""            # the node's observer, found by the thread that opens the set
        self.ready = threading.Event()
        #: Set with :attr:`ready`, and as soon as the observer answers that it has not listed
        #: the pod: a span waits for an open in flight, never for the observer's next listing.
        self.settled = threading.Event()
        #: Set when the set is no longer wanted, so an open still being retried gives up.
        self.abandoned = threading.Event()
        self.failed: Optional[str] = None
        self.cgroup = ""
        self.marks = 0

    def finish(self) -> None:
        self.ready.set()
        self.settled.set()

    def mark(self, client: ObserverClient) -> Dict[str, Any]:
        t = time.perf_counter()
        m = client.call(self.ip, "GET", "/pmu/mark", key=self.key)
        m["rtt_ms"] = round((time.perf_counter() - t) * 1000, 2)
        self.marks += 1
        return m


class _Spare:
    """A thread of the layer's own, started before it is needed and waiting for its work."""

    def __init__(self) -> None:
        self.go = threading.Event()
        self.work: Optional[Tuple[Any, tuple]] = None


def _not_listed(e: BaseException) -> bool:
    """The observer's 404 for a pod its last listing did not have (``role_load.handle_pmu``):
    the one refusal that clears by itself. Not its 404 for a cgroup path that is not there
    (another cgroup layout) or for an endpoint it does not serve (an older observer)."""
    body = getattr(e, "body", None) or {}
    return getattr(e, "status", None) == 404 and str(body.get("error", "")).startswith("no pod ")


def _reading(m: Mapping[str, Any]) -> P.Reading:
    return P.Reading(at=float(m["at"]), counts=dict(m["counts"]),
                     time_enabled_ns=int(m["time_enabled_ns"]), time_running_ns=int(m["time_running_ns"]),
                     cpus=int(m.get("cpus") or 0))


class CgroupPmuMeasurement(NullMeasurement):
    name: str = "l3_cgroup"
    layer: str = "l3"
    #: Scoped to one cgroup: not a node-wide PMU owner, so it never takes the node lease
    #: and composes with anything.
    node_scoped: bool = False
    #: The observer lists its node's pods every 5 s on 1 s ticks (``role_load._run_sampler``),
    #: so a set asked for as soon as the pod is up can be ahead of that listing: a 404 "no
    #: pod". That 404 alone is asked again, at this interval, on the opening thread and never
    #: on a span's, for at most :attr:`START_RETRY_FOR_S` (one listing and its tick), and is
    #: then a refusal. A node whose retries ran out is not retried again until one of its
    #: pods is listed, so a listing that never comes costs one request per task, as before.
    START_RETRY_S: float = 0.5
    START_RETRY_FOR_S: float = 6.0

    def __init__(self, *, client: Optional[ObserverClient] = None, phases_only: bool = True,
                 start_wait_s: float = 1.5) -> None:
        super().__init__()
        self._client = client or ObserverClient()
        self._phases_only = phases_only
        self.start_wait_s = start_wait_s
        self._ctx: Optional[Any] = None
        self._run_id = ""
        self._observers: Optional[Dict[str, str]] = None
        self._observers_lock = threading.Lock()
        self._sessions: Dict[str, _Session] = {}
        self._open: Dict[str, Tuple[Dict[str, Any], str, str, _Session]] = {}
        self._lock = threading.Lock()
        self._saw_identity = False
        self._skipped_not_ready = 0
        self._refusals: Dict[str, str] = {}
        #: Nodes a task pod ran on that no observer serves. Not a refusal: nobody refused.
        self._unobserved: set = set()
        #: Nodes whose observer did not list a pod within START_RETRY_FOR_S; not retried.
        self._unlisting: set = set()
        #: Set by stop(): an opening thread still resolving its pod registers nothing after
        #: it, or it would open a set nobody closes (it holds one of the observer's 4 slots
        #: until its idle reap, 2 h).
        self._stopped = False
        #: Started ahead of the next pod (by start(), then by each spare that takes work), so
        #: the thread announcing a pod, inside admit/provision, hands over its work with an
        #: Event.set instead of starting a thread there (~0.2 ms).
        self._spare: Optional[_Spare] = None

    @property
    def skip_reason(self) -> str:
        if not self._saw_identity:
            return "no environment named a pod and node (not a sandbox run)"
        # No observer at all first: an operator told one "refused" looks for an observer
        # that refused (its cap, perf_event_paranoid, an unknown pod) when none answered.
        if self._observers == {}:
            return "no role observer answered (asp-role-observer)"
        reasons = []
        if self._unobserved:
            reasons.append("no role observer on node(s) " + ", ".join(sorted(self._unobserved)))
        if self._refusals:
            reasons.append("observer refused: " + "; ".join(
                f"{k}: {v}" for k, v in sorted(self._refusals.items())))
        if reasons:
            return "; ".join(reasons)
        return f"counters were not ready for {self._skipped_not_ready} span(s)"

    # ── lifecycle ─────────────────────────────────────────────────────────────
    def set_context(self, ctx: Any) -> None:
        self._ctx = ctx

    def start(self, *, run_id: str, output_dir: Path) -> None:
        self._run_id = run_id
        self._keep_spare()
        logger.info("l3_cgroup: pod-scoped hardware counters from the node observers (run=%s)", run_id)

    def observe_env_pod(self) -> None:
        """The task's pod is up on its node: its environment says so while it provisions
        (``RunContext.env_pod_known``). Open the pod's set now, on a thread of this layer's
        own, so that it is ready before the first span instead of being waited for between
        ``admit`` and the agent. Called inside ``admit/provision``, so all this does on the
        caller's thread is look up its identity reader (thread-keyed) and hand it to the spare
        thread; reading the identity can itself ask the API server for the pod's node."""
        if self._ctx is None:
            return
        get = self._ctx.env_identity()
        if get is None:
            return
        self._off_thread(self._prepare, get)

    def _off_thread(self, fn: Any, *args: Any) -> None:
        """``fn(*args)`` on a thread of this layer's own: the spare, or a new one if none is."""
        with self._lock:
            spare, self._spare = self._spare, None
        if spare is None:
            threading.Thread(target=fn, args=args, daemon=True, name="l3_cgroup").start()
            return
        spare.work = (fn, args)
        spare.go.set()

    def _keep_spare(self) -> None:
        spare = _Spare()
        with self._lock:
            if self._stopped or self._spare is not None:
                return
            self._spare = spare
        threading.Thread(target=self._run_spare, args=(spare,), daemon=True, name="l3_cgroup").start()

    def _run_spare(self, spare: _Spare) -> None:
        spare.go.wait()
        if spare.work is None:
            return                  # stopped
        self._keep_spare()          # the next pod's, started here and not on its announcer
        fn, args = spare.work
        fn(*args)

    def _prepare(self, get: Any) -> None:
        ident = self._resolve(get)
        if ident is not None:
            self._ensure_session(ident, inline=True)

    def _identity(self) -> Optional[Dict[str, str]]:
        if self._ctx is None:
            return None
        return self._resolve(self._ctx.env_identity())

    def _resolve(self, get: Any) -> Optional[Dict[str, str]]:
        if get is None:
            return None
        try:
            ident = get()
        except Exception:  # noqa: BLE001 — identity is best effort; absence is recorded
            return None
        if not ident or not ident.get("pod"):
            return None
        self._saw_identity = True
        return ident

    def _observer_ip(self, node: str) -> Optional[str]:
        # Asked once per run (DNS and every observer's /healthz, ~20 ms), and only on an
        # opening thread, never a span's.
        with self._observers_lock:
            if self._observers is None:
                try:
                    self._observers = self._client.observers()
                except Exception:  # noqa: BLE001
                    self._observers = {}
        return self._observers.get(node)

    def _ensure_session(self, ident: Mapping[str, str], *, inline: bool = False) -> Optional[_Session]:
        """The pod's session, registered now; its set is opened on the calling thread when
        that is already an opening thread (*inline*), else on the spare (:meth:`_off_thread`).
        None once stopped."""
        pod, node = ident["pod"], ident.get("node") or ""
        with self._lock:
            sess = self._sessions.get(pod)
            if sess is not None:
                return sess
            if self._stopped:
                return None
            key = f"{self._run_id}:{pod}"[-120:]
            sess = _Session(pod, node, key)
            # A new pod means an earlier task's pod is done with, in a serial run. Close
            # the sets of pods with no span open now, or a run of more tasks than the
            # observer's cap (PMU_MAX_SETS, 4) is refused counters from its fifth task on:
            # seen on 2026-10-15, a 10-task run, "429: 4 sets open, cap 4".
            busy = {o[3].pod for o in self._open.values()}
            done = [x for p, x in self._sessions.items() if p not in busy]
            for x in done:
                del self._sessions[x.pod]
            self._sessions[pod] = sess
        if inline:
            self._open_session(sess, done)
        else:
            self._off_thread(self._open_session, sess, done)
        return sess

    def _open_session(self, sess: _Session, done: Iterable[_Session]) -> None:
        """Close the finished pods' sets, then open this pod's: in that order, so a run at
        the observer's cap frees a set before it asks for one. A close is ~0.2 s at the
        observer, and on the task's thread it sat inside ``admit`` of every task but the
        first (a live cluster run: 220 ms between ``admit/provision`` and ``admit/stage``)."""
        for x in done:
            self._stop_session(x)
        ip = self._observer_ip(sess.node)
        if sess.abandoned.is_set():
            # Closed (stop(), or a newer pod) while the sets before it were closing: an open
            # now would cost the observer ~0.85 s only to be closed at once.
            sess.failed = "closed before it was opened"
            sess.finish()
            return
        if ip is None:
            with self._lock:
                self._unobserved.add(sess.node or "?")
            sess.failed = f"no role observer on node {sess.node or '?'}"
            sess.finish()
            return
        sess.ip = ip
        self._start_session(sess)

    def _stop_session(self, sess: _Session) -> None:
        sess.abandoned.set()
        sess.ready.wait(5.0)
        if sess.failed:
            return
        try:
            got = self._client.call(sess.ip, "POST", "/pmu/stop", key=sess.key)
            logger.info("l3_cgroup: closed counters on %s@%s after %s mark(s)", sess.pod, sess.node, got.get("marks"))
        except Exception as e:  # noqa: BLE001
            logger.warning("l3_cgroup: could not stop counters for %s: %s (the observer reaps idle sets)", sess.pod, e)

    def _start_session(self, sess: _Session) -> None:
        first = time.monotonic()
        deadline = first + self.START_RETRY_FOR_S
        attempts = 0
        try:
            while True:
                attempts += 1
                try:
                    got = self._client.call(sess.ip, "POST", "/pmu/start", key=sess.key, pod=sess.pod)
                    break
                except Exception as e:  # noqa: BLE001
                    if not _not_listed(e) or sess.node in self._unlisting:
                        raise
                    sess.settled.set()      # the spans from here on do not wait for it
                    if time.monotonic() >= deadline:
                        with self._lock:
                            self._unlisting.add(sess.node)
                        raise
                    if sess.abandoned.wait(self.START_RETRY_S):
                        raise
            with self._lock:
                self._unlisting.discard(sess.node)
            sess.cgroup = str(got.get("cgroup") or "")
            logger.info("l3_cgroup: counters on %s@%s (%s fds, %.2fs to open; %d request(s) over %.1fs)",
                        sess.pod, sess.node, got.get("fds"), float(got.get("open_seconds") or 0),
                        attempts, time.monotonic() - first)
        except Exception as e:  # noqa: BLE001
            sess.failed = str(e)
            with self._lock:
                self._refusals[sess.node] = str(e)
            logger.warning("l3_cgroup: observer on %s refused counters for %s: %s (%d request(s) over %.1fs)",
                           sess.node, sess.pod, e, attempts, time.monotonic() - first)
        finally:
            sess.finish()

    # ── spans ─────────────────────────────────────────────────────────────────
    def observe_span(self, *, span_id: str, kind: str, node_id: str) -> None:
        if self._phases_only and node_id not in PHASE_NODE_IDS:
            return
        ident = self._identity()
        if ident is None:
            return          # admit at open: the pod does not exist yet
        sess = self._ensure_session(ident)
        if sess is None:
            return
        if not sess.settled.wait(self.start_wait_s) or not sess.ready.is_set() or sess.failed:
            if not sess.failed:
                self._skipped_not_ready += 1
            return
        try:
            before = sess.mark(self._client)
        except Exception as e:  # noqa: BLE001
            logger.warning("l3_cgroup: mark failed at open of %s: %s", span_id, e)
            return
        with self._lock:
            self._open[span_id] = (before, kind, node_id, sess)

    def finalize_span(self, span_id: str) -> Iterable[MeasurementRecord]:
        with self._lock:
            opened = self._open.pop(span_id, None)
        if opened is None:
            # For an environment that does not say when its pod is up (observe_env_pod),
            # the first span to close after the pod exists starts its counters, so the
            # spans that follow find them open. Otherwise the session exists already.
            ident = self._identity()
            if ident is not None:
                self._ensure_session(ident)
            return ()
        before, kind, node_id, sess = opened
        try:
            after = sess.mark(self._client)
        except Exception as e:  # noqa: BLE001
            logger.warning("l3_cgroup: mark failed at close of %s: %s", span_id, e)
            return ()
        d = P.delta(_reading(before), _reading(after))
        seconds = max(0.0, d.at - float(before["at"]))
        cpu_s = None
        if after.get("cpu_usage_usec") is not None and before.get("cpu_usage_usec") is not None:
            cpu_s = (after["cpu_usage_usec"] - before["cpu_usage_usec"]) / 1e6
        if seconds <= 0:
            return ()
        derived = P.derive(d, seconds=seconds, cpu_seconds=cpu_s if cpu_s else None)
        running = d.running_fraction
        payload: Dict[str, Any] = {
            "kind": kind,
            "node_id": node_id,
            "phase": node_id if node_id in PHASE_NODE_IDS else None,
            "duration_s": seconds,
            "scope": "environment_cgroup",
            "measured_scope": "environment_cgroup",
            "measured_host": sess.node,
            "pod": sess.pod,
            "cgroup": sess.cgroup,
            "collector": "observer_pmu",
            "events": list(d.counts),
            "baseline": "span_open",
            **derived,
            "llc_miss_per_s": d.counts.get("cache-misses", 0) / seconds,
            "counter_enabled_pct_min": round(100.0 * running, 2),
            "counter_enabled_pct_mean": round(100.0 * running, 2),
            "counters_multiplexed": running < 0.999,
            "observer_rtt_ms": [before.get("rtt_ms"), after.get("rtt_ms")],
        }
        if cpu_s is not None:
            payload["cpu_seconds"] = cpu_s
        return (MeasurementRecord(span_id=span_id, layer=self.layer, payload=payload),)

    def stop(self) -> Iterable[MeasurementRecord]:
        with self._lock:
            self._stopped = True
            spare, self._spare = self._spare, None
            sessions = list(self._sessions.values())
            self._sessions.clear()
            self._open.clear()
        if spare is not None:
            spare.go.set()          # with no work: it ends
        for sess in sessions:
            self._stop_session(sess)
        return ()
