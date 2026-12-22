#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""vLLM ``/metrics`` (and DCGM exporter) scraper: snapshots, windows, bracket tool.

**Standard library only, and one file on purpose.** It is ``kubectl cp``'d into a
vLLM client pod and run as ``python3 -I scrape.py …`` next to ``vllm bench serve``,
where nothing of this package is installed. That is why the Prometheus text parser
lives here and :mod:`.exposition` re-exports it, rather than the other way round:
``-I`` drops the script's directory from ``sys.path``, so a sibling import would
fail exactly where this file is needed.

**GET only.** Every request is an HTTP GET of an exposition endpoint, bounded by
``--max-time`` seconds. Nothing here can put load on, or change, a server.

**Integrity rules** (the payload schema is ``vllm-serving-window/v1``):

- *Missing is never zero.* A metric the server does not export is left out of the
  payload and named in ``integrity.missing``. A ratio whose denominator is zero in
  the window is left out and named in ``integrity.undefined``.
- *Counter resets drop the window.* A counter that decreases, or a ``*_created``
  timestamp that changes, sets ``integrity.reset_detected``; the deltas, derived
  values and histograms of that window are then omitted, so no window is negative.
- *Redaction.* The payload carries the endpoint URL with the host replaced; the
  full URL is only written to the caller's own output directory (``--raw-dir``).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple
from urllib.parse import urlsplit

SCHEMA = "vllm-serving-window/v1"
DEFAULT_TIMEOUT_S = 10.0

# ─── Prometheus text exposition 0.0.4 ────────────────────────────────────────


class Sample(NamedTuple):
    name: str
    labels: Dict[str, str]
    value: float


_NAME_RE = re.compile(r"[a-zA-Z_:][a-zA-Z0-9_:]*")
_ESCAPES = {"\\": "\\", '"': '"', "n": "\n"}


def _parse_labels(line: str, i: int) -> Tuple[Dict[str, str], int]:
    """Parse ``{k="v",…}`` starting at ``line[i] == "{"``; return (labels, index after ``}``)."""
    labels: Dict[str, str] = {}
    i += 1
    n = len(line)
    while True:
        while i < n and line[i] in " ,":
            i += 1
        if i < n and line[i] == "}":
            return labels, i + 1
        m = _NAME_RE.match(line, i)
        if not m:
            raise ValueError(f"bad label name at column {i}: {line!r}")
        key = m.group(0)
        i = m.end()
        while i < n and line[i] == " ":
            i += 1
        if line[i:i + 2] != '="':
            raise ValueError(f"expected =\" after label {key!r}: {line!r}")
        i += 2
        buf: List[str] = []
        while True:
            if i >= n:
                raise ValueError(f"unterminated label value: {line!r}")
            c = line[i]
            if c == "\\" and i + 1 < n:
                buf.append(_ESCAPES.get(line[i + 1], "\\" + line[i + 1]))
                i += 2
                continue
            if c == '"':
                i += 1
                break
            buf.append(c)
            i += 1
        labels[key] = "".join(buf)


def parse(text: str) -> List[Sample]:
    """Every sample line of a Prometheus text exposition, in order.

    Handles escaped label values (``\\\\``, ``\\"``, ``\\n``), ``+Inf``/``-Inf``/``NaN``
    values and an optional trailing timestamp (ignored). Comment lines are skipped;
    see :func:`parse_types` for ``# TYPE``.
    """
    out: List[Sample] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _NAME_RE.match(line)
        if not m:
            raise ValueError(f"bad sample line: {raw!r}")
        name, i = m.group(0), m.end()
        labels: Dict[str, str] = {}
        if i < len(line) and line[i] == "{":
            labels, i = _parse_labels(line, i)
        rest = line[i:].split()
        if not rest:
            raise ValueError(f"sample without value: {raw!r}")
        out.append(Sample(name, labels, float(rest[0])))
    return out


def parse_types(text: str) -> Dict[str, str]:
    """``# TYPE name kind`` lines as ``{name: kind}``."""
    types: Dict[str, str] = {}
    for line in text.splitlines():
        if line.startswith("# TYPE "):
            parts = line.split()
            if len(parts) >= 4:
                types[parts[2]] = parts[3]
    return types


# ─── Snapshots ───────────────────────────────────────────────────────────────


class ScrapeError(RuntimeError):
    pass


@dataclass
class Snapshot:
    url: str
    t_unix: float
    samples: List[Sample]
    text: str = ""

    @classmethod
    def from_text(cls, text: str, *, url: str = "", t_unix: float = 0.0) -> "Snapshot":
        return cls(url=url, t_unix=t_unix, samples=parse(text), text=text)

    def series(self, name: str) -> List[Sample]:
        return [s for s in self.samples if s.name == name]

    def total(self, name: str) -> Optional[float]:
        """Sum over every series of *name*; None when the metric is absent."""
        ss = self.series(name)
        return math.fsum(s.value for s in ss) if ss else None

    def by_label(self, name: str, label: str) -> Optional[Dict[str, float]]:
        ss = self.series(name)
        if not ss:
            return None
        out: Dict[str, float] = {}
        for s in ss:
            k = s.labels.get(label, "")
            out[k] = out.get(k, 0.0) + s.value
        return out

    def created(self) -> Dict[Tuple[str, Tuple[Tuple[str, str], ...]], float]:
        return {(s.name, tuple(sorted(s.labels.items()))): s.value
                for s in self.samples if s.name.endswith("_created")}


_ALLOWED_SCHEMES = frozenset({"http", "https"})


def require_http_url(url: str) -> str:
    """Return *url* if its scheme is http(s); raise :class:`ScrapeError` otherwise.

    ``urlopen`` is a general URL opener, not an HTTP client: handed ``file:///…`` it
    reads a local file. Every URL here comes from configuration (an env var or a
    flag), and a configured URL is exactly the kind of input that ends up attacker-
    reachable one day. The gate lives in this file rather than being imported
    because the file must stay stdlib-only and runnable on its own (module docstring).
    """
    scheme = urlsplit(url).scheme.lower()
    if scheme not in _ALLOWED_SCHEMES:
        raise ScrapeError(f"refusing URL scheme {scheme!r}: only http and https are scraped")
    return url


#: How a scrape reaches its endpoint. ``direct`` (the default) ignores the
#: ``http_proxy``/``https_proxy`` environment: serving and GPU metrics endpoints sit in
#: the cluster or on the local network, and a host-wide proxy cannot reach them. It
#: answers 403, or another host, whenever ``no_proxy`` does not name the endpoint
#: exactly (Python's ``urllib`` ignores CIDR forms such as ``127.0.0.0/8`` there).
#: ``env`` honours those variables, for an endpoint only reachable through a proxy.
PROXY_ENV = "AGENTSYSPERF_VLLM_SCRAPE_PROXY"
PROXY_MODES = ("direct", "env")


def proxy_mode() -> str:
    """The scrape route ``AGENTSYSPERF_VLLM_SCRAPE_PROXY`` selects: ``direct`` or ``env``."""
    mode = os.environ.get(PROXY_ENV, "").strip().lower() or "direct"
    if mode not in PROXY_MODES:
        raise ScrapeError(f"{PROXY_ENV}={mode!r}: use one of {', '.join(PROXY_MODES)}")
    return mode


def _opener() -> urllib.request.OpenerDirector:
    if proxy_mode() == "env":
        return urllib.request.build_opener()  # its ProxyHandler reads the environment
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def fetch(url: str, timeout: float = DEFAULT_TIMEOUT_S) -> str:
    """HTTP GET *url* (bounded by *timeout* seconds) and return the body text."""
    req = urllib.request.Request(require_http_url(url), method="GET",
                                 headers={"Accept": "text/plain"})
    try:
        # The scheme is gated by require_http_url above: this is an HTTP(S) GET only.
        with _opener().open(req, timeout=timeout) as resp:  # nosec B310
            return resp.read().decode("utf-8", errors="replace")
    except Exception as exc:  # noqa: BLE001 — every failure is a ScrapeError to the caller
        raise ScrapeError(f"GET {redact_url(url)} failed: {type(exc).__name__}: {exc}") from exc


def snapshot(url: str, timeout: float = DEFAULT_TIMEOUT_S) -> Snapshot:
    t = time.time()
    return Snapshot.from_text(fetch(url, timeout), url=url, t_unix=t)


def redact_url(url: str) -> str:
    """``http://10.0.0.1:8000/metrics`` -> ``<host redacted>:8000/metrics``."""
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return "<host redacted>"
    return f"<host redacted>{':' + str(port) if port else ''}{parts.path or ''}"


# ─── Metric set (names as exported by vLLM 0.27.1 GPU and vLLM-CPU 0.24.0) ────

COUNTERS: Mapping[str, str] = {
    "prompt_tokens": "vllm:prompt_tokens_total",
    "prompt_tokens_cached": "vllm:prompt_tokens_cached_total",
    "generation_tokens": "vllm:generation_tokens_total",
    "prefix_cache_queries": "vllm:prefix_cache_queries_total",
    "prefix_cache_hits": "vllm:prefix_cache_hits_total",
    "external_prefix_cache_queries": "vllm:external_prefix_cache_queries_total",
    "external_prefix_cache_hits": "vllm:external_prefix_cache_hits_total",
    "preemptions": "vllm:num_preemptions_total",
}
LABELLED_COUNTERS: Mapping[str, Tuple[str, str]] = {
    "prompt_tokens_by_source": ("vllm:prompt_tokens_by_source_total", "source"),
    "requests_success": ("vllm:request_success_total", "finished_reason"),
}
HISTOGRAMS: Tuple[str, ...] = (
    "time_to_first_token_seconds",
    "inter_token_latency_seconds",
    "request_time_per_output_token_seconds",
    "e2e_request_latency_seconds",
    "request_queue_time_seconds",
    "request_prefill_time_seconds",
    "request_decode_time_seconds",
    "request_inference_time_seconds",
    "request_prompt_tokens",
    "request_generation_tokens",
    "request_prefill_kv_computed_tokens",
    "iteration_tokens_total",
)
#: gauge -> how series are combined within one snapshot (engines of one server)
GAUGES: Mapping[str, str] = {
    "kv_cache_usage_perc": "max",
    "num_requests_running": "sum",
    "num_requests_waiting": "sum",
}
CACHE_CONFIG_KEYS = ("kv_cache_size_tokens", "block_size", "enable_prefix_caching",
                     "gpu_memory_utilization", "kv_cache_max_concurrency")
QUANTILES = (("p50", 0.50), ("p90", 0.90), ("p99", 0.99))

DCGM_ENERGY = "DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION"   # counter, mJ since boot (exporter HELP)
DCGM_GAUGES: Mapping[str, str] = {
    "power_w": "DCGM_FI_DEV_POWER_USAGE",
    "sm_active": "DCGM_FI_PROF_SM_ACTIVE",
    "tensor_active": "DCGM_FI_PROF_PIPE_TENSOR_ACTIVE",
    "dram_active": "DCGM_FI_PROF_DRAM_ACTIVE",
    "fb_used_mib": "DCGM_FI_DEV_FB_USED",
    "gpu_util": "DCGM_FI_DEV_GPU_UTIL",   # a cross-check only, not a busy signal
}


def _info_value(v: str) -> Any:
    if v == "None":
        return None
    if v in ("True", "False"):
        return v == "True"
    try:
        f = float(v)
    except ValueError:
        return v
    return int(f) if f.is_integer() and "." not in v and "e" not in v.lower() else f


def cache_config(snap: Snapshot) -> Optional[Dict[str, Any]]:
    """The ``vllm:cache_config_info`` labels in use, typed; None if not exported."""
    ss = snap.series("vllm:cache_config_info")
    if not ss:
        return None
    labels = ss[0].labels
    return {k: _info_value(labels[k]) for k in CACHE_CONFIG_KEYS if k in labels}


def model_names(snap: Snapshot) -> List[str]:
    return sorted({s.labels["model_name"] for s in snap.samples
                   if s.name.startswith("vllm:") and "model_name" in s.labels})


def hist_quantile(le: Sequence[float], cumulative: Sequence[float], q: float) -> Optional[float]:
    """Prometheus ``histogram_quantile`` over one set of cumulative bucket counts.

    Linear interpolation inside the bucket that holds rank ``q * total``; the lowest
    bucket starts at 0 (or at its own bound if that is <= 0); a rank landing in the
    ``+Inf`` bucket returns the highest finite bound. None when the window holds no
    observation — a quantile of nothing is undefined, not 0.
    """
    if not le or len(le) != len(cumulative):
        return None
    total = cumulative[-1]
    if not total or total <= 0:
        return None
    rank = q * total
    for i, (bound, c) in enumerate(zip(le, cumulative)):
        if c >= rank:
            if math.isinf(bound):
                return le[i - 1] if i > 0 else None
            if i == 0:
                if bound <= 0:
                    return bound
                lower, prev = 0.0, 0.0
            else:
                lower, prev = le[i - 1], cumulative[i - 1]
            width = c - prev
            if width <= 0:
                return bound
            return lower + (bound - lower) * (rank - prev) / width
    return None


def _buckets(snap: Snapshot, metric: str) -> Optional[Dict[float, float]]:
    ss = snap.series(metric + "_bucket")
    if not ss:
        return None
    out: Dict[float, float] = {}
    for s in ss:
        le = float(s.labels.get("le", "nan"))
        out[le] = out.get(le, 0.0) + s.value
    return out


# ─── Windows ─────────────────────────────────────────────────────────────────


def _resets(before: Snapshot, after: Snapshot) -> List[str]:
    reasons: List[str] = []
    b_created, a_created = before.created(), after.created()
    for key, v in b_created.items():
        if key in a_created and a_created[key] != v:
            reasons.append(f"{key[0]} changed")
    names = list(COUNTERS.values()) + [m for m, _ in LABELLED_COUNTERS.values()]
    names += [f"vllm:{h}_count" for h in HISTOGRAMS]
    for name in names:
        b, a = before.total(name), after.total(name)
        if b is not None and a is not None and a < b:
            reasons.append(f"{name} decreased")
    return reasons


def _sub(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None:
        return None
    return a - b if b is not None else a


def gauge_summary(snaps: Sequence[Snapshot]) -> Tuple[Dict[str, Any], List[str]]:
    """``{gauge: {max, mean, n}}`` over the sampled snapshots; absent gauges listed."""
    out: Dict[str, Any] = {}
    missing: List[str] = []
    for g, how in GAUGES.items():
        vals: List[float] = []
        for s in snaps:
            ss = s.series(f"vllm:{g}")
            if ss:
                vs = [x.value for x in ss]
                vals.append(max(vs) if how == "max" else math.fsum(vs))
        if not vals:
            missing.append(f"vllm:{g}")
            continue
        out[g] = {"max": max(vals), "mean": math.fsum(vals) / len(vals), "n": len(vals)}
    reasons: Dict[str, List[float]] = {}
    for s in snaps:
        for k, v in (s.by_label("vllm:num_requests_waiting_by_reason", "reason") or {}).items():
            reasons.setdefault(k, []).append(v)
    if reasons:
        out["num_requests_waiting_by_reason"] = {k: {"max": max(v), "n": len(v)}
                                                 for k, v in sorted(reasons.items())}
    return out, missing


def waiting_bottleneck(snaps: Sequence[Snapshot], start: float, *, bin_s: float = 60.0) -> Optional[bool]:
    """A queueing rule as a derived flag: >= 1 request waiting (bin mean) in two
    consecutive 60 s bins. None when the window is shorter than two bins."""
    pts = [(s.t_unix, s.total("vllm:num_requests_waiting")) for s in snaps]
    pts = [(t, v) for t, v in pts if v is not None and t >= start]
    if not pts or pts[-1][0] - start < 2 * bin_s:
        return None
    bins: Dict[int, List[float]] = {}
    for t, v in pts:
        bins.setdefault(int((t - start) // bin_s), []).append(v)
    flagged = [i for i, vs in sorted(bins.items()) if math.fsum(vs) / len(vs) >= 1.0]
    return any(b - a == 1 for a, b in zip(flagged, flagged[1:]))


def serving_window(
    before: Optional[Snapshot],
    after: Snapshot,
    *,
    name: str = "primary",
    samples: Sequence[Snapshot] = (),
    sample_s: Optional[float] = None,
    span_id: str = "run",
    concurrent_spans: int = 1,
    scrape_errors: int = 0,
    dcgm: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """The ``vllm-serving-window/v1`` payload for one endpoint between two snapshots.

    ``before=None`` means "since the server started": counters are taken as totals
    (``window.since_start`` is true). Gauges summarise *samples* (plus the two end
    snapshots); with no samples they describe only the end points.
    """
    missing: List[str] = []
    undefined: List[str] = []
    reset_reasons = _resets(before, after) if before is not None else []
    reset = bool(reset_reasons)

    names = model_names(after)
    endpoint: Dict[str, Any] = {"name": name, "url": redact_url(after.url) if after.url else "",
                                # How the endpoint was reached: direct, or through the
                                # environment's proxy (AGENTSYSPERF_VLLM_SCRAPE_PROXY=env).
                                "scrape_route": proxy_mode()}
    if len(names) == 1:
        endpoint["model_name"] = names[0]
    elif names:
        endpoint["model_names"] = names
    cc = cache_config(after)
    if cc is None:
        missing.append("vllm:cache_config_info")
    else:
        endpoint["cache_config"] = cc

    start = before.t_unix if before is not None else None
    window: Dict[str, Any] = {
        "start_unix": start, "end_unix": after.t_unix,
        "duration_s": (after.t_unix - start) if start is not None else None,
        "sample_s": sample_s, "span_id": span_id,
    }
    if before is None:
        window["since_start"] = True

    payload: Dict[str, Any] = {"schema": SCHEMA, "endpoint": endpoint, "window": window}

    deltas: Dict[str, Any] = {}
    for key, metric in COUNTERS.items():
        a = after.total(metric)
        if a is None:
            missing.append(metric)
            continue
        deltas[key] = _sub(a, before.total(metric) if before is not None else None)
    for key, (metric, label) in LABELLED_COUNTERS.items():
        a = after.by_label(metric, label)
        if a is None:
            missing.append(metric)
            continue
        b = before.by_label(metric, label) if before is not None else None
        deltas[key] = {k: v - (b or {}).get(k, 0.0) for k, v in sorted(a.items())}
    if "requests_success" in deltas:
        deltas["requests_success_total"] = math.fsum(deltas["requests_success"].values())

    derived: Dict[str, Any] = {}
    p, c = deltas.get("prompt_tokens"), deltas.get("prompt_tokens_cached")
    if p is not None and c is not None:
        derived["computed_prompt_tokens"] = p - c
        if p > 0:
            derived["hit_share_tokens"] = c / p
        else:
            undefined.append("hit_share_tokens (no prompt tokens in window)")
    qy, h = deltas.get("prefix_cache_queries"), deltas.get("prefix_cache_hits")
    if qy is not None and h is not None:
        if qy > 0:
            derived["hit_share_blocks"] = h / qy
        else:
            undefined.append("hit_share_blocks (no prefix-cache queries in window)")

    histograms: Dict[str, Any] = {}
    for hname in HISTOGRAMS:
        metric = f"vllm:{hname}"
        a = _buckets(after, metric)
        if a is None:
            missing.append(metric)
            continue
        b = (_buckets(before, metric) if before is not None else None) or {}
        le = sorted(a)
        cum = [a[x] - b.get(x, 0.0) for x in le]
        entry: Dict[str, Any] = {
            "le": [("+Inf" if math.isinf(x) else x) for x in le],
            "count_delta": cum,
            "sum_delta": _sub(after.total(metric + "_sum"),
                              before.total(metric + "_sum") if before is not None else None),
        }
        for qname, q in QUANTILES:
            v = hist_quantile(le, cum, q)
            if v is not None:
                entry[qname] = v
        histograms[hname] = entry

    if not reset:
        payload["deltas"] = deltas
        payload["derived"] = derived
        payload["histograms"] = histograms

    snaps = ([before] if before is not None else []) + list(samples) + [after]
    gauges, g_missing = gauge_summary(snaps)
    missing += g_missing
    if start is not None:
        flag = waiting_bottleneck(snaps, start)
        if flag is not None:
            gauges["waiting_bottleneck_2x60s"] = flag
    payload["gauges"] = gauges

    if dcgm is not None:
        payload["dcgm"] = {"gpus": dcgm["gpus"], "filter": dcgm["filter"]}
        missing += dcgm["missing"]
        if dcgm["reset_detected"]:
            reset = True
            reset_reasons.append("dcgm energy counter decreased")

    integrity: Dict[str, Any] = {
        "reset_detected": reset, "missing": missing,
        "concurrent_spans": concurrent_spans, "scrape_errors": scrape_errors,
    }
    if reset_reasons:
        integrity["reset_reasons"] = reset_reasons
    if undefined:
        integrity["undefined"] = undefined
    payload["integrity"] = integrity
    payload["labels"] = {"deltas": "measured", "gauges": "measured", "quantiles": "derived",
                         "hit_share": "derived", "dcgm": "measured", "dcgm_means": "derived"}
    return payload


# ─── DCGM ────────────────────────────────────────────────────────────────────


def _dcgm_select(s: Sample, pod_regex: Optional["re.Pattern[str]"], gpus: Optional[set]) -> bool:
    if gpus is not None:
        return s.labels.get("gpu") in gpus
    if pod_regex is not None:
        pod = s.labels.get("pod")
        if not pod:
            return False
        return bool(pod_regex.search(f"{s.labels.get('namespace', '')}/{pod}"))
    return False


def dcgm_window(
    before: Snapshot,
    after: Snapshot,
    *,
    samples: Sequence[Snapshot] = (),
    pod: Optional[str] = None,
    gpus: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Per-GPU energy (J, from the mJ counter delta) and gauge means for the GPUs
    selected by *pod* (regex over ``namespace/pod``) or *gpus* (ids).

    A filter is required: an unfiltered window on a shared node would charge the
    neighbours' GPUs to this run. Missing fields are listed per GPU, never zeroed.
    """
    if pod is None and gpus is None:
        raise ValueError("dcgm_window needs a pod regex or GPU ids (refusing an unfiltered node)")
    rx = re.compile(pod) if pod is not None else None
    gset = {str(g) for g in gpus} if gpus is not None else None
    snaps = [before] + list(samples) + [after]

    def per_gpu(snap: Snapshot, metric: str) -> Dict[str, Sample]:
        return {s.labels.get("gpu", ""): s for s in snap.series(metric) if _dcgm_select(s, rx, gset)}

    ids = set()
    for snap in (before, after):
        for metric in [DCGM_ENERGY, *DCGM_GAUGES.values()]:
            ids |= set(per_gpu(snap, metric))
    out: List[Dict[str, Any]] = []
    missing: List[str] = []
    reset = False
    if not ids:
        missing.append("dcgm: filter matched no GPU")
    e_b, e_a = per_gpu(before, DCGM_ENERGY), per_gpu(after, DCGM_ENERGY)
    for gid in sorted(ids, key=lambda g: (len(g), g)):
        ref = e_a.get(gid) or e_b.get(gid)
        row: Dict[str, Any] = {"gpu": gid}
        if ref is not None:
            for lk, pk in (("UUID", "uuid"), ("pod", "pod"), ("namespace", "namespace"),
                           ("modelName", "model")):
                if lk in ref.labels:
                    row[pk] = ref.labels[lk]
        if gid in e_b and gid in e_a:
            d = e_a[gid].value - e_b[gid].value
            if d < 0:
                reset = True
            else:
                row["energy_j"] = d / 1000.0
        else:
            missing.append(f"{DCGM_ENERGY}[gpu={gid}]")
        for key, metric in DCGM_GAUGES.items():
            vals = [per_gpu(s, metric)[gid].value for s in snaps if gid in per_gpu(s, metric)]
            if not vals:
                missing.append(f"{metric}[gpu={gid}]")
                continue
            if key == "fb_used_mib":
                row["fb_used_mib_max"] = max(vals)
            else:
                row[f"{key}_mean"] = math.fsum(vals) / len(vals)
        out.append(row)
    return {"gpus": out, "missing": missing, "reset_detected": reset,
            "filter": {"pod": pod} if pod is not None else {"gpus": sorted(gset or [])}}


# ─── Sampler and bracket tool ────────────────────────────────────────────────


@dataclass
class Sampler:
    """Background GET of every URL each *interval_s*; keeps snapshots, counts errors."""

    urls: Sequence[str]
    interval_s: float = 1.0
    timeout_s: float = DEFAULT_TIMEOUT_S
    snaps: Dict[str, List[Snapshot]] = field(default_factory=dict)
    errors: Dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        for u in self.urls:
            self.snaps.setdefault(u, [])
            self.errors.setdefault(u, 0)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            for u in self.urls:
                try:
                    self.snaps[u].append(snapshot(u, self.timeout_s))
                except ScrapeError:
                    self.errors[u] += 1

    def start(self) -> "Sampler":
        if self.interval_s and self.interval_s > 0 and self.urls:
            self._thread = threading.Thread(target=self._run, name="vllm-serving-sampler",
                                            daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.timeout_s + self.interval_s + 1.0)
            self._thread = None

    @property
    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()


def _endpoint_arg(s: str) -> Tuple[str, str]:
    if "=" not in s:
        raise argparse.ArgumentTypeError(f"expected name=URL, got {s!r}")
    name, url = s.split("=", 1)
    return name.strip(), url.strip()


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="vllm_serving",
        description="Bracket a command (e.g. `vllm bench serve`) with GET-only vLLM /metrics "
                    "(and optional DCGM) snapshots; write a vllm-serving-window/v1 JSON.")
    ap.add_argument("--vllm", action="append", type=_endpoint_arg, required=True,
                    metavar="NAME=URL", help="vLLM /metrics endpoint (repeatable)")
    ap.add_argument("--dcgm", metavar="URL", help="DCGM exporter /metrics URL")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--dcgm-pod", metavar="REGEX", help="select GPUs whose namespace/pod matches")
    g.add_argument("--dcgm-gpu", metavar="IDS", help="select GPU ids, e.g. 0,1")
    ap.add_argument("--sample", type=float, default=1.0, metavar="S",
                    help="gauge sampling interval in seconds (0 = end points only)")
    ap.add_argument("--max-time", type=float, default=DEFAULT_TIMEOUT_S, metavar="S",
                    help="per-request HTTP timeout in seconds (default 10)")
    ap.add_argument("--duration", type=float, default=None, metavar="S",
                    help="with no command: a passive window of S seconds")
    ap.add_argument("--require-idle", action="store_true",
                    help="refuse to start when any endpoint has num_requests_running > 0")
    ap.add_argument("--raw-dir", metavar="DIR",
                    help="also write the raw before/after exposition text (full URLs) here")
    ap.add_argument("--out", required=True, metavar="FILE", help="window JSON to write")
    ap.add_argument("command", nargs=argparse.REMAINDER,
                    help="-- command to run between the snapshots")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd and args.duration is None:
        print("vllm_serving: give a command after -- or --duration S", file=sys.stderr)
        return 2
    if args.dcgm and not (args.dcgm_pod or args.dcgm_gpu):
        print("vllm_serving: --dcgm needs --dcgm-pod or --dcgm-gpu", file=sys.stderr)
        return 2
    t = args.max_time
    endpoints = list(args.vllm)

    try:
        before = {u: snapshot(u, t) for _, u in endpoints}
        dcgm_before = snapshot(args.dcgm, t) if args.dcgm else None
    except ScrapeError as exc:
        print(f"vllm_serving: {exc}", file=sys.stderr)
        return 1
    if args.require_idle:
        busy = [(n, before[u].total("vllm:num_requests_running")) for n, u in endpoints]
        busy = [(n, v) for n, v in busy if v]
        if busy:
            print("vllm_serving: refusing (--require-idle): "
                  + ", ".join(f"{n} has {v:g} running" for n, v in busy), file=sys.stderr)
            return 3

    urls = [u for _, u in endpoints] + ([args.dcgm] if args.dcgm else [])
    sampler = Sampler(urls, interval_s=args.sample, timeout_s=t).start()
    exit_code: Optional[int] = None
    try:
        if cmd:
            exit_code = subprocess.run(cmd).returncode
        else:
            time.sleep(args.duration)
    finally:
        sampler.stop()

    try:
        after = {u: snapshot(u, t) for _, u in endpoints}
        dcgm_after = snapshot(args.dcgm, t) if args.dcgm else None
    except ScrapeError as exc:
        print(f"vllm_serving: {exc}", file=sys.stderr)
        return 1

    dcgm = None
    if dcgm_before is not None and dcgm_after is not None:
        dcgm = dcgm_window(dcgm_before, dcgm_after, samples=sampler.snaps.get(args.dcgm, []),
                           pod=args.dcgm_pod,
                           gpus=args.dcgm_gpu.split(",") if args.dcgm_gpu else None)
    windows = []
    for name, u in endpoints:
        w = serving_window(before[u], after[u], name=name, samples=sampler.snaps[u],
                           sample_s=args.sample or None, scrape_errors=sampler.errors[u],
                           dcgm=dcgm)
        w["bracket"] = {"command": cmd or None, "exit_code": exit_code,
                        "duration_s": args.duration if not cmd else None}
        windows.append(w)

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(windows[0] if len(windows) == 1 else windows, fh, indent=1)
        fh.write("\n")
    if args.raw_dir:
        os.makedirs(args.raw_dir, exist_ok=True)
        for name, u in endpoints:
            for tag, snap in (("before", before[u]), ("after", after[u])):
                with open(os.path.join(args.raw_dir, f"{name}.{tag}.txt"), "w") as fh:
                    fh.write(f"# url: {u}\n# t_unix: {snap.t_unix}\n{snap.text}")
        if dcgm_before is not None and dcgm_after is not None:
            for tag, snap in (("before", dcgm_before), ("after", dcgm_after)):
                with open(os.path.join(args.raw_dir, f"dcgm.{tag}.txt"), "w") as fh:
                    fh.write(f"# url: {args.dcgm}\n# t_unix: {snap.t_unix}\n{snap.text}")
    return exit_code if exit_code is not None else 0


if __name__ == "__main__":
    sys.exit(main())
