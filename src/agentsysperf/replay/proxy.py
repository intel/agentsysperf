#!/usr/bin/env python3
#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""OpenAI-compatible record/replay proxy for deterministic agentic benchmarks.

This is the data-plane seam that isolates the CPU's signal from LLM
variance. An agent (Harbor/Terminus-2 in a container, or AgentSysPerf's own
LiteLLM loop) is pointed at this proxy via ``OPENAI_API_BASE``. The proxy
either forwards to a live upstream and captures the trajectory (record), or
serves byte-identical responses from a fixture (replay) so run-over-run
variance drops from ~±15% to ~±2% and the silicon difference becomes visible.

Promoted from ``harness/scripts/replay_proxy.py`` (an AWS-free local port of an
earlier AWS-based harness) into the package so the sweep runner and the
:class:`~agentsysperf.replay.manager.ReplayProxy` manager can drive it directly.

Modes:
  off      Return an empty assistant response instantly (no upstream, no
           latency). Isolates orchestration + tool execution from LLM time.
  replay   Serve responses from a fixture keyed by (trial_key, turn_index).
           Optional latency injection preserves wave-scheduling behaviour.
  record   Forward to upstream, capture the trajectory to a fixture file.

Replay validity (the part keying alone cannot give):
  Keying on (trial_key, turn) serves the recorded response for "turn N of this
  task" whatever the agent actually saw. If a command failed, or had not
  finished when the agent looked, the run has diverged from the recording and
  every later response answers a terminal state that does not exist. Record
  mode therefore stores a canonicalized fingerprint of each turn's observation
  (the messages since the last assistant turn); replay compares every incoming
  observation against it. --on-divergence abort (default) fails the trial with
  a permanent 422; flag serves the turn but counts it. Per-trial results are at
  GET /replay/stats, and a run with any divergence is stamped invalid.

Trial identification (the determinism mechanism):
  trial_key  = sha256(first user message, canonicalized) truncated to 16 hex.
               Canonicalization strips per-trial volatile strings (hostnames,
               timestamps, UUIDs, tmp dirs) so the SAME task hashes identically
               across replay hosts.
  turn_index = count of assistant messages already in request.messages.

Run standalone:
  python -m agentsysperf.replay.proxy --mode off --port 4001
  python -m agentsysperf.replay.proxy --mode replay --fixture fixture.jsonl --port 4001
  python -m agentsysperf.replay.proxy --mode record --fixture run.jsonl --upstream http://localhost:4000 --host 127.0.0.1 --port 4001
"""
from __future__ import annotations

import argparse
import asyncio
import difflib
import hashlib
import ipaddress
import json
import logging
import os
import re
import threading
import time
from collections import defaultdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
import httpx
import uvicorn

from agentsysperf.replay.fixture import (
    COMMAND_WAIT_MODES,
    FIXTURE_MISS_HEADER,
    FIXTURE_MISS_MARKER,
    FIXTURE_MISS_STATUS,
    REPLAY_DIVERGENCE_HEADER,
    REPLAY_DIVERGENCE_MARKER,
    REPLAY_DIVERGENCE_STATUS,
)
from agentsysperf.replay.manager import INSTANCE_ENV

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("agentsysperf.replay.proxy")

app = FastAPI()

# Runtime state — set by main() from CLI args (or env when launched by the
# ReplayProxy manager as a subprocess).
_MODE = "off"
_UPSTREAM_URL = ""
_FIXTURE_PATH: Path | None = None
_STRICT_MISS = True
_INJECT_LATENCY = False
_REPLAY_TRIAL = None  # If set, always serve from this trial key (flexible mode).
# From INSTANCE_ENV, set by the ReplayProxy manager, and echoed by /healthz, so the
# manager knows the answer came from the process it started. None when run standalone.
_INSTANCE: str | None = None
_ON_DIVERGENCE = "abort"        # abort | flag
_DIVERGENCE_THRESHOLD = 0.95    # difflib ratio below which an observation diverged
_ALLOW_UNVERIFIED = False       # replay a fixture with no observation fingerprints
_COMMAND_WAIT = "fixed"         # how the agent waits for commands (recorded/checked)
# Per-trial replay validity: {trial_key: {...}} — see _note_check().
_stats: dict = {}
_stats_lock = threading.Lock()
# Divergence verdicts already counted, keyed (trial_key, turn, observation sha).
# A diverged turn is permanent, but clients retry it anyway (Terminus-2 retries
# any exception 3x), so a repeat of the same request must re-raise without
# being counted again.
_diverged_seen: dict = {}
# Longest observation compared character by character. Beyond it the compare
# uses the head and the tail, where a command's outcome is printed. The hash
# check still covers the whole observation.
_MAX_COMPARE_CHARS = 16_000

# In-memory fixture index: {trial_key: {turn_index: entry}}
_fixture = defaultdict(dict)
_write_lock = threading.Lock()

# Canonicalization patterns — strip per-trial volatile strings so same-task
# prompts hash identically across replay hosts.
#
# CRITICAL — these replacement strings are part of what gets hashed into the
# trial_key, so they MUST match byte-for-byte the proxy that RECORDED the
# fixture being replayed. These are the canonical strip patterns for
# Terminal-Bench.
_CANON_STRIPS = [
    (re.compile(r"Current terminal state:.*", re.DOTALL), "[TERMINAL_STATE_STRIPPED]"),
    (re.compile(r"[a-z]+@[a-f0-9]{8,}:[\S]*[#$]"), "[SHELL_PROMPT]"),
    (re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?"), "[TIMESTAMP]"),
    (re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"), "[UUID]"),
    (re.compile(r"__[A-Za-z0-9]{7}\b"), "__[TRIAL_SFX]"),
    # NOT a filesystem path on this host, and deliberately NOT rooted at
    # tempfile.gettempdir(): this is a canonicalization TOKEN that is hashed
    # into trial_key, and it matches tmpdir paths that appeared in the
    # RECORDED transcript (inside the agent's container, where /tmp is /tmp).
    # Making it depend on this host's TMPDIR would change every trial_key and
    # miss every fixture lookup. Leave the literal alone. See the CRITICAL note
    # at the top of _CANON_STRIPS.
    # hashed token, not a path
    (re.compile(r"/tmp/tmp[A-Za-z0-9_]+"), "/tmp/[TMP]"),  # nosec B108
]


def _canon(text: str) -> str:
    for pat, repl in _CANON_STRIPS:
        text = pat.sub(repl, text)
    return text


# Observation canonicalization. Unlike _CANON_STRIPS (trial identity), the
# terminal state is KEPT: it is the thing being compared. Only tokens that
# legitimately differ between a correct run on host A and host B are masked:
# per-trial identifiers and timing figures, which a faster CPU changes by
# definition. Anything else that differs is a real divergence.
_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07]*\x07")
_OBS_STRIPS = [p for p in _CANON_STRIPS if p[1] != "[TERMINAL_STATE_STRIPPED]"] + [
    # A shell prompt on any host name. _CANON_STRIPS knows only a Docker container's
    # hex id; a sandbox pod's prompt carries the pod name, which is new every trial.
    (re.compile(r"\b[a-z_][a-z0-9_-]*@[A-Za-z0-9][A-Za-z0-9.-]*:[~/]\S*?[#$](?=\s|$)"),
     "[SHELL_PROMPT]"),
    # `time` output and elapsed-time figures: real 0m1.234s, 12.5s, 340ms, 1:02.33
    (re.compile(r"\b\d+m\d+(?:\.\d+)?s\b"), "[DUR]"),
    (re.compile(r"\b\d+(?:\.\d+)?\s?(?:ms|us|µs|ns|s|sec|secs|seconds)\b"), "[DUR]"),
    (re.compile(r"\b\d+:\d{2}(?::\d{2})?\.\d+\b"), "[DUR]"),
    # Throughput figures (pip/curl/wget progress): 12.3 MB/s, 456kB/s, 1.2 it/s
    (re.compile(r"\b\d+(?:\.\d+)?\s?[kKMG]?i?B/s\b|\b\d+(?:\.\d+)?\s?it/s\b"), "[RATE]"),
    # Progress percentages and bars
    (re.compile(r"\b\d{1,3}(?:\.\d+)?%"), "[PCT]"),
    (re.compile(r"[━█▏▎▍▌▋▊▉#=\-]{6,}>?"), "[BAR]"),
    # Wall-clock times of day and memory addresses
    (re.compile(r"\b\d{2}:\d{2}:\d{2}\b"), "[TIME]"),
    (re.compile(r"\b0x[0-9a-fA-F]{6,}\b"), "[ADDR]"),
]


def _content_text(content) -> str:
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""


def _observation(messages: list) -> str:
    """Canonical text of what the agent saw since its last assistant turn.

    Turn 0 has no assistant message, so its observation is the initial prompt.
    """
    last = -1
    for i, m in enumerate(messages):
        if m.get("role") == "assistant":
            last = i
    parts = [_content_text(m.get("content")) for m in messages[last + 1:]
             if m.get("role") != "assistant"]
    return _mask_observation("\n".join(parts))


def _mask_observation(text: str) -> str:
    text = _ANSI.sub("", text)
    for pat, repl in _OBS_STRIPS:
        text = pat.sub(repl, text)
    return re.sub(r"\s+", " ", text).strip()


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def _scripted_wait_s(resp: dict) -> float:
    """Sum of the fixed sleeps a Terminus-2 response asks for (0 if none).

    Terminus-2 replies with JSON ``{"commands": [{"keystrokes", "duration"}]}``
    and, in its stock form, sleeps each ``duration`` (capped at 60 s) instead
    of waiting for the command. That time is idle on a fast host, so reports
    must be able to separate it from work.
    """
    total = 0.0
    for ch in resp.get("choices", []) or []:
        content = _content_text((ch.get("message") or {}).get("content"))
        start = content.find("{")
        if start < 0:
            continue
        try:
            obj = json.loads(content[start:content.rfind("}") + 1])
        except ValueError:
            continue
        for cmd in obj.get("commands", []) if isinstance(obj, dict) else []:
            try:
                total += min(float(cmd.get("duration", 0) or 0), 60.0)
            except (TypeError, ValueError, AttributeError):
                continue
    return round(total, 3)


def _trial_stats(trial_key: str) -> dict:
    return _stats.setdefault(trial_key, {
        "turns_checked": 0, "turns_unverified": 0, "diverged_turns": [],
        "first_diverged_turn": None, "min_similarity": 1.0,
        "scripted_wait_s": 0.0, "aborted": False,
        "turns_served": 0, "misses": 0, "turns_flexible": 0,
    })


def _clip(text: str) -> str:
    if len(text) <= _MAX_COMPARE_CHARS:
        return text
    half = _MAX_COMPARE_CHARS // 2
    return text[:half] + "\n...\n" + text[-half:]


def _similarity(recorded: str, seen: str) -> float:
    """difflib ratio, with cheap upper bounds tried first (they never under-
    estimate, so a bound below the threshold is already a divergence)."""
    sm = difflib.SequenceMatcher(None, _clip(recorded), _clip(seen), autojunk=False)
    for bound in (sm.real_quick_ratio, sm.quick_ratio):
        r = bound()
        if r < _DIVERGENCE_THRESHOLD:
            return r
    return sm.ratio()


def _note_served(trial_key: str, entry: dict) -> None:
    """Count a turn whose recorded response was actually returned."""
    with _stats_lock:
        st = _trial_stats(trial_key)
        st["turns_served"] += 1
        # In completion mode the agent waits for each command to finish, so the
        # recorded durations are not idle sleeps and are not summed.
        if _COMMAND_WAIT != "completion":
            st["scripted_wait_s"] = round(
                st["scripted_wait_s"] + float(entry.get("scripted_wait_s", 0.0)), 3)


def _note_miss(trial_key: str) -> None:
    with _stats_lock:
        _trial_stats(trial_key)["misses"] += 1


def _check_observation(trial_key: str, turn: int, entry: dict, messages: list):
    """Compare this request's observation with the recorded one.

    Returns ``(diverged, similarity, detail)``; updates per-trial stats.
    """
    recorded = entry.get("observation")
    if recorded is None or "observation_sha" not in entry:
        with _stats_lock:
            _trial_stats(trial_key)["turns_unverified"] += 1
        return False, None, "unverified (fixture entry has no observation)"
    seen = _observation(messages)
    seen_sha = _sha(seen)
    with _stats_lock:
        prior = _diverged_seen.get((trial_key, turn, seen_sha))
    if prior is not None:
        return prior  # retry of a request already counted as diverged
    with _stats_lock:
        _trial_stats(trial_key)["turns_checked"] += 1
    if seen_sha == entry["observation_sha"]:
        return False, 1.0, "identical"
    # Masked again: a fixture from a release with fewer masks holds what they now hide.
    ratio = _similarity(_mask_observation(recorded), seen)
    diverged = ratio < _DIVERGENCE_THRESHOLD
    with _stats_lock:
        st = _trial_stats(trial_key)
        st["min_similarity"] = round(min(st["min_similarity"], ratio), 4)
        if diverged:
            st["diverged_turns"].append(turn)
            if st["first_diverged_turn"] is None:
                st["first_diverged_turn"] = turn
    detail = (f"observation similarity {ratio:.3f} vs threshold "
              f"{_DIVERGENCE_THRESHOLD:.3f}")
    if diverged:
        with _stats_lock:
            _diverged_seen[(trial_key, turn, seen_sha)] = (diverged, ratio, detail)
    return diverged, ratio, detail


def replay_report() -> dict:
    """Run-level replay validity summary (served at GET /replay/stats)."""
    with _stats_lock:
        trials = {k: dict(v, diverged_turns=list(v["diverged_turns"])) for k, v in _stats.items()}
    diverged = sorted(k for k, v in trials.items() if v["diverged_turns"])
    unverified = sorted(k for k, v in trials.items()
                        if v["turns_unverified"] or v["turns_flexible"])
    missed = sorted(k for k, v in trials.items() if v["misses"])
    served = sum(v["turns_served"] for v in trials.values())
    valid = _MODE != "replay" or (
        served > 0 and not diverged and not unverified and not missed)
    return {
        "mode": _MODE,
        "on_divergence": _ON_DIVERGENCE,
        "threshold": _DIVERGENCE_THRESHOLD,
        "command_wait": _COMMAND_WAIT,
        "trials": trials,
        "diverged_trials": diverged,
        "unverified_trials": unverified,
        "missed_trials": missed,
        "turns_served": served,
        "flexible_trial": _REPLAY_TRIAL,
        "valid": valid,
        "scripted_wait_s_total": round(sum(v["scripted_wait_s"] for v in trials.values()), 3),
        "scripted_wait_counted": _COMMAND_WAIT != "completion",
    }


def _miss_detail(trial_key: str, turn: int, *, flexible: bool = False) -> str:
    """Build a miss message that names what was asked for and what exists.

    The trial_key alone is not actionable — it is a hash. Listing the turns held
    for that trial separates "wrong task" (trial absent entirely) from "ran off
    the end of a recorded trajectory" (trial present, turn beyond its last).
    """
    have = sorted(_fixture.get(trial_key, {}).keys())
    if not have:
        known = sorted(_fixture)
        detail = (f"trial not in fixture at all; {len(known)} trial(s) loaded"
                  f" from {_FIXTURE_PATH}: {known}")
    else:
        detail = f"trial has turns {have[0]}..{have[-1]} ({len(have)} entries), asked for {turn}"
    prefix = "FLEX " if flexible else ""
    return (f"{prefix}{FIXTURE_MISS_MARKER}: trial={trial_key} turn={turn} — {detail}. "
            f"This is permanent, not transient: retrying cannot help.")


def _miss(trial_key: str, turn: int, detail: str) -> HTTPException:
    """The 400 a miss is answered with, its header naming the fixture and the request key."""
    said = json.dumps({"fixture": str(_FIXTURE_PATH), "trial": trial_key, "turn": turn})
    return HTTPException(FIXTURE_MISS_STATUS, detail, headers={FIXTURE_MISS_HEADER: said})


def _trial_key(messages: list) -> str:
    for m in messages:
        if m.get("role") == "user":
            content = m.get("content", "")
            if isinstance(content, list):
                content = "".join(p.get("text", "") for p in content if p.get("type") == "text")
            return hashlib.sha256(_canon(content).encode("utf-8", "replace")).hexdigest()[:16]
    return "no_user_msg"


def _turn_index(messages: list) -> int:
    return sum(1 for m in messages if m.get("role") == "assistant")


def _load_fixture(path: Path | None) -> int:
    if not path or not path.exists():
        if _MODE == "record":
            log.info(f"Recording to a new fixture {path}.")
        else:
            log.warning(f"Fixture {path} not found; replay will miss on every call.")
        return 0
    n = 0
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                e = json.loads(line)
                _fixture[e["trial_key"]][e["turn"]] = e
                n += 1
            except Exception as ex:
                log.warning(f"Bad fixture line: {ex}")
    log.info(f"Loaded {n} entries across {len(_fixture)} trials from {path}")
    return n


def _empty_response(model: str = "off-mode") -> dict:
    return {
        "id": "chatcmpl-off",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": ""},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


def _response_to_sse(resp: dict) -> StreamingResponse:
    cid = resp.get("id", "chatcmpl-replay")
    created = resp.get("created", int(time.time()))
    model = resp.get("model", "replay")
    choices_in = resp.get("choices", [])

    async def gen():
        for i, ch in enumerate(choices_in):
            role = ch.get("message", {}).get("role", "assistant")
            yield f'data: {json.dumps({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [{"index": i, "delta": {"role": role}, "finish_reason": None}]})}\n\n'
        for i, ch in enumerate(choices_in):
            content = ch.get("message", {}).get("content", "") or ""
            if content:
                yield f'data: {json.dumps({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [{"index": i, "delta": {"content": content}, "finish_reason": None}]})}\n\n'
            tool_calls = ch.get("message", {}).get("tool_calls")
            if tool_calls:
                yield f'data: {json.dumps({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [{"index": i, "delta": {"tool_calls": tool_calls}, "finish_reason": None}]})}\n\n'
        for i, ch in enumerate(choices_in):
            yield f'data: {json.dumps({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [{"index": i, "delta": {}, "finish_reason": ch.get("finish_reason", "stop")}]})}\n\n'
        yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


# --- Mode handlers ---

async def _handle_off(body: dict):
    """Return an empty response instantly. The agent still executes tools."""
    wants_stream = bool(body.get("stream", False))
    trial_key = _trial_key(body.get("messages", []))
    turn = _turn_index(body.get("messages", []))
    log.info(f"OFF trial={trial_key} turn={turn}")
    resp = _empty_response()
    if wants_stream:
        return _response_to_sse(resp)
    return resp


def _enforce_observation(trial_key: str, turn: int, entry: dict, messages: list) -> None:
    """Apply the divergence policy; raise a permanent 422 under ``abort``."""
    diverged, _ratio, detail = _check_observation(trial_key, turn, entry, messages)
    if not diverged:
        return
    msg = (f"{REPLAY_DIVERGENCE_MARKER}: trial={trial_key} turn={turn} — {detail}. "
           f"This host's command output differs from the recording (a command "
           f"failed, or had not finished when the agent looked), so the recorded "
           f"next response does not apply. This is permanent, not transient.")
    if _ON_DIVERGENCE == "abort":
        with _stats_lock:
            _trial_stats(trial_key)["aborted"] = True
        log.error(msg)
        said = json.dumps({"fixture": str(_FIXTURE_PATH), "trial": trial_key,
                           "turn": turn, "detail": detail})
        raise HTTPException(REPLAY_DIVERGENCE_STATUS, msg,
                            headers={REPLAY_DIVERGENCE_HEADER: said})
    log.warning("FLAGGED " + msg)


async def _handle_replay(body: dict):
    wants_stream = bool(body.get("stream", False))
    trial_key = _trial_key(body.get("messages", []))
    turn = _turn_index(body.get("messages", []))

    # Flexible mode: serve from a specific fixture trial regardless of prompt hash.
    if _REPLAY_TRIAL:
        entry = _fixture.get(_REPLAY_TRIAL, {}).get(turn)
        if entry is None:
            detail = _miss_detail(_REPLAY_TRIAL, turn, flexible=True)
            log.error(detail)
            _note_miss(_REPLAY_TRIAL)
            if _STRICT_MISS:
                raise _miss(_REPLAY_TRIAL, turn, detail)
            resp = _empty_response()
        else:
            # Flexible mode serves one trial's responses to a different prompt
            # by design, so observations cannot match and are not checked. The
            # turns are counted as unverified: the run is never reported valid.
            with _stats_lock:
                _trial_stats(_REPLAY_TRIAL)["turns_flexible"] += 1
            _note_served(_REPLAY_TRIAL, entry)
            if _INJECT_LATENCY:
                await asyncio.sleep(entry["latency_ms"] / 1000.0)
            resp = entry["response"]
            log.info(f'FLEX trial={_REPLAY_TRIAL} turn={turn} lat={entry["latency_ms"]}ms')
    else:
        entry = _fixture.get(trial_key, {}).get(turn)
        if entry is None:
            detail = _miss_detail(trial_key, turn)
            log.error(detail)
            _note_miss(trial_key)
            if _STRICT_MISS:
                raise _miss(trial_key, turn, detail)
            resp = _empty_response()
        else:
            # The compare is CPU-bound; keep it off the event loop so one long
            # observation does not stall every other agent's request.
            await asyncio.to_thread(
                _enforce_observation, trial_key, turn, entry, body.get("messages", []))
            _note_served(trial_key, entry)
            if _INJECT_LATENCY:
                await asyncio.sleep(entry["latency_ms"] / 1000.0)
            resp = entry["response"]
            log.info(f'REPLAY trial={trial_key} turn={turn} lat={entry["latency_ms"]}ms')

    if wants_stream:
        return _response_to_sse(resp)
    return resp


async def _handle_record(body: dict, headers: dict):
    wants_stream = bool(body.get("stream", False))
    upstream_req = {**body, "stream": False}
    upstream_req.pop("stream_options", None)
    upstream_req["temperature"] = 0.0  # deterministic sampling on the record pass

    # Build the upstream URL without doubling /v1: if the configured upstream
    # already ends in /v1 (e.g. an OpenAI-compatible gateway base URL), append
    # only /chat/completions; otherwise add the full /v1/chat/completions.
    base = _UPSTREAM_URL
    url = (f"{base}/chat/completions" if base.endswith("/v1")
           else f"{base}/v1/chat/completions")
    fwd_headers = {k: v for k, v in headers.items()
                   if k.lower() not in ("host", "content-length", "accept-encoding")}
    # The agent only has the proxy's dummy key. Replace Authorization with the
    # REAL upstream credential (set on the proxy process env by the run driver),
    # so record-mode reaches an authenticated gateway (e.g. Bedrock).
    _upstream_key = os.environ.get("AGENTSYSPERF_UPSTREAM_KEY") or os.environ.get("OPENAI_API_KEY")
    if _upstream_key:
        fwd_headers = {k: v for k, v in fwd_headers.items() if k.lower() != "authorization"}
        fwd_headers["Authorization"] = f"Bearer {_upstream_key}"

    t0 = time.time()
    # trust_env=True (default): the upstream LLM gateway may be an EXTERNAL host
    # reachable ONLY via the corporate HTTP(S)_PROXY (e.g. Bedrock on this
    # network has no direct egress). NO_PROXY must list localhost so the
    # inbound agent->proxy hop is NOT proxied, but the proxy->upstream hop is.
    async with httpx.AsyncClient(timeout=900) as client:
        r = await client.post(url, json=upstream_req, headers=fwd_headers)
    latency_ms = int((time.time() - t0) * 1000)
    trial_key = _trial_key(body.get("messages", []))
    turn = _turn_index(body.get("messages", []))
    if r.status_code >= 400:
        # The upstream's own status and body, so the agent reads the cause the endpoint
        # gave (a 400 is the model's limit, a 401 the key, a 5xx the endpoint) as it does
        # on a live run. A 500 for every one of them made each a failure of the endpoint.
        # Not recorded: the fixture holds replies.
        log.warning(f"UPSTREAM {r.status_code} trial={trial_key} turn={turn} "
                    f"lat={latency_ms}ms, passed through, not recorded")
        try:
            content = r.json()
        except ValueError:
            content = {"error": {"message": r.text, "code": r.status_code}}
        retry = {k: v for k, v in r.headers.items()
                 if k.lower() in ("retry-after", "retry-after-ms")}
        return JSONResponse(status_code=r.status_code, content=content, headers=retry)
    r.raise_for_status()
    resp = r.json()

    observation = _observation(body.get("messages", []))
    entry = {
        "trial_key": trial_key, "turn": turn,
        "latency_ms": latency_ms, "wants_stream": wants_stream,
        "response": resp, "recorded_at": int(time.time()),
        "observation": observation,
        "observation_sha": _sha(observation),
        "command_wait": _COMMAND_WAIT,
        "scripted_wait_s": _scripted_wait_s(resp),
    }
    with _write_lock:
        _FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with _FIXTURE_PATH.open("a") as f:
            f.write(json.dumps(entry) + "\n")
        _fixture[trial_key][turn] = entry
    log.info(f"RECORD trial={trial_key} turn={turn} lat={latency_ms}ms")

    if wants_stream:
        return _response_to_sse(resp)
    return resp


# --- Endpoints ---

@app.get("/v1/models")
async def list_models():
    return {"object": "list", "data": [
        {"id": "agentsysperf-proxy", "object": "model", "owned_by": "local"}
    ]}


@app.post("/v1/chat/completions")
async def chat_completions(req: Request):
    body = await req.json()
    headers = dict(req.headers)
    try:
        if _MODE == "off":
            return await _handle_off(body)
        elif _MODE == "replay":
            return await _handle_replay(body)
        elif _MODE == "record":
            return await _handle_record(body, headers)
        else:
            raise HTTPException(500, f"unknown mode: {_MODE}")
    except HTTPException:
        raise
    except Exception as e:
        log.exception("proxy error")
        return JSONResponse(status_code=500, content={"error": {"message": str(e)}})


@app.get("/healthz")
async def healthz():
    rep = replay_report()
    return {
        "mode": _MODE,
        "fixture_trials": len(_fixture),
        "fixture_entries": sum(len(v) for v in _fixture.values()),
        "upstream": _UPSTREAM_URL if _MODE == "record" else None,
        "instance": _INSTANCE,
        "replay_valid": rep["valid"],
        "diverged_trials": len(rep["diverged_trials"]),
    }


@app.get("/replay/stats")
async def replay_stats():
    return replay_report()


def _replay_gate() -> str | None:
    """Why the loaded fixture must not be replayed under current settings."""
    entries = [e for turns in _fixture.values() for e in turns.values()]
    legacy = sum(1 for e in entries if "observation_sha" not in e)
    if legacy and not _ALLOW_UNVERIFIED:
        return (f"{legacy}/{len(entries)} fixture entries carry no observation "
                f"fingerprint, so this replay could not detect divergence. "
                f"Re-record the fixture, or pass --allow-unverified-fixture "
                f"(every trial is then reported unverified).")
    modes = {e.get("command_wait") for e in entries if "command_wait" in e}
    if modes and modes != {_COMMAND_WAIT}:
        return (f"fixture was recorded with command_wait={sorted(modes)} but this "
                f"replay runs with --command-wait {_COMMAND_WAIT}; the recorded "
                f"trajectory does not apply.")
    return None


def is_loopback(host: str) -> bool:
    """Whether *host* is a loopback address (or ``localhost``)."""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def main(argv: list[str] | None = None) -> None:
    global _MODE, _UPSTREAM_URL, _FIXTURE_PATH, _STRICT_MISS, _INJECT_LATENCY, _REPLAY_TRIAL
    global _INSTANCE
    global _ON_DIVERGENCE, _DIVERGENCE_THRESHOLD, _ALLOW_UNVERIFIED, _COMMAND_WAIT

    p = argparse.ArgumentParser(description="AgentSysPerf record/replay proxy")
    p.add_argument("--mode", choices=["off", "replay", "record"], default="off")
    p.add_argument("--port", type=int, default=4001)
    # All interfaces by default because the agent under test frequently runs
    # inside a container and reaches this proxy over the docker bridge gateway,
    # which a loopback bind does not answer. Replay and off modes hold no
    # credentials. Record mode does: it forwards with the upstream key, so it
    # refuses any bind but loopback (below).
    # container agents dial the bridge gateway
    p.add_argument("--host", default="0.0.0.0")  # nosec B104
    p.add_argument("--fixture", type=Path, default=None)
    p.add_argument("--upstream", default="http://127.0.0.1:4000")
    p.add_argument("--inject-latency", action="store_true", default=False)
    p.add_argument("--no-strict", action="store_true", default=False)
    p.add_argument("--replay-trial", default=None,
                   help="Serve responses from this specific fixture trial key "
                        "(ignores prompt hash matching). Use for flexible replay.")
    p.add_argument("--on-divergence", choices=["abort", "flag"], default="abort",
                   help="Replay: what to do when this host's observation differs "
                        "from the recorded one (default abort: fail the trial)")
    p.add_argument("--divergence-threshold", type=float, default=0.95,
                   help="Replay: canonical-observation similarity (0-1) below "
                        "which a turn has diverged (identical hashes always pass)")
    p.add_argument("--allow-unverified-fixture", action="store_true", default=False,
                   help="Replay a fixture with no observation fingerprints "
                        "(legacy); every trial is then reported unverified")
    p.add_argument("--command-wait", choices=list(COMMAND_WAIT_MODES), default="fixed",
                   help="How the agent waits for commands; recorded in the "
                        "fixture and checked on replay")
    args = p.parse_args(argv)

    # Record mode appends every captured turn to the fixture file, and with no
    # path the first recorded request failed on _FIXTURE_PATH.parent instead
    # of at startup.
    if args.mode == "record" and args.fixture is None:
        p.error("--fixture is required when --mode record")
    # Record mode signs every forwarded request with the upstream key: on any
    # address but loopback, whoever can reach the port spends that key.
    if args.mode == "record" and not is_loopback(args.host):
        p.error(f"--mode record forwards with the upstream key, so it binds loopback "
                f"only; got --host {args.host} (use 127.0.0.1)")

    _MODE = args.mode
    _UPSTREAM_URL = args.upstream.rstrip("/")
    _FIXTURE_PATH = args.fixture
    _STRICT_MISS = not args.no_strict
    _INJECT_LATENCY = args.inject_latency
    _REPLAY_TRIAL = args.replay_trial
    _INSTANCE = os.environ.get(INSTANCE_ENV)
    _ON_DIVERGENCE = args.on_divergence
    _DIVERGENCE_THRESHOLD = args.divergence_threshold
    _ALLOW_UNVERIFIED = args.allow_unverified_fixture
    _COMMAND_WAIT = args.command_wait

    if _MODE in ("replay", "record") and _FIXTURE_PATH:
        _load_fixture(_FIXTURE_PATH)

    if _MODE == "replay":
        problem = _replay_gate()
        if problem:
            p.error(problem)

    if _REPLAY_TRIAL:
        if _REPLAY_TRIAL in _fixture:
            log.info(f"Flexible replay: serving from trial={_REPLAY_TRIAL} "
                     f"({len(_fixture[_REPLAY_TRIAL])} turns)")
        else:
            log.warning(f"Flexible replay: trial={_REPLAY_TRIAL} not found in fixture!")
            log.info(f"Available trials: {sorted(_fixture.keys())}")

    log.info(f"Starting proxy: mode={_MODE} port={args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
