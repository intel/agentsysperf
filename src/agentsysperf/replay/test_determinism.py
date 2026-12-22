#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Replay determinism — the property every publishable cross-vendor number rests on.

The baseline measurement profile *refuses* a live LLM, because live-model variance
(~15%) exceeds the 5-20% hardware effect being compared. So every number a
cross-vendor claim can be built from arrives through this proxy, and until now
nothing tested that replaying one fixture twice produces the same run. The
existing replay tests (``storage/test_replay_wiring.py``) cover configuration
only — not one of them starts the proxy.

These drive the **real proxy subprocess**, because the interesting failure is not
the lookup. ``_handle_replay`` serves ``entry["response"]`` verbatim, so a *hit*
is byte-identical by construction. What breaks is the **key**: ``trial_key`` is a
hash of the first user message, and a real agent's prompt carries timestamps,
UUIDs, tmp paths and shell prompts that differ on every run. If ``_canon`` misses
one, the key moves, every lookup misses, and under ``strict_miss`` the run dies
with a fixture miss (HTTP 400, ``FIXTURE_MISS_STATUS``). That — not the serving
path — is what needs a regression test.

No network and no model: an in-process stub stands in for the upstream gateway
during the record pass, and each of its replies is distinct, so serving the
*wrong* fixture entry fails the comparison instead of passing silently.
"""

from __future__ import annotations

import json
import random
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Tuple

import httpx
import pytest

from agentsysperf.replay.fixture import FIXTURE_MISS_MARKER, FIXTURE_MISS_STATUS
from agentsysperf.replay.manager import ReplayProxy

# ── Harness ─────────────────────────────────────────────────────────────────


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _stub_upstream() -> Tuple[ThreadingHTTPServer, List[dict], str]:
    """An OpenAI-compatible upstream whose every reply differs.

    Distinct replies are the point: if replay ever serves entry *j* for request
    *i*, the content comparison fails. A stub that echoed one canned answer would
    pass that bug.
    """
    calls: List[dict] = []

    class _H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:  # noqa: N802  (http.server's spelling)
            n = int(self.headers.get("content-length", 0) or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            calls.append(body)
            i = len(calls)
            resp = {
                "id": f"chatcmpl-stub-{i}",
                "object": "chat.completion",
                "created": 1_700_000_000 + i,
                "model": body.get("model", "stub"),
                "choices": [{
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": f"stub reply {i}"},
                }],
                "usage": {"prompt_tokens": 10 + i, "completion_tokens": i,
                          "total_tokens": 10 + 2 * i},
            }
            raw = json.dumps(resp).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *a: Any) -> None:
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, calls, f"http://127.0.0.1:{srv.server_address[1]}"


@pytest.fixture(autouse=True)
def _localhost_is_never_proxied(monkeypatch):
    """The record hop uses ``trust_env=True`` on purpose — the real upstream may
    only be reachable through a corporate HTTP proxy. On a developer box that has
    ``HTTP_PROXY`` set, that would route the proxy->stub hop off-machine and this
    file would fail for a reason unrelated to determinism.
    """
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")


def _chat(base_url: str, messages: List[dict]) -> httpx.Response:
    # ``ReplayProxy.base_url`` already ends in ``/v1`` — that is the value handed
    # to agents as OPENAI_BASE_URL, so appending another is a 404, not a hit.
    return httpx.post(
        f"{base_url}/chat/completions",
        json={"model": "stub/model", "messages": messages},
        timeout=60, trust_env=False,
    )


def _healthz(proxy: ReplayProxy) -> dict:
    return httpx.get(f"http://{proxy.host}:{proxy.port}/healthz",
                     timeout=30, trust_env=False).json()


def _canonical(obj: Any) -> str:
    """Byte-comparable rendering — key order must not decide equality."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


#: Five trials, two turns each, shaped the way an agent's history actually grows:
#: turn index is the count of assistant messages, so the same trial is looked up
#: at turn 0 and again at turn 1.
def _conversations() -> List[List[dict]]:
    out: List[List[dict]] = []
    for t in range(5):
        first = [{"role": "user", "content": f"task {t}: make the failing test pass"}]
        out.append(list(first))
        out.append(first + [
            {"role": "assistant", "content": f"ran the tests for task {t}"},
            {"role": "user", "content": "continue"},
        ])
    return out


def _record(fixture: Path) -> Tuple[List[dict], List[dict]]:
    """Record the five trials against the stub. Returns (responses, upstream calls)."""
    srv, calls, upstream = _stub_upstream()
    try:
        with ReplayProxy(mode="record", fixture=fixture, upstream=upstream,
                         port=_free_port()) as proxy:
            got = []
            for msgs in _conversations():
                r = _chat(proxy.base_url, msgs)
                assert r.status_code == 200, r.text
                got.append(r.json())
        return got, calls
    finally:
        srv.shutdown()


def _replay(fixture: Path, conversations=None) -> Tuple[List[httpx.Response], Dict]:
    """Replay through a fresh proxy process. Returns (responses, /healthz)."""
    srv, calls, _ = _stub_upstream()          # started only to prove it is unused
    try:
        with ReplayProxy(mode="replay", fixture=fixture, port=_free_port()) as proxy:
            health = _healthz(proxy)
            out = [_chat(proxy.base_url, m)
                   for m in (conversations or _conversations())]
        assert calls == [], "replay reached an upstream; it must be hermetic"
        return out, health
    finally:
        srv.shutdown()


# ── The round trip ──────────────────────────────────────────────────────────


def test_two_replays_of_one_fixture_are_byte_identical(tmp_path):
    """The whole cross-vendor argument reduces to this: same fixture, same run.

    If this fails, a measured difference between two machines cannot be
    attributed to the machines.
    """
    fixture = tmp_path / "five_tasks.jsonl"
    recorded, upstream_calls = _record(fixture)
    assert len(upstream_calls) == 10, "5 trials x 2 turns should reach upstream once each"

    first, health_a = _replay(fixture)
    second, health_b = _replay(fixture)

    assert [r.status_code for r in first] == [200] * 10
    assert [r.status_code for r in second] == [200] * 10, (
        f"a {FIXTURE_MISS_STATUS} IS a fixture miss"
    )
    assert _canonical([r.json() for r in first]) == _canonical([r.json() for r in second])
    # Each process has its own instance value; everything else must match.
    assert health_a.pop("instance") != health_b.pop("instance")
    assert health_a == health_b
    assert (health_a["fixture_trials"], health_a["fixture_entries"]) == (5, 10)


def test_replay_returns_exactly_what_was_recorded(tmp_path):
    """Byte-identical between two replays is necessary but not sufficient: two
    replays could agree on the *wrong* answer. Anchor to the recording."""
    fixture = tmp_path / "f.jsonl"
    recorded, _ = _record(fixture)
    replayed, _ = _replay(fixture)
    assert _canonical([r.json() for r in replayed]) == _canonical(recorded)
    # And each turn got its own distinct reply, not one answer ten times.
    contents = [r.json()["choices"][0]["message"]["content"] for r in replayed]
    assert len(set(contents)) == 10, f"entries served non-uniquely: {contents}"


def test_the_record_pass_pins_temperature_to_zero(tmp_path):
    """Determinism starts at the recording: a fixture captured at the caller's
    temperature would bake one sample of a distribution into every later run."""
    fixture = tmp_path / "f.jsonl"
    _, upstream_calls = _record(fixture)
    assert {c.get("temperature") for c in upstream_calls} == {0.0}


def test_fixture_line_order_does_not_change_what_is_served(tmp_path):
    """The index is keyed by (trial_key, turn), so a fixture concatenated or
    re-sorted by any tool must replay identically. Order-dependence here would
    make a fixture's provenance part of its meaning."""
    fixture = tmp_path / "f.jsonl"
    _record(fixture)
    ordered, _ = _replay(fixture)

    lines = fixture.read_text().splitlines()
    random.Random(20260908).shuffle(lines)
    shuffled_path = tmp_path / "shuffled.jsonl"
    shuffled_path.write_text("\n".join(lines) + "\n")

    shuffled, _ = _replay(shuffled_path)
    assert _canonical([r.json() for r in shuffled]) == _canonical([r.json() for r in ordered])


# ── The key, which is what actually moves between runs ──────────────────────


#: One agent prompt, as it looks on two different runs. Every difference here is
#: a real volatile field ``_canon`` claims to strip: a trial-id suffix, a tmp
#: directory, an ISO timestamp, a UUID, a container shell prompt, and the pane
#: dump. A second run agrees with the first on none of them.
_VOLATILE = """Task fix-git__{sfx} in {tmp}.
Started at {ts} (request {uuid}).
{prompt} echo hello
Current terminal state:
{prompt} ls -la
total {n}
"""
_RUN_1 = dict(sfx="a1b2c3d", tmp="/tmp/tmpQ7x2Lm", ts="2026-09-08T11:22:33Z",
              uuid="3f2504e0-4f89-11d3-9a0c-0305e82c3301",
              prompt="root@8f14e45fce:/app#", n="48")
_RUN_2 = dict(sfx="9z8y7x6", tmp="/tmp/tmpAb91Zz", ts="2026-09-09T04:05:06Z",
              uuid="a1b2c3d4-e5f6-4789-abcd-0123456789ab",
              prompt="root@c4ca4238a0:/app#", n="52")


def test_a_second_run_with_fresh_timestamps_and_uuids_still_hits(tmp_path):
    """The end-to-end version of the canonicalizer's promise.

    Recorded on Monday's run, replayed on Tuesday's: different tmp dir, different
    trial suffix, different clock, different UUID, different container hostname in
    the shell prompt. Under strict replay a single missed pattern is a fixture
    miss and the run is lost, which is exactly how this layer's only stored evidence came to be
    total failure.
    """
    fixture = tmp_path / "volatile.jsonl"
    srv, calls, upstream = _stub_upstream()
    try:
        with ReplayProxy(mode="record", fixture=fixture, upstream=upstream,
                         port=_free_port()) as proxy:
            rec = _chat(proxy.base_url, [{"role": "user",
                                          "content": _VOLATILE.format(**_RUN_1)}])
            assert rec.status_code == 200, rec.text
    finally:
        srv.shutdown()

    got, _ = _replay(fixture, conversations=[
        [{"role": "user", "content": _VOLATILE.format(**_RUN_2)}]
    ])
    assert got[0].status_code == 200, (
        "a fresh run's prompt missed the fixture it recorded: "
        f"{got[0].text}"
    )
    assert _canonical(got[0].json()) == _canonical(rec.json())


def test_a_genuinely_different_task_is_a_loud_miss_not_a_blank_answer(tmp_path):
    """The other half of determinism: replay must not paper over a prompt it never
    recorded. A silent empty completion would let a run "succeed" having replayed
    nothing — the failure mode that makes a fixture's coverage unfalsifiable."""
    fixture = tmp_path / "f.jsonl"
    _record(fixture)
    got, _ = _replay(fixture, conversations=[
        [{"role": "user", "content": "a task that was never recorded at all"}]
    ])
    assert got[0].status_code == FIXTURE_MISS_STATUS
    assert FIXTURE_MISS_MARKER in got[0].text


def test_turn_is_the_assistant_message_count(tmp_path):
    """Two calls in one trial must not collide on one entry, or a multi-turn
    replay serves turn 0 forever and the trial silently loses its tail."""
    from agentsysperf.replay.proxy import _trial_key, _turn_index

    base = [{"role": "user", "content": "same opening message"}]
    grown = base + [{"role": "assistant", "content": "a"},
                    {"role": "user", "content": "b"}]
    assert _trial_key(base) == _trial_key(grown), "same trial"
    assert (_turn_index(base), _turn_index(grown)) == (0, 1), "different turns"
