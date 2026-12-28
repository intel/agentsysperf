#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Each ``run-streams`` task run's replay proxy logs to a file of its own.

A worker's task run inherits the rung's ``--output`` as its output directory
unchanged, and its proxy opened ``<output>/replay_proxy.log`` with ``w+b``, so the
proxies of a rung running at once each truncated the one file and wrote over the
others' lines. A task run's proxy now logs to
``<output>/<task run id>/replay_proxy.log``.

Two workers run at once here, each starting the real proxy subprocess for its task
run and replaying its own trial through it.
"""
from __future__ import annotations

import json
import queue
import re
import socket
import threading
from pathlib import Path

import httpx
import pytest

from agentsysperf import run_driver as rd
from agentsysperf.replay.proxy import _trial_key
from agentsysperf.run_driver import RunConfig, RunSummary
from agentsysperf.streams import orchestrator
from agentsysperf.streams.resources import ResourceBudget, TaskSlot

_CALLS = 300


def _messages(task: str) -> list:
    return [{"role": "system", "content": "s"}, {"role": "user", "content": f"solve {task}"}]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(autouse=True)
def _localhost_is_never_proxied(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")


@pytest.fixture
def fixture(tmp_path) -> Path:
    """One recorded reply for each of the tasks ``alpha`` and ``beta``."""
    path = tmp_path / "fixture.jsonl"
    reply = {"id": "c", "object": "chat.completion", "created": 0, "model": "m",
             "choices": [{"index": 0, "finish_reason": "stop",
                          "message": {"role": "assistant", "content": "ok"}}]}
    path.write_text("".join(
        json.dumps({"trial_key": _trial_key(_messages(task)), "turn": 0, "latency_ms": 0,
                    "wants_stream": False, "response": reply, "recorded_at": 0}) + "\n"
        for task in ("alpha", "beta")))
    return path


def test_two_concurrent_task_runs_log_to_distinct_intact_files(fixture, tmp_path,
                                                               monkeypatch):
    monkeypatch.setattr(orchestrator, "_docker_storage_stats", lambda: {})
    monkeypatch.setattr(orchestrator, "_cleanup_point_containers",
                        lambda _: {"containers_after": 0, "networks_after": 0})
    monkeypatch.setattr(orchestrator, "_record_point_metadata", lambda *_: None)
    both = threading.Barrier(2, timeout=60)

    def run(cfg: RunConfig) -> RunSummary:
        """What run_driver does with the proxy: start it for this task run, logging to
        cfg.proxy_log, else to replay_proxy.log in the output directory."""
        task = cfg.tasks[0].split("/")[-1]
        log_path = cfg.proxy_log or Path(cfg.output_dir) / "replay_proxy.log"
        with rd._maybe_proxy(cfg, log_path=log_path) as proxy:
            both.wait()                  # both proxies up, both logs open
            with httpx.Client(trust_env=False, timeout=10) as client:
                for _ in range(_CALLS):
                    r = client.post(f"{proxy.base_url}/chat/completions",
                                    json={"model": "m", "messages": _messages(task)})
                    assert r.status_code == 200, r.text
            both.wait()                  # neither stops while the other still logs
        return RunSummary(run_id=cfg.run_id, total=1, passed=1, records=0, db_path="db")

    monkeypatch.setattr(orchestrator, "run_benchmark", run)
    out = tmp_path / "out"
    base = RunConfig(run_id="point", output_dir=out, replay_mode="replay", fixture=fixture,
                     allow_unverified_fixture=True)
    results: queue.Queue = queue.Queue()
    raised: list = []

    def worker(stream_id: int, task: str) -> None:
        items: queue.Queue = queue.Queue()
        items.put((f"terminal-bench/{task}", 0))
        items.put(None)
        try:
            orchestrator._worker(orchestrator._WorkerArgs(
                stream_id=stream_id, slot=TaskSlot(1, ResourceBudget(())),
                task_queue=items, result_queue=results, base_cfg=base,
                proxy_port=_free_port()))
        except Exception as exc:  # noqa: BLE001 - reported below
            raised.append(exc)
            both.abort()

    threads = [threading.Thread(target=worker, args=(i, task))
               for i, task in enumerate(("alpha", "beta"))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
    assert not raised, raised
    assert [results.get_nowait()["error"] for _ in threads] == [None, None]

    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()) == [
        "point_s0_alpha/replay_proxy.log", "point_s1_beta/replay_proxy.log"]
    for run_id, task, other in (("point_s0_alpha", "alpha", "beta"),
                                ("point_s1_beta", "beta", "alpha")):
        text = (out / run_id / "replay_proxy.log").read_text()
        mine, theirs = _trial_key(_messages(task)), _trial_key(_messages(other))
        lines = text.splitlines()
        # Every line whole, as the proxy's logging wrote it, and every call of this
        # task run's own trial there, none of the other's.
        assert all(re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3} [A-Z]+ .+", line)
                   for line in lines), text[:2000]
        replays = [line for line in lines if " REPLAY " in line]
        assert len(replays) == _CALLS
        assert all(line.endswith(f" INFO REPLAY trial={mine} turn=0 lat=0ms")
                   for line in replays)
        assert theirs not in text
