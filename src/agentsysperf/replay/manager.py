#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""ReplayProxy — start/stop the record/replay proxy as a subprocess.

The proxy is launched as its own process (``python -m agentsysperf.replay.proxy``)
rather than in-process because uvicorn owns the event loop and the proxy must
outlive any single agent call. The manager:

  * launches the proxy in the requested mode, on a free port unless one is
    given,
  * health-checks ``/healthz`` so a misconfigured fixture fails loudly at
    setup, not mid-sweep, and refuses an answer from any process but the one
    it started,
  * sends the proxy's output to a file (``log_path``, else an unnamed
    temporary file), never to a pipe nobody reads,
  * exposes the ``OPENAI_API_BASE`` / ``OPENAI_BASE_URL`` env the agent (or
    Harbor ``--ae`` flags) must point at,
  * tears the proxy down on context exit.

Usage::

    with ReplayProxy(mode="replay", fixture=Path("fixture.jsonl")) as proxy:
        env = {**os.environ, **proxy.env}        # OPENAI_API_BASE -> the proxy
        subprocess.run(harbor_cmd, env=env)      # agent's LLM calls are replayed
"""
from __future__ import annotations

import logging
import os
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, Optional

import httpx

log = logging.getLogger(__name__)

#: The proxy's /healthz echoes this variable's value, which the manager sets to a
#: fresh random value for each start, so the answer is known to come from the
#: process it started.
INSTANCE_ENV = "AGENTSYSPERF_PROXY_INSTANCE"


def _free_port(host: str) -> int:
    """A port nothing is bound to on ``host`` now. Another process can still take it
    before the proxy binds it; the instance check then refuses that answer."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


class ReplayProxy:
    """Context manager around the record/replay proxy subprocess."""

    def __init__(
        self,
        *,
        mode: str = "off",
        fixture: Optional[Path] = None,
        upstream: str = "http://127.0.0.1:4000",
        upstream_key: Optional[str] = None,
        port: Optional[int] = None,
        host: str = "127.0.0.1",
        advertise_host: Optional[str] = None,
        inject_latency: bool = False,
        strict_miss: bool = True,
        startup_timeout_s: float = 15.0,
        log_path: Optional[Path] = None,
        on_divergence: str = "abort",
        divergence_threshold: float = 0.95,
        allow_unverified_fixture: bool = False,
        command_wait: str = "fixed",
    ) -> None:
        if mode not in ("off", "replay", "record"):
            raise ValueError(f"unknown mode: {mode!r}")
        if mode == "replay" and fixture is None:
            raise ValueError("replay mode requires a fixture path")
        if mode == "replay" and not Path(fixture).exists():
            raise FileNotFoundError(f"fixture not found: {fixture}")
        self.mode = mode
        self.fixture = Path(fixture) if fixture else None
        self.upstream = upstream
        # Real upstream credential for record mode (the proxy re-signs the
        # Authorization header; the agent only ever sees the dummy key).
        self.upstream_key = upstream_key
        #: None until start() picks a free port. A fixed default (4001) let two runs
        #: on one host share the first one's proxy, see _wait_healthy.
        self.port = port
        self.host = host
        # The address agents DIAL (vs `host`, the bind address). For an agent
        # running inside a Docker container, 127.0.0.1 is the CONTAINER's
        # loopback — it must reach the host proxy via the docker bridge gateway
        # (e.g. 172.17.0.1). Defaults to `host` for the in-process/host case.
        self.advertise_host = advertise_host or host
        self.inject_latency = inject_latency
        self.strict_miss = strict_miss
        self.startup_timeout_s = startup_timeout_s
        #: Where the proxy's stdout and stderr go, a line per model call; replaced
        #: at each start. None = an unnamed temporary file, gone at stop().
        self.log_path = Path(log_path) if log_path else None
        self._log = None
        self._instance: Optional[str] = None
        if on_divergence not in ("abort", "flag"):
            raise ValueError(f"on_divergence must be abort|flag, got {on_divergence!r}")
        self.on_divergence = on_divergence
        self.divergence_threshold = divergence_threshold
        self.allow_unverified_fixture = allow_unverified_fixture
        self.command_wait = command_wait
        # Filled from GET /replay/stats when the proxy stops: per-trial
        # observation checks, divergences, scripted-wait totals, "valid".
        self.replay_report: Optional[dict] = None
        self._proc: Optional[subprocess.Popen] = None

    @property
    def base_url(self) -> str:
        """The OpenAI-compatible base URL agents should target — uses
        advertise_host so containerized agents dial the bridge gateway, not
        their own loopback."""
        if self.port is None:
            raise RuntimeError("the proxy has no port until start() picks one")
        return f"http://{self.advertise_host}:{self.port}/v1"

    @property
    def env(self) -> Dict[str, str]:
        """Env vars that redirect an OpenAI/LiteLLM client to this proxy.

        Merge into the agent's environment. The dummy key satisfies clients
        that require one; the proxy never validates it.
        """
        return {
            "OPENAI_API_KEY": "sk-not-needed-local-only",
            "OPENAI_API_BASE": self.base_url,
            "OPENAI_BASE_URL": self.base_url,
        }

    def start(self) -> "ReplayProxy":
        if self._proc is not None:
            raise RuntimeError("proxy already started")
        if self.port is None:
            self.port = _free_port(self.host)

        cmd = [
            sys.executable, "-m", "agentsysperf.replay.proxy",
            "--mode", self.mode,
            "--port", str(self.port),
            "--host", self.host,
        ]
        if self.mode == "replay":
            cmd += ["--fixture", str(self.fixture)]
            if self.inject_latency:
                cmd += ["--inject-latency"]
            if not self.strict_miss:
                cmd += ["--no-strict"]
            cmd += ["--on-divergence", self.on_divergence,
                    "--divergence-threshold", str(self.divergence_threshold)]
            if self.allow_unverified_fixture:
                cmd += ["--allow-unverified-fixture"]
        elif self.mode == "record":
            cmd += ["--upstream", self.upstream]
            if self.fixture:
                cmd += ["--fixture", str(self.fixture)]

        # Pass the real upstream credential to the proxy explicitly (record
        # mode re-signs Authorization with it). Deterministic — does not rely on
        # fork-time env timing.
        proc_env = dict(os.environ)
        if self.upstream_key:
            proc_env["AGENTSYSPERF_UPSTREAM_KEY"] = self.upstream_key
        self._instance = secrets.token_hex(8)
        proc_env[INSTANCE_ENV] = self._instance

        if self.mode in ("replay", "record"):
            cmd += ["--command-wait", self.command_wait]

        log.info("Starting replay proxy: mode=%s port=%d", self.mode, self.port)
        # A file, not subprocess.PIPE. The proxy logs a line per call and nothing
        # read the pipes while the run went on: once about 64 KiB had built up
        # (some 850 replayed calls) the proxy blocked in write(), and the agent's
        # next call waited on it for litellm's 6000 s timeout.
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log = self.log_path.open("w+b")
        else:
            self._log = tempfile.TemporaryFile()
        self._proc = subprocess.Popen(
            cmd, stdout=self._log, stderr=subprocess.STDOUT, env=proc_env,
        )
        why = self._wait_healthy()
        if why is not None:
            self.stop()
            where = f" (proxy log: {self.log_path})" if self.log_path else ""
            raise RuntimeError(
                f"replay proxy failed health check on port {self.port}: {why}{where}"
            )
        return self

    def _log_tail(self, n: int = 500) -> str:
        """The last ``n`` bytes the proxy wrote. ``pread``, so the offset the
        proxy writes at is left where it is."""
        if self._log is None:
            return ""
        fd = self._log.fileno()
        size = os.fstat(fd).st_size
        return os.pread(fd, n, max(0, size - n)).decode(errors="replace")

    def _wait_healthy(self) -> Optional[str]:
        """None once the process just started answers ``/healthz``, else why not."""
        deadline = time.monotonic() + self.startup_timeout_s
        # Probe via loopback — 0.0.0.0 is a valid BIND address but not a valid
        # GET target. The proxy listens on all interfaces when host=0.0.0.0, so
        # 127.0.0.1 reaches it from the host.
        # a comparison, not a bind
        _probe_host = "127.0.0.1" if self.host in ("0.0.0.0", "") else self.host  # nosec B104
        url = f"http://{_probe_host}:{self.port}/healthz"
        while time.monotonic() < deadline:
            h = None
            try:
                # trust_env=False: never route a localhost health check through
                # a corporate HTTP_PROXY (some lab hosts set one), which 403s 127.0.0.1.
                r = httpx.get(url, timeout=2.0, trust_env=False)
                if r.status_code == 200:
                    h = r.json()
            except (httpx.HTTPError, ValueError):
                pass
            # After the probe, so a proxy that has exited is never taken for the one
            # that answered.
            if self._proc is not None and self._proc.poll() is not None:
                # Proxy died during startup — surface what it wrote.
                log.error("replay proxy exited during startup: %s", self._log_tail())
                return f"the proxy exited during startup (exit code {self._proc.returncode})"
            if h is not None:
                # Another proxy already on this port answers /healthz before ours
                # has failed its bind and exited. Measured: a record run was served by
                # an orphaned replay proxy on 4001 and "measured" a live model at
                # 0.02 s per call; a second record run took the first one's proxy, and
                # with it that run's upstream and fixture. Refuse, don't adopt.
                if not isinstance(h, dict) or h.get("instance") != self._instance:
                    mode = h.get("mode") if isinstance(h, dict) else None
                    why = (f"port {self.port} is answered by another {mode} proxy, not "
                           f"the one just started; another process owns it")
                    log.error(why)
                    return why
                log.info(
                    "replay proxy healthy: mode=%s trials=%s entries=%s",
                    h.get("mode"), h.get("fixture_trials"), h.get("fixture_entries"),
                )
                return None
            time.sleep(0.25)
        return f"no answer on /healthz within {self.startup_timeout_s:g} s"

    def fetch_report(self) -> Optional[dict]:
        """GET /replay/stats from the running proxy (None if unreachable)."""
        _probe_host = "127.0.0.1" if self.host in ("0.0.0.0", "") else self.host  # nosec B104
        try:
            r = httpx.get(f"http://{_probe_host}:{self.port}/replay/stats",
                          timeout=5.0, trust_env=False)
            if r.status_code == 200:
                return r.json()
        except httpx.HTTPError:
            log.warning("could not read replay stats from proxy", exc_info=True)
        return None

    def stop(self) -> None:
        if self._proc is not None:
            if self.mode == "replay" and self._proc.poll() is None:
                self.replay_report = self.fetch_report()
            self._proc.send_signal(signal.SIGTERM)
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            self._proc = None
        if self._log is not None:
            self._log.close()
            self._log = None

    def __enter__(self) -> "ReplayProxy":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()


__all__ = ["ReplayProxy"]
