#!/usr/bin/env python3
#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Smoke-test the A2 sandbox exec path on this cluster and time it.

Claims a warm-pool pod, execs commands through sandbox-router, reports
per-call latency, then releases the claim. Verifies the path works before we
spend time on the full benchmark.

The router token is read from the Kubernetes secret at run time and kept in
process memory only — it is never written to disk.

Usage:  .venv/bin/python scripts/smoke_sandbox_exec.py [n_calls]
"""

import asyncio
import json
import os
import statistics
import subprocess
import sys
import time


def kubectl(*args: str) -> str:
    return subprocess.run(
        ["kubectl", *args], capture_output=True, text=True, check=True
    ).stdout.strip()


async def main() -> int:
    n_calls = int(sys.argv[1]) if len(sys.argv) > 1 else 30

    from agentsysperf import cluster_config

    # Router address and namespace come from config/cluster.yaml when there is
    # one (see config/cluster.example.yaml), falling back to discovery off
    # whatever cluster kubectl points at. Nothing about this cluster is baked in,
    # so the smoke test moves to a new box with no edit.
    cfg = cluster_config.load()
    cluster_config.apply(cfg=cfg)
    namespace = str(cluster_config.get(cfg, "sandbox.namespace", "agent-sandbox-system"))
    url = os.environ.get("SANDBOX_ROUTER_URL", "")
    token = os.environ.get("SANDBOX_ROUTER_TOKEN", "")
    if not url:
        url, token = cluster_config.discover_router(namespace=namespace)
        os.environ["SANDBOX_ROUTER_URL"] = url
        os.environ["SANDBOX_ROUTER_TOKEN"] = token
    if not url:
        print(
            "no sandbox router reachable. Set config/cluster.yaml -> "
            "sandbox.router_url, or export SANDBOX_ROUTER_URL.",
            file=sys.stderr,
        )
        return 2
    print(f"router: {url}  token: {len(token)} chars")

    from agentsysperf.benchmarks.environments.sandbox import (
        SandboxEnvironmentConfig,
        SandboxPodEnvironment,
    )

    env = SandboxPodEnvironment(SandboxEnvironmentConfig())

    t0 = time.monotonic()
    await env.start()
    claim_ms = (time.monotonic() - t0) * 1000
    print(f"claimed: {env.sandbox_id}  in {claim_ms:.0f}ms")

    # which node did we land on?
    try:
        node = kubectl(
            "get", "pod", "-n", namespace, env.sandbox_id,
            "-o", "jsonpath={.spec.nodeName}",
        )
        print(f"pod node: {node}")
    except subprocess.CalledProcessError:
        node = "?"
        print("pod node: could not resolve (claim name != pod name?)")

    r = await env.exec("echo hello-from-sandbox && hostname && nproc")
    print(f"\nsanity exec rc={r.return_code}")
    print(f"  stdout: {r.stdout.strip()[:200]!r}")
    if r.stderr.strip():
        print(f"  stderr: {r.stderr.strip()[:300]!r}")
    if r.return_code != 0:
        await env.stop()
        print("\nFAILED: sanity exec did not succeed")
        return 1

    # what CPUs is the pod actually allowed to use? (tests the balloon finding)
    aff = await env.exec("cat /proc/self/status | grep -i cpus_allowed_list; nproc")
    print(f"  cpu affinity in pod: {aff.stdout.strip()[:200]!r}")

    print(f"\ntiming {n_calls} sequential execs of `true`...")
    lat = []
    for _ in range(n_calls):
        t = time.monotonic()
        rr = await env.exec("true")
        lat.append((time.monotonic() - t) * 1000)
        if rr.return_code != 0:
            print(f"  WARN rc={rr.return_code} {rr.stderr[:120]}")
    lat.sort()
    print(
        f"  n={len(lat)} min={lat[0]:.2f}ms p50={statistics.median(lat):.2f}ms "
        f"p90={lat[int(0.9 * len(lat))]:.2f}ms max={lat[-1]:.2f}ms "
        f"mean={statistics.mean(lat):.2f}ms"
    )

    await env.stop()
    print("released claim")

    print("\n" + json.dumps({
        "router_url": url,
        "sandbox_id": env.sandbox_id,
        "pod_node": node,
        "claim_ms": round(claim_ms, 1),
        "exec_n": len(lat),
        "exec_p50_ms": round(statistics.median(lat), 3),
        "exec_p90_ms": round(lat[int(0.9 * len(lat))], 3),
        "exec_min_ms": round(lat[0], 3),
        "exec_mean_ms": round(statistics.mean(lat), 3),
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
