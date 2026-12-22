#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Where to collect from — the site-specific half of a run's configuration.

Every value here answers "which machine?", never "what to measure?". Keeping
them in one file makes moving to a new cluster an edit in one place instead of
a hunt through defaults, and makes a wrong target a config error at second zero
rather than a connection timeout twenty minutes into a run.

That failure is the reason this module exists: the sandbox router URL used to
default to a literal cluster IP. A cluster IP is
valid only for the cluster that issued it, so the default outlived its cluster
and the next box inherited a plausible-looking address that silently pointed at
nothing.

The file does not replace the environment variables the measurement code reads
— it *populates* them, and only where they are not already set:

    explicit argument  >  exported env var  >  this file  >  unset

"unset" is a supported outcome. A harness with no cluster config runs
single-node and reports the remote layers as unavailable, which is the honest
answer, rather than assuming a target.

See ``config/cluster.example.yaml`` for the documented sample.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml

logger = logging.getLogger(__name__)

#: Repo-relative default. Gitignored: it describes a box, not the benchmark.
DEFAULT_CONFIG_PATH = Path("config/cluster.yaml")

#: Sentinel meaning "read it off the cluster with kubectl at run time".
AUTO = "auto"

#: Dotted key in the YAML -> environment variable the existing code reads.
#: This mapping is the whole contract. Nothing imports this module to *get*
#: config; the probes keep reading their own env vars, so a run driven by a
#: bare `SANDBOX_ROUTER_URL=... ` export behaves identically to a configured one.
#: A value may be one env var or several — ``llm.base_url`` populates both names
#: LiteLLM and Terminus-2 read (OPENAI_BASE_URL and OPENAI_API_BASE), so a run
#: pointed at a gateway from config exports the same URL under both.
ENV_MAP: Dict[str, "str | Tuple[str, ...]"] = {
    "sandbox.router_url": "SANDBOX_ROUTER_URL",
    "sandbox.router_token": "SANDBOX_ROUTER_TOKEN",
    "sandbox.pod_node": "AGENTSYSPERF_SANDBOX_NODE",
    "measurement.l3_host": "AGENTSYSPERF_L3_HOST",
    "measurement.perfspect_host": "AGENTSYSPERF_PERFSPECT_HOST",
    "measurement.disable_emon": "AGENTSYSPERF_DISABLE_EMON",
    "measurement.disable_perfspect": "AGENTSYSPERF_DISABLE_PERFSPECT",
    "llm.base_url": ("OPENAI_BASE_URL", "OPENAI_API_BASE"),
    "llm.api_key": "OPENAI_API_KEY",
}

#: Values these keys inherit from ``nodes.workload`` when left empty: the node
#: running the workload is, by default, the node worth measuring.
_WORKLOAD_DEFAULTED = ("measurement.l3_host", "measurement.perfspect_host")

#: The version of the cluster contract this release reads: the keys of the
#: ``asp-cluster-env`` ConfigMap and of this file. A writer states it in
#: :data:`CONTRACT_VERSION_KEY`; absent (or empty) is version 1, the contract as it was
#: before the key existed. An added optional key leaves it alone; a renamed or removed
#: key, or one whose meaning changes, takes the next major. Written as ``N`` or ``N.M``;
#: only the major is compared. The driver chart (templates/job.yaml) and
#: deploy/cluster/profile.py carry the same number.
CONTRACT_VERSION = 1
CONTRACT_VERSION_KEY = "AGENTSYSPERF_CONTRACT_VERSION"


class ContractVersionError(ValueError):
    """A contract this release cannot read: another major, or not a version at all."""


def check_contract_version(value: Any, where: str) -> int:
    """The contract major *where* declares in *value*; raises unless this release reads it.

    Refused rather than read: keys renamed or redefined under a new major would be
    read under their old meaning, which places pods or picks Secrets wrongly without
    an error.
    """
    text = "" if value is None else str(value).strip()
    if not text:
        return CONTRACT_VERSION
    if not re.fullmatch(r"\d+(\.\d+)?", text):
        raise ContractVersionError(
            f"{where}: {CONTRACT_VERSION_KEY}={text!r} is not a contract version (N or N.M); "
            f"this agentsysperf reads contract version {CONTRACT_VERSION}")
    major = int(text.split(".", 1)[0])
    if major != CONTRACT_VERSION:
        raise ContractVersionError(
            f"{where} declares contract version {text} ({CONTRACT_VERSION_KEY}), and this "
            f"agentsysperf reads contract version {CONTRACT_VERSION}: use an agentsysperf "
            f"release that reads version {major}, or publish the contract at version "
            f"{CONTRACT_VERSION}")
    return major


def find_config(path: Optional[str | Path] = None) -> Optional[Path]:
    """Locate the cluster config, or ``None`` if the run is unconfigured.

    An explicit *path* that does not exist is an error, not a fallback: it means
    someone asked for a specific target and did not get it.
    """
    if path:
        p = Path(path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"cluster config not found: {p}")
        return p
    env = os.environ.get("AGENTSYSPERF_CLUSTER_CONFIG", "").strip()
    if env:
        p = Path(env).expanduser()
        if not p.is_file():
            raise FileNotFoundError(
                f"AGENTSYSPERF_CLUSTER_CONFIG={env} does not exist"
            )
        return p
    return DEFAULT_CONFIG_PATH if DEFAULT_CONFIG_PATH.is_file() else None


def load(path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Parse the cluster config to a nested dict. ``{}`` when unconfigured.

    Raises :class:`ContractVersionError` for a file of a contract version this release
    does not read (:data:`CONTRACT_VERSION_KEY` at the top level).
    """
    found = find_config(path)
    if found is None:
        return {}
    with found.open() as fh:
        cfg = yaml.safe_load(fh) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"{found}: top level must be a mapping, got {type(cfg).__name__}")
    check_contract_version(cfg.get(CONTRACT_VERSION_KEY), str(found))
    cfg["_path"] = str(found)
    return cfg


def get(cfg: Dict[str, Any], dotted: str, default: Any = "") -> Any:
    """Read ``"sandbox.router_url"`` out of the nested dict."""
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return default if node is None else node


def discover_router(
    namespace: str = "agent-sandbox-system",
    service: str = "sandbox-router-svc",
    secret: str = "sandbox-router-auth",
    port: int = 8080,
    secret_key: str = "ROUTER_AUTH_TOKEN",
) -> Tuple[str, str]:
    """Read the router URL and token off whatever cluster kubectl points at.

    Returns ``("", "")`` if the cluster cannot be reached — an unreachable
    cluster is a normal state on a laptop or a single-node box, and it must not
    stop a local run from starting.

    The token is key *secret_key* of Secret *secret*: agent-sandbox v0.5.x's router
    reads ``ROUTER_AUTH_TOKEN`` from ``sandbox-router-auth``; a router that accepts
    a ServiceAccount token can be handed one from a Secret of that type (key
    ``token``).

    The token is returned for in-memory use only. It is deliberately not cached
    to disk anywhere in this module.
    """
    def _kubectl(*args: str) -> str:
        return subprocess.run(
            ["kubectl", *args], capture_output=True, text=True, check=True, timeout=30,
        ).stdout.strip()

    try:
        ip = _kubectl("get", "svc", "-n", namespace, service,
                      "-o", "jsonpath={.spec.clusterIP}")
    except FileNotFoundError:
        # Not "no such Service": there is no kubectl to ask (a driver pod ships
        # none). Leaving the URL unset is what hands discovery to the sandbox
        # environment, which reads the Service through the Kubernetes client.
        logger.info(
            "sandbox router auto-discovery: no kubectl on PATH; leaving the URL "
            "unset so the sandbox environment discovers svc/%s in %s through the "
            "Kubernetes client at start",
            service, namespace,
        )
        return "", ""
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        logger.warning(
            "sandbox router auto-discovery failed (%s): no svc/%s in namespace %s. "
            "Set sandbox.router_url explicitly, or export SANDBOX_ROUTER_URL, if "
            "the router is reachable another way.",
            type(e).__name__, service, namespace,
        )
        return "", ""
    if not ip:
        logger.warning("svc/%s in %s has no clusterIP", service, namespace)
        return "", ""

    token = ""
    try:
        # The whole Secret, then the key: a jsonpath would need every "." in a key
        # (`ca.crt`) escaped.
        raw = (json.loads(_kubectl("get", "secret", "-n", namespace, secret, "-o", "json")
                          or "{}").get("data") or {}).get(secret_key, "")
        if raw:
            token = base64.b64decode(raw).decode()
        else:
            logger.info("secret/%s in %s has no key %s; assuming an unauthenticated router",
                        secret, namespace, secret_key)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError,
            ValueError):
        # A router can legitimately run unauthenticated. Missing URL is fatal to
        # the sandbox path; a missing token is not.
        logger.info("no secret/%s in %s; assuming an unauthenticated router", secret, namespace)

    return f"http://{ip}:{port}", token


def resolve(cfg: Dict[str, Any]) -> Dict[str, str]:
    """Turn the parsed config into ``{env var: value}``.

    Performs ``auto`` discovery and the ``nodes.workload`` defaulting. Keys that
    resolve to nothing are omitted rather than set empty, so a caller can tell
    "not configured" from "configured to empty".
    """
    if not cfg:
        return {}

    out: Dict[str, str] = {}
    workload = str(get(cfg, "nodes.workload", "")).strip()

    router_url = str(get(cfg, "sandbox.router_url", "")).strip()
    router_token = str(get(cfg, "sandbox.router_token", "")).strip()
    if AUTO in (router_url, router_token):
        found_url, found_token = discover_router(
            namespace=str(get(cfg, "sandbox.namespace", "agent-sandbox-system")),
            service=str(get(cfg, "sandbox.router_service", "sandbox-router-svc")),
            secret=str(get(cfg, "sandbox.router_secret", "sandbox-router-auth")),
            port=int(get(cfg, "sandbox.router_port", 8080)),
            secret_key=str(get(cfg, "sandbox.router_secret_key", "ROUTER_AUTH_TOKEN")),
        )
        if router_url == AUTO:
            router_url = found_url
        if router_token == AUTO:
            router_token = found_token

    for dotted, env_var in ENV_MAP.items():
        env_vars = (env_var,) if isinstance(env_var, str) else tuple(env_var)
        if dotted == "sandbox.router_url":
            value: Any = router_url
        elif dotted == "sandbox.router_token":
            value = router_token
        else:
            value = get(cfg, dotted, "")
            if not value and dotted in _WORKLOAD_DEFAULTED:
                value = workload

        if isinstance(value, bool):
            # Only a true flag is worth exporting: the probes treat absence as
            # "not disabled", so setting "0" would just be noise.
            if value:
                for ev in env_vars:
                    out[ev] = "1"
            continue
        text = str(value).strip()
        if text:
            for ev in env_vars:
                out[ev] = text
    return out


def apply(
    path: Optional[str | Path] = None, cfg: Optional[Dict[str, Any]] = None
) -> Dict[str, str]:
    """Populate the environment from the cluster config; return what was set.

    Never overwrites a variable that is already exported — an explicit export is
    a deliberate one-off override and must win.
    """
    cfg = load(path) if cfg is None else cfg
    applied: Dict[str, str] = {}
    for env_var, value in resolve(cfg).items():
        if os.environ.get(env_var, "").strip():
            continue
        os.environ[env_var] = value
        applied[env_var] = value
    if applied:
        logger.info(
            "cluster config %s applied: %s",
            cfg.get("_path", "<inline>"),
            ", ".join(sorted(applied)),
        )
    return applied
