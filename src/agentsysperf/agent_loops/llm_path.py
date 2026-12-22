#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Which path a run's model calls take, and what a gateway on it does to them.

``reason`` is the wall time of one model call, so what it measures depends on the path.
On the Intel Agent Toolkit the default in-cluster path is a LiteLLM proxy
(``litellm.litellm.svc:4000``): a key check, a content-safety guardrail that calls a
second model before every request, and a Redis response cache, in front of the Envoy AI
gateway and vLLM. A cache hit makes ``reason`` a cache read; a guardrail block is not the
model's answer at all. The toolkit's ``ai-gateway`` path skips LiteLLM, the guardrail and
the cache. So a run records its path class, never its URL (a cluster fact, not a run
fact), and the agent loop bypasses and watches for what the class says is there.

Path classes:

- ``litellm`` -- a LiteLLM proxy in the cluster (the toolkit's ``litellm`` Service);
- ``ai-gateway`` -- the toolkit's Envoy AI gateway, called directly: no LiteLLM;
- ``edge`` -- LiteLLM through the toolkit's edge gateway, as a host's CLI calls it;
- ``direct`` -- a model server with no gateway in front.

The class comes from the contract (``AGENTSYSPERF_LLM_PATH``), else from the base URL when
it names one of the toolkit's services, else it is unknown: a URL cannot tell a model
server from a gateway, so ``direct`` is never inferred. Unknown leaves every request as it
was. The gateway's guardrail, cache and hybrid-router flags are recorded as the contract
states them; the agent never trusts them to decide anything.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional
from urllib.parse import urlsplit

PATH_CLASSES = ("litellm", "ai-gateway", "edge", "direct")
#: The classes whose endpoint is a LiteLLM proxy, so the response cache may answer.
LITELLM_PROXY_CLASSES = ("litellm", "edge")

#: Contract key (``asp-cluster-env``, so the driver's env): the run's path class.
PATH_KEY = "AGENTSYSPERF_LLM_PATH"
#: Contract keys: the gateway's own settings, ``true`` or ``false``, as the toolkit set them.
GATEWAY_FLAG_KEYS = {
    "guardrails": "AGENTSYSPERF_GATEWAY_GUARDRAILS",
    "cache": "AGENTSYSPERF_GATEWAY_CACHE",
    "hybrid_router": "AGENTSYSPERF_GATEWAY_HYBRID_ROUTER",
}

#: The request field that keeps LiteLLM's response cache from answering: the proxy hands
#: the body's ``cache`` to its cache handler, which skips the lookup on ``no-cache``. It is
#: sent through ``extra_body``: the litellm SDK keeps its own ``cache=`` argument for its
#: in-process cache and does not send it.
CACHE_BYPASS_BODY: Mapping[str, Any] = {"cache": {"no-cache": True}}

#: The response header a LiteLLM proxy sets only when its response cache answered.
CACHE_KEY_HEADER = "x-litellm-cache-key"
#: The response header naming the LiteLLM proxy's version.
VERSION_HEADER = "x-litellm-version"
#: litellm's prefix on the provider's response headers it keeps.
_PROVIDER_HEADER_PREFIX = "llm_provider-"

#: How the toolkit's content-safety guardrail starts every block. LiteLLM 1.84.0 answers a
#: block with HTTP 500 and this text in the error; 1.105.1 with HTTP 200, the text as the
#: reply and ``finish_reason`` ``content_filter``.
GUARDRAIL_BLOCK_PREFIX = "Blocked by the content-safety guardrail:"


@dataclass(frozen=True)
class LLMPath:
    """A run's path class, how it was decided, and the gateway flags the contract states."""

    path_class: Optional[str] = None
    #: ``contract`` or ``base_url``; None when the class is unknown.
    source: Optional[str] = None
    #: ``{"guardrails": bool, "cache": bool, "hybrid_router": bool}``, only those stated.
    gateway: Mapping[str, bool] = field(default_factory=dict)

    @property
    def litellm_proxy(self) -> bool:
        """Whether the endpoint is a LiteLLM proxy, so the cache bypass belongs on the call."""
        return self.path_class in LITELLM_PROXY_CLASSES

    def metadata(self, *, cache_bypass: Optional[bool]) -> Dict[str, Any]:
        """The ``runs.metadata["llm_path"]`` block. Names no URL and no key."""
        return {
            "class": self.path_class,
            "class_source": self.source,
            "gateway": dict(self.gateway) or None,
            "cache_bypass": cache_bypass,
            "litellm_version": None,
        }


def classify_base_url(url: Optional[str]) -> Optional[str]:
    """The path class a base URL names, or None when it names none of the toolkit's.

    Only the toolkit's own service names: ``litellm.litellm[.svc...]`` and
    ``ai-gateway.envoy-gateway-system[.svc...]`` in the cluster, and an https URL on a
    ``litellm.`` host or under ``/litellm`` (the edge gateway's subdomain and path modes).
    """
    if not url:
        return None
    try:
        parts = urlsplit(url.strip())
        host = (parts.hostname or "").lower()
    except ValueError:
        return None
    if not host:
        return None
    if host == "litellm.litellm" or host.startswith("litellm.litellm.svc"):
        return "litellm"
    if (host == "ai-gateway.envoy-gateway-system"
            or host.startswith("ai-gateway.envoy-gateway-system.svc")):
        return "ai-gateway"
    path = parts.path.rstrip("/")
    if parts.scheme.lower() == "https" and (host.startswith("litellm.")
                                            or path == "/litellm" or path.startswith("/litellm/")):
        return "edge"
    return None


def _flag(environ: Mapping[str, str], key: str) -> Optional[bool]:
    raw = environ.get(key, "").strip()
    if not raw:
        return None
    if raw.lower() in ("true", "false"):
        return raw.lower() == "true"
    raise ValueError(f"{key}={raw!r}: expected true or false (the gateway's own setting, "
                     f"as the toolkit installed it), or leave it unset")


def resolve(base_url: Optional[str], environ: Optional[Mapping[str, str]] = None) -> LLMPath:
    """The path of a run whose model calls go to *base_url*.

    Raises ValueError on a contract value that is neither empty nor one this knows: a
    misread path class would put the cache bypass where it does not belong, or leave it
    off where it does.
    """
    environ = os.environ if environ is None else environ
    gateway = {name: value for name, key in GATEWAY_FLAG_KEYS.items()
               if (value := _flag(environ, key)) is not None}
    raw = environ.get(PATH_KEY, "").strip()
    if raw:
        if raw.lower() not in PATH_CLASSES:
            raise ValueError(f"{PATH_KEY}={raw!r}: expected one of {', '.join(PATH_CLASSES)}, "
                             f"or leave it unset to infer it from the base URL")
        return LLMPath(raw.lower(), "contract", gateway)
    inferred = classify_base_url(base_url)
    return LLMPath(inferred, "base_url" if inferred else None, gateway)


def normalized_headers(headers: Any) -> Dict[str, str]:
    """*headers* by lowercase name, without litellm's ``llm_provider-`` prefix."""
    out: Dict[str, str] = {}
    if not hasattr(headers, "items"):
        return out
    for name, value in headers.items():
        name = str(name).lower()
        if name.startswith(_PROVIDER_HEADER_PREFIX):
            name = name[len(_PROVIDER_HEADER_PREFIX):]
        out.setdefault(name, str(value))
    return out


def response_headers(response: Any) -> Dict[str, str]:
    """The HTTP response headers litellm kept for a completion (``_hidden_params``), as
    :func:`normalized_headers`; ``{}`` when it kept none."""
    hidden = getattr(response, "_hidden_params", None)
    if not isinstance(hidden, Mapping):
        return {}
    return normalized_headers(hidden.get("additional_headers"))


def served_from_cache(response: Any, headers: Mapping[str, str]) -> bool:
    """Whether a response cache answered: a LiteLLM proxy's, which says so with
    ``x-litellm-cache-key``, or litellm's own in this process."""
    hidden = getattr(response, "_hidden_params", None)
    return bool(headers.get(CACHE_KEY_HEADER)) or (
        isinstance(hidden, Mapping) and hidden.get("cache_hit") is True)


def guardrail_block(text: Optional[str]) -> Optional[str]:
    """The guardrail's reason when *text* carries the toolkit's content-safety block, else
    None. The reason is the first line after the prefix."""
    if not isinstance(text, str) or GUARDRAIL_BLOCK_PREFIX not in text:
        return None
    reason = text.split(GUARDRAIL_BLOCK_PREFIX, 1)[1].strip().splitlines()
    return (reason[0].strip() if reason else "") or "(no reason given)"


__all__ = [
    "CACHE_BYPASS_BODY", "CACHE_KEY_HEADER", "GATEWAY_FLAG_KEYS", "GUARDRAIL_BLOCK_PREFIX",
    "LITELLM_PROXY_CLASSES", "LLMPath", "PATH_CLASSES", "PATH_KEY", "VERSION_HEADER",
    "classify_base_url", "guardrail_block", "normalized_headers", "resolve",
    "response_headers", "served_from_cache",
]
