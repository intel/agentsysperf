#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The environment-side half of sub-span instrumentation.

An execution environment knows things about its own startup that its caller
cannot see. Provisioning (image pull, pod scheduling, container boot) and
staging (bytes over the wire) are separate costs with separate fixes, but both
happen inside ``start()`` — and deliberately so, because a task that cannot be
staged must fail before any measurement is attributed to it. Splitting
``start()`` to expose the boundary would trade that ordering guarantee for
observability.

So instead the caller hands the environment a *sink* and the environment
brackets its own internal steps with it. This module holds only that contract,
and imports nothing but the standard library: backends depend on it without
depending on the measurement runner, which keeps the dependency one-way. The
runner-side half — what the sink actually does — lives in
:mod:`agentsysperf.benchmarks.phase_spans`.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Callable, ContextManager, Optional, Protocol, runtime_checkable

#: What an environment is handed to bracket one of its internal steps: a name
#: (``"provision"``, ``"stage"``) mapped to a context manager that is open for
#: the duration of that step.
SpanSink = Callable[[str], ContextManager[Any]]


@runtime_checkable
class SupportsSpanSink(Protocol):
    """Environment backends that can time their own internal steps.

    Kept a separate Protocol from ``EnvironmentBackend`` so the capability is
    detectable: callers ``isinstance``-check rather than probing for a method
    name, and a backend that cannot report its internals stays a valid
    environment — it just gets one coarse span instead of several.
    """

    def set_span_sink(self, sink: Optional[SpanSink]) -> None:
        """Install *sink*, or clear it with ``None``."""
        ...


def span_step(sink: Optional[SpanSink], name: str) -> ContextManager[Any]:
    """Bracket an internal step, or do nothing when nobody is measuring.

    Every backend needs the same "no sink installed" fallback, and getting it
    wrong means an unmeasured run crashes rather than simply not measuring.
    """
    if sink is None:
        return nullcontext()
    return sink(name)


__all__ = ["SpanSink", "SupportsSpanSink", "span_step"]
