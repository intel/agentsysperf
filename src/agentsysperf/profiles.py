#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Named measurement profiles: which layers a run collects, recorded with the run.

**Why this exists.** Six environment variables had accumulated to steer
measurement (``AGENTSYSPERF_DISABLE_EMON``, ``_DISABLE_PERFSPECT``, ``_L3_HOST``,
``_PERFSPECT_HOST``, ``_STREAM_BACKEND``, ``_NODE_LEASE_PATH``). That is how two
runs come to differ in a way nobody wrote down — and for a benchmark whose whole
purpose is comparing one machine against another, an unrecorded configuration
difference is indistinguishable from a hardware difference.

A profile is a *name for a measurement configuration*, and the resolved profile is
persisted into ``runs.metadata`` so a published number carries the configuration it
came from. Two runs whose profiles differ are not comparable, and now a reader can
see that rather than having to trust it.

**What a profile does NOT do: guarantee one PMU owner.** That is enforced in code
(``RunContext._elect_pmu_owner``), not expressed in configuration. This library is
meant to be cloned and run by other vendors on other silicon; "the profile could
have been written correctly" is no defence for published counters that were
time-sliced. A profile *chooses* which PMU layer wins; the code guarantees that
only one does. The loader rejects a profile naming two, so the mistake is caught
early as well as made harmless.

**Built-in profiles are Python data, not a shipped file.** A TOML inside the
package needs explicit package-data wiring or it is silently absent from the
wheel — a trap this project has already been bitten by. Defaults live in code and
work from any install; an optional external file adds to or overrides them.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

logger = logging.getLogger(__name__)

#: Search order for an optional user file. First readable one wins; none is fine.
CONFIG_ENV = "AGENTSYSPERF_PROFILES"
_CONFIG_CANDIDATES = ("agentsysperf.toml",)


@dataclass(frozen=True)
class Profile:
    """One named measurement configuration."""

    name: str
    #: Measurement plugin names to enable. ``None`` means "every discovered
    #: plugin" — distinct from ``[]``, which means "no measurements at all".
    measurements: Optional[Tuple[str, ...]] = None
    #: Whether this profile REQUIRES the LLM to be replayed from a fixture.
    #: ``"replay"`` | ``"live"`` | ``"any"`` (no requirement).
    #:
    #: Enforced, not advisory: ``run_benchmark`` refuses before doing any work
    #: when the requirement is unmet — see :func:`unmet_requirements`. Live-LLM
    #: run-to-run variance is roughly ±15% while the hardware effects this suite
    #: measures are plausibly 5-20%, so a cross-vendor number taken against a live
    #: model has noise larger than its own effect. Refusing at the start is the
    #: only point at which that is cheap; afterwards the compute is already spent.
    #:
    #: ``allow_profile_mismatch`` overrides it and records
    #: ``measurement_profile_satisfied = False`` on the run, so an exploratory
    #: number can be taken but never mistaken for a comparable one.
    llm: str = "any"
    description: str = ""
    #: Free-form, carried into run metadata verbatim so a profile can record
    #: intent this dataclass has no field for.
    extra: Mapping[str, Any] = field(default_factory=dict)

    def as_metadata(self) -> Dict[str, Any]:
        """The shape persisted into ``runs.metadata['measurement_profile']``."""
        return {
            "name": self.name,
            "measurements": list(self.measurements) if self.measurements else None,
            "llm": self.llm,
            "description": self.description,
            **({"extra": dict(self.extra)} if self.extra else {}),
        }


#: The profile a cross-vendor comparison must come from.
#:
#: Only ``l3_perf`` among the PMU layers, because it drives plain ``perf`` and so
#: works on any vendor's CPU — ``perfspect`` computes Intel's top-down formulas, so
#: a baseline containing it would not be reproducible off Intel silicon, and the
#: same holds for any vendor-specific plugin layer. See
#: ``runner.PMU_OWNER_PRIORITY``.
BASELINE = "baseline"

_BUILTIN: Dict[str, Profile] = {
    BASELINE: Profile(
        name=BASELINE,
        measurements=("l1_subspan", "l1_system", "cgroup_cpu", "net", "l3_perf"),
        llm="replay",
        description=(
            "Vendor-portable comparison baseline. perf-based counters only, no "
            "Intel-specific layers, replay LLM so run-to-run variance does not "
            "exceed the hardware effect being measured."
        ),
    ),
    "intel-deep": Profile(
        name="intel-deep",
        measurements=("l1_subspan", "cgroup_cpu", "net", "perfspect"),
        llm="any",
        description=(
            "Additive Intel context: PerfSpect TMA instead of raw perf counters. "
            "NOT a comparison baseline — TMA is an Intel pipeline model and has no "
            "equivalent on another vendor's microarchitecture."
        ),
    ),
    "density": Profile(
        name="density",
        measurements=("l1_subspan", "cgroup_cpu", "net"),
        llm="any",
        description=(
            "Concurrency curves. No PMU layer at all: at N>1 a node-wide counter "
            "cannot be attributed to one task, and per-container CPU (cgroup_cpu) "
            "is the number the curve is actually about."
        ),
    ),
    "cluster": Profile(
        name="cluster",
        measurements=("l1_subspan", "cgroup_cpu", "net", "l3_cgroup"),
        llm="any",
        description=(
            "The density set plus hardware counters scoped to the task pod's own "
            "cgroup, counted on the node that runs it by the role observer "
            "(agentsysperf/pmu). Attributable at any N because the scope is the pod, "
            "not the node; needs the observers and perf_event_paranoid <= 0 on the "
            "sandbox nodes, and records its absence otherwise."
        ),
    ),
    "power": Profile(
        name="power",
        measurements=("l1_subspan", "cgroup_cpu", "net", "power"),
        llm="any",
        description=(
            "Throughput-per-watt context: the density set plus host package power "
            "from turbostat. Power is NODE-scoped like the PMU layers, so at N>1 the "
            "same watts are visible to every open span — the records carry "
            "concurrent_spans so a reader cannot mistake that for per-task "
            "attribution. Composes with a PMU layer (turbostat reads RAPL/MSR, not "
            "the PMU), so `power` may be added to any profile below."
        ),
    ),
    "serving": Profile(
        name="serving",
        measurements=("l1_subspan", "cgroup_cpu", "net", "vllm_serving"),
        llm="live",
        description=(
            "Live serving context: the density set plus GET-only vLLM /metrics "
            "windows (prompt and cached tokens, prefix-cache hits, latency "
            "histograms; optional DCGM energy). The counters belong to the server, "
            "so at N>1 every open span sees the same deltas; records carry "
            "concurrent_spans and the exporter decides exclusivity. Live LLM only: "
            "a replay run never reaches a vLLM server."
        ),
    ),
    "minimal": Profile(
        name="minimal",
        measurements=("l1_subspan",),
        llm="any",
        description="Smoke tests and CI: no privileges, no cluster, no PMU.",
    ),
}


def _pmu_names() -> Tuple[str, ...]:
    from agentsysperf.runner import PMU_OWNER_PRIORITY

    return PMU_OWNER_PRIORITY


def _validate(profile: Profile) -> Profile:
    """Reject a profile that cannot mean what it says.

    The PMU check is belt to the code's braces: ``RunContext._elect_pmu_owner``
    makes two PMU layers *harmless*, and this makes the mistake *visible* at the
    point it was written rather than as a warning buried in a run log.

    It can only see PMU layers it knows about (``PMU_OWNER_PRIORITY``), so a
    third-party PMU probe still relies on the runtime election. That is stated
    rather than papered over.
    """
    if profile.measurements is None:
        return profile
    pmu = [m for m in profile.measurements if m in _pmu_names()]
    if len(pmu) > 1:
        raise ValueError(
            f"profile {profile.name!r} names {len(pmu)} PMU layers ({', '.join(pmu)}). "
            f"They share one fixed set of hardware counters: running two "
            f"time-slices the PMU and both readings become scaled extrapolations. "
            f"Pick one."
        )
    dupes = {m for m in profile.measurements
             if list(profile.measurements).count(m) > 1}
    if dupes:
        raise ValueError(
            f"profile {profile.name!r} lists {sorted(dupes)} more than once"
        )
    return profile


def config_path() -> Optional[Path]:
    """The user profile file in effect, or None. Never raises."""
    explicit = os.environ.get(CONFIG_ENV, "").strip()
    if explicit:
        p = Path(explicit)
        return p if p.is_file() else None
    for name in _CONFIG_CANDIDATES:
        p = Path.cwd() / name
        if p.is_file():
            return p
    home = os.environ.get("AGENTSYSPERF_HOME", "")
    if home:
        p = Path(home) / "profiles.toml"
        if p.is_file():
            return p
    return None


def _load_file(path: Path) -> Dict[str, Profile]:
    """Parse ``[profile.<name>]`` tables. Raises on a malformed file.

    Raises rather than warning: a config file that was meant to select a
    measurement set and got silently ignored produces a run whose configuration is
    not what its author believes, which is the exact failure this module exists to
    prevent.
    """
    import tomllib

    with open(path, "rb") as fh:
        doc = tomllib.load(fh)
    out: Dict[str, Profile] = {}
    for name, body in (doc.get("profile") or {}).items():
        if not isinstance(body, dict):
            raise ValueError(f"{path}: [profile.{name}] must be a table")
        known = {"measurements", "llm", "description"}
        ms = body.get("measurements")
        out[name] = _validate(Profile(
            name=name,
            measurements=tuple(ms) if ms is not None else None,
            llm=str(body.get("llm", "any")),
            description=str(body.get("description", "")),
            extra={k: v for k, v in body.items() if k not in known},
        ))
    return out


def available() -> Dict[str, Profile]:
    """Built-in profiles, with any user file overlaid on top."""
    out = dict(_BUILTIN)
    path = config_path()
    if path is not None:
        loaded = _load_file(path)
        logger.info("loaded %d profile(s) from %s", len(loaded), path)
        out.update(loaded)
    return out


def resolve(name: Optional[str]) -> Optional[Profile]:
    """Look up *name*, or None when no profile was requested.

    ``None`` deliberately means "every discovered measurement" — the historical
    behaviour — rather than silently applying ``baseline``. Changing what an
    existing command collects without being asked would make old and new runs
    differ in a way that is invisible in the results, which is the thing this
    module exists to stop.
    """
    if not name:
        return None
    profiles = available()
    if name not in profiles:
        raise ValueError(
            f"unknown profile {name!r}; available: {', '.join(sorted(profiles))}"
        )
    return _validate(profiles[name])


def unmet_requirements(profile: Optional[Profile], cfg: Any) -> List[str]:
    """Requirements *profile* states that *cfg* does not satisfy.

    Today that is one thing, and it is the one that decides whether a number may
    be compared across machines at all: **whether the LLM was replayed.**
    Live-LLM run-to-run variance is roughly ±15%; the hardware differences this
    suite exists to measure are plausibly 5-20%. So a cross-vendor number taken
    against a live model has noise larger than its own effect, and no amount of
    care downstream repairs that — it has to be refused at the start of the run
    or the compute is wasted.

    Returned as strings rather than raised here so the caller decides between
    refusing and recording; :func:`Profile.llm` of ``"any"`` states no
    requirement and always passes.
    """
    if profile is None or profile.llm == "any":
        return []
    mode = getattr(cfg, "replay_mode", "off")
    if profile.llm == "replay" and mode != "replay":
        return [
            f"profile {profile.name!r} requires llm=replay but this run has "
            f"replay_mode={mode!r}. Live-LLM variance (~15%) exceeds the hardware "
            f"effect being measured, so a number taken this way is not comparable "
            f"across machines. Pass --replay with a fixture, or use a profile that "
            f"does not require it."
        ]
    if profile.llm == "live" and mode == "replay":
        return [
            f"profile {profile.name!r} requires a live model but this run is "
            f"replaying a fixture, so its latency is the fixture's, not the model's"
        ]
    return []


def select(
    discovered: Mapping[str, Any], profile: Optional[Profile]
) -> Tuple[List[Any], List[str]]:
    """Apply *profile* to ``discover_measurements()`` output.

    Returns ``(instances_to_register, names_requested_but_unavailable)``. The
    second is not an error: a profile naming a layer this host does not have (a
    plugin's, when the plugin is not installed) should still run and say the layer
    was requested and absent, which is the difference between "not collected" and
    "not asked for".
    """
    if profile is None or profile.measurements is None:
        return list(discovered.values()), []
    keep, missing = [], []
    for name in profile.measurements:
        if name in discovered:
            keep.append(discovered[name])
        else:
            missing.append(name)
    if missing:
        logger.warning(
            "profile %r requests measurement(s) not installed here: %s — the run "
            "proceeds without them and records that they were requested",
            profile.name, ", ".join(missing),
        )
    return keep, missing


__all__ = [
    "BASELINE",
    "CONFIG_ENV",
    "Profile",
    "available",
    "config_path",
    "resolve",
    "select",
    "unmet_requirements",
]
