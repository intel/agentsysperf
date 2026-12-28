#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""AgentSysPerf CLI entry point.

Minimal first slice: ``agentsysperf measurements list`` to verify plugin
discovery works end to end. As subsequent merger phases land,
benchmark / profile / telemetry subcommands grow off the same root.

The CLI is a Typer app exposed as the ``agentsysperf`` console script via
``pyproject.toml [project.scripts]``.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, List, Optional

import typer
from rich.console import Console
from rich.table import Table
from rich.tree import Tree

from agentsysperf.default_tasks import DEFAULT_TASK_RESOURCE, load_default_task_text
from agentsysperf.protocols import (
    MeasurementRecord,
    discover_analyzers,
    discover_benchmarks,
    discover_engines,
    discover_hardware_telemetry,
    discover_measurements,
    discover_optimization_profiles,
    discover_report_generators,
)

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    help="AgentSysPerf: pluggable benchmark suite for agentic AI stacks.",
)
measurements_app = typer.Typer(no_args_is_help=True, help="Measurement plugins (L1, L3 perf, ...)")
benchmarks_app = typer.Typer(no_args_is_help=True, help="Benchmark adapter plugins")
profiles_app = typer.Typer(no_args_is_help=True, help="Optimization-profile plugins")
telemetry_app = typer.Typer(no_args_is_help=True, help="Hardware-telemetry plugins")
analyzers_app = typer.Typer(no_args_is_help=True, help="Analyzer plugins")
agents_app = typer.Typer(no_args_is_help=True, help="Agent invokers (which agent drives a run)")
db_app = typer.Typer(no_args_is_help=True, help="Inspect/manage the results store (runs, benchmarks)")
sweep_app = typer.Typer(no_args_is_help=True, help="Concurrency-scaling sweeps")
app.add_typer(measurements_app, name="measurements")
app.add_typer(benchmarks_app, name="benchmarks")
app.add_typer(profiles_app, name="profiles")
app.add_typer(telemetry_app, name="telemetry")
app.add_typer(analyzers_app, name="analyzers")
app.add_typer(agents_app, name="agents")
app.add_typer(db_app, name="db")
app.add_typer(sweep_app, name="sweep")

console = Console()


def _configure_logging(verbose: bool) -> None:
    """Route library logging to the terminal.

    Without this the CLI installs no handler at all, so every
    ``logger.warning("... continuing without it")`` a probe emits is discarded
    and a degraded run looks exactly like a clean one. Warnings are shown by
    default; ``--verbose`` drops the floor to INFO, which is where the probes
    explain *why* they skipped.
    """
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )


class _Terminated(BaseException):
    """SIGTERM, raised in the main thread so every ``finally`` (the sandbox sweep
    included) runs. A BaseException, so ``except Exception`` handlers on the way
    out do not swallow it."""


#: Exit status for a run stopped by SIGTERM (128 + 15), as a shell reports it.
_SIGTERM_EXIT = 143
#: Refused because another experiment holds the cluster-wide lease (EX_TEMPFAIL).
_BUSY_EXIT = 75


def _install_sigterm() -> None:
    """Turn SIGTERM into :class:`_Terminated`, once.

    In a Job the driver is PID 1, and the kernel drops signals PID 1 has no
    handler for: the kubelet's SIGTERM did nothing, SIGKILL followed after the
    grace period, and the Sandboxes the run had created were never deleted.
    """
    import signal

    def _handler(_signum, _frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)  # do not interrupt the cleanup
        raise _Terminated()

    signal.signal(signal.SIGTERM, _handler)


def _metrics_table(store: Any, run_id: str) -> Optional[Table]:
    """Per-task table for a stored run, or None when it has no tasks.

    Status comes from the task's ``status`` column, so an unscored or
    never-started task reads UNSCORED/ERROR, not FAIL. CPU % is the l1 layer's
    ``cpu_pct_mean``; IPC and cache-miss columns appear only when an l3 row
    exists, so a run without perf does not show a column of dashes. A ReACT
    fallback column appears only when some task's agent stopped using native
    tool calls part-way (``runs.metadata.react_fallback_tasks``), and a Stopped
    early column only when some scored task's agent loop ended before it
    submitted (``runs.metadata.stopped_early_tasks``).
    """
    tasks = store.query_tasks(run_id)
    if not tasks:
        return None
    run = store.get_run(run_id) or {}
    fallbacks = (run.get("metadata") or {}).get("react_fallback_tasks") or {}
    stopped = (run.get("metadata") or {}).get("stopped_early_tasks") or {}
    l1_by_task: dict = {}
    l3_by_task: dict = {}
    for m in store.query_measurements(run_id):
        tid = m.get("task_id") or ""
        payload = m.get("payload") or {}
        if not tid:
            continue
        if m.get("layer") == "l1":
            l1_by_task.setdefault(tid, {}).update(payload)
        elif m.get("layer") == "l3":
            l3_by_task.setdefault(tid, {}).update(payload)
    has_l3 = bool(l3_by_task)

    table = Table(show_lines=False, title_style="bold")
    table.add_column("Task", style="cyan", no_wrap=True, max_width=40)
    table.add_column("Status", justify="center")
    table.add_column("Elapsed (s)", justify="right")
    table.add_column("CPU %", justify="right")
    if has_l3:
        table.add_column("IPC", justify="right")
        table.add_column("Cache Miss %", justify="right")
    if fallbacks:
        table.add_column("ReACT fallback", style="yellow")
    if stopped:
        table.add_column("Stopped early", style="yellow")

    total_elapsed = 0.0
    ran_elapsed = 0.0  # tasks not in status error: the only ones throughput counts
    ran_timed = 0
    errored = 0
    cpu_pcts: list = []
    for t in tasks:
        tid = t["task_id"]
        short = tid.split("/")[-1] if "/" in tid else tid
        status = t.get("status") or "scored"
        passed = bool(t.get("passed")) and status == "scored"
        if status == "scored":
            label = "[green]PASS[/green]" if passed else "[red]FAIL[/red]"
        else:
            label = f"[yellow]{status.upper()}[/yellow]"
        dur = t.get("duration_s")
        if dur is not None:
            total_elapsed += dur
        if status == "error":
            errored += 1
        elif dur is not None:
            ran_elapsed += dur
            ran_timed += 1
        cpu = (l1_by_task.get(tid) or {}).get("cpu_pct_mean")
        if cpu is not None:
            cpu_pcts.append(cpu)
        row = [short, label,
               f"{dur:.1f}" if dur is not None else "-",
               f"{cpu:.1f}" if cpu is not None else "-"]
        if has_l3:
            l3 = l3_by_task.get(tid) or {}
            ipc, miss = l3.get("ipc"), l3.get("cache_miss_pct")
            row += [f"{ipc:.2f}" if ipc is not None else "-",
                    f"{miss:.1f}" if miss is not None else "-"]
        if fallbacks:
            row.append(fallbacks.get(tid, "-"))
        if stopped:
            # "after turn N and K command(s)"; the reason follows it in the metadata.
            row.append(stopped[tid].split(":", 1)[0] if tid in stopped else "-")
        table.add_row(*row)

    from agentsysperf.storage.task_outcomes import task_counts

    avg_cpu = sum(cpu_pcts) / len(cpu_pcts) if cpu_pcts else None
    # Passed over scored, the rule of the line above the table, the reports and db ls:
    # an errored or unscored task is not a wrong answer.
    summary = ["[bold]Total/Avg[/bold]", task_counts(tasks).passed_label(),
               f"{total_elapsed:.1f}", f"{avg_cpu:.1f}" if avg_cpu is not None else "-"]
    if has_l3:
        summary += ["-", "-"]
    if fallbacks:
        summary.append(f"{len(fallbacks)} task(s)")
    if stopped:
        summary.append(f"{len(stopped)} task(s)")
    table.add_row(*summary, end_section=True)
    # A task in status error never ran, or ran without reaching the model: counting it
    # would report a rate for work that did not happen (one such task, failed at
    # provisioning, once read as 1670 tasks/min).
    if ran_elapsed > 0:
        table.caption = f"Throughput: {ran_timed / ran_elapsed * 60:.2f} tasks/min"
        if errored:
            table.caption += f" over the {ran_timed} task(s) that ran; {errored} ended in an error"
    elif errored:
        table.caption = "No throughput: every task ended in an execution error."
    else:
        table.caption = None
    return table


def _dashboard_command(app: str = "demo_app.py", port: int = 7860) -> Optional[str]:
    """The ``streamlit run`` that opens *app*, as the docs spell it, or None where there is
    no such file to run: a wheel install, or the driver image, which ships neither the apps
    (they sit at the root of a checkout) nor streamlit. Without streamlit the command says
    which extra installs it."""
    import importlib.util

    path = Path(__file__).resolve().parents[2] / app
    if not path.is_file():
        return None
    try:
        shown: Path = path.relative_to(Path.cwd())
    except ValueError:
        shown = path
    command = f"streamlit run {shown} --server.port {port} --browser.gatherUsageStats false"
    if importlib.util.find_spec("streamlit") is None:
        command += " (needs the [dashboard] extra)"
    return command


def _render_run_metrics_table(run_id: str) -> None:
    """Print the just-persisted run's per-task table from the canonical store.

    Read back from the store rather than from in-memory results, so what is
    shown is what was written. Opened the way ``_push_run_metrics`` opens it:
    the summary's ``db_path`` is ``store.describe()``, which may be a masked
    Postgres DSN, not a file. Cosmetic: the caller swallows any failure here.
    """
    from agentsysperf.home import store_dsn
    from agentsysperf.storage import open_store

    store = open_store(store_dsn(), read_only=True)
    try:
        table = _metrics_table(store, run_id)
    finally:
        store.close()
    if table is None:
        return
    console.print()
    console.print(table)
    hint = _dashboard_command()
    if hint:
        # markup=False: rich would read the extra's name, [dashboard], as a tag.
        console.print(f"Dashboards: {hint}", style="dim", markup=False)


def _push_run_metrics(run_id: str) -> None:
    """Push a finished run's metrics to ``$AGENTSYSPERF_PUSHGATEWAY``, when it is set.

    After the run and outside every span, so it cannot move a measured number.
    Best effort: the store holds the run either way, and the exporter logs a
    failed push. ``run`` only — ``run-streams`` stores a row per task, which would
    leave hundreds of Pushgateway groups that never expire.
    """
    import os

    url = os.environ.get("AGENTSYSPERF_PUSHGATEWAY", "").strip()
    if not url:
        return
    from agentsysperf.exporters.prometheus_exporter import PrometheusExporter
    from agentsysperf.home import store_dsn
    from agentsysperf.storage import open_store

    console.print(f"[dim]Pushing metrics for {run_id} to {url} (job=agentsysperf).[/dim]")
    try:
        store = open_store(store_dsn(), read_only=True)
        try:
            PrometheusExporter(mode="push", pushgateway_url=url).export_run_from_store(store, run_id)
        finally:
            store.close()
    except Exception as e:  # noqa: BLE001 — the run itself is already stored
        console.print(f"[yellow]Metrics push failed ({type(e).__name__}: {e}); re-push with "
                      f"scripts/push_to_prometheus.py --from-store --run-id {run_id}.[/yellow]")


def _render_plugins(title: str, plugins: dict, *, layer_attr: str | None = None) -> None:
    """Render a table of discovered plugins."""
    table = Table(title=title, show_lines=False)
    table.add_column("Name", style="cyan", no_wrap=True)
    if layer_attr:
        table.add_column("Layer", style="magenta")
    table.add_column("Class", style="green")
    table.add_column("Module", style="dim")
    if not plugins:
        console.print(f"[yellow]No {title.lower()} discovered.[/yellow]")
        console.print("[dim]Plugins register via the relevant entry-point group in pyproject.toml.[/dim]")
        return
    for name, instance in sorted(plugins.items()):
        cls = type(instance)
        row = [name]
        if layer_attr:
            attr_value = getattr(instance, layer_attr, "")
            # Convert frozenset to comma-separated string
            if isinstance(attr_value, frozenset):
                attr_value = ", ".join(sorted(attr_value))
            row.append(str(attr_value))
        row += [cls.__name__, cls.__module__]
        table.add_row(*row)
    console.print(table)


@measurements_app.command("list")
def measurements_list() -> None:
    """List discoverable Measurement plugins."""
    _render_plugins(
        "Measurement plugins", discover_measurements(), layer_attr="layer",
    )


@measurements_app.command("profiles")
def measurements_profiles() -> None:
    """List named measurement profiles: which layers a run collects.

    A profile is recorded into every run it configures, because a cross-machine
    comparison is only checkable if a reader can confirm the measurement
    configuration held constant.
    """
    from agentsysperf import profiles as _profiles

    available = _profiles.available()
    table = Table(title="Measurement profiles", show_lines=False)
    table.add_column("Name", style="cyan", no_wrap=True)
    table.add_column("Layers", style="magenta")
    table.add_column("LLM", style="yellow")
    table.add_column("Notes", style="dim")
    for name, prof in sorted(available.items()):
        layers = ", ".join(prof.measurements) if prof.measurements else "(all discovered)"
        table.add_row(name, layers, prof.llm, prof.description)
    console.print(table)
    path = _profiles.config_path()
    console.print(
        f"[dim]User file: {path}[/dim]" if path else
        "[dim]No user profile file in effect (built-in profiles only). Add one at "
        "./agentsysperf.toml or $AGENTSYSPERF_PROFILES.[/dim]"
    )
    console.print(
        "[dim]At most ONE PMU layer per profile — enforced in code at run time "
        "(RunContext._elect_pmu_owner), not merely validated here.[/dim]"
    )


@agents_app.command("list")
def agents_list() -> None:
    """List discoverable AgentInvoker plugins and where each one's loop runs."""
    from agentsysperf.protocols import discover_agent_invokers

    invokers = discover_agent_invokers()
    table = Table(title="Agent invokers", show_lines=False)
    table.add_column("Name", style="cyan", no_wrap=True)
    table.add_column("Loop runs in", style="magenta")
    table.add_column("Class", style="green")
    table.add_column("Module", style="dim")
    for name, cls in sorted(invokers.items()):
        table.add_row(name, getattr(cls, "execution_locus", "driver"),
                      cls.__name__, cls.__module__)
    console.print(table)
    console.print(
        "[dim]Loop location is load-bearing: a 'pod' agent collapses reason+act "
        "into one span and moves the LLM client's CPU into the container, so its "
        "rows are NOT comparable with a 'driver' agent's.[/dim]"
    )


@agents_app.command("preflight")
def agents_preflight(
    agent: str = typer.Option("terminus-2", "--agent", help="Agent invoker name"),
    pool: str = typer.Option("", "--pool",
                             help="SandboxWarmPool to claim a pod from (sandbox backend)"),
    model: str = typer.Option("preflight-only", "--model",
                              help="Model name; no LLM call is made"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Check whether an environment can host an agent — before running anything.

    This is the acceptance test for an image or SandboxTemplate change. Without it
    the first missing prerequisite surfaces from deep inside the agent's own code,
    naming the symptom and revealing one gap per attempt; this names them all at
    once.
    """
    _configure_logging(verbose)
    import asyncio

    from agentsysperf.protocols import discover_agent_invokers

    invokers = discover_agent_invokers()
    if agent not in invokers:
        console.print(f"[red]unknown agent {agent!r}; installed: "
                      f"{', '.join(sorted(invokers))}[/red]")
        raise typer.Exit(1)
    invoker = invokers[agent](model=model)
    if not hasattr(invoker, "preflight"):
        console.print(f"[yellow]{agent} declares no environment requirements[/yellow]")
        raise typer.Exit(0)

    from agentsysperf.benchmarks.environments.sandbox import (
        SandboxEnvironmentConfig,
        SandboxPodEnvironment,
    )

    cfg = SandboxEnvironmentConfig(**({"warmpool": pool} if pool else {}))
    env = SandboxPodEnvironment(cfg)
    asyncio.run(env.start())
    console.print(f"Probing pod [bold]{env.sandbox_id}[/bold]"
                  + (f" from pool [bold]{pool}[/bold]" if pool else ""))
    try:
        reqs = invoker.preflight(env)
    finally:
        asyncio.run(env.stop())

    for r in reqs:
        colour = "green" if r.ok else ("red" if r.fatal else "yellow")
        console.print(f"[{colour}]{r.line()}[/{colour}]")
    blocking = [r for r in reqs if r.fatal and not r.ok]
    if blocking:
        console.print(f"\n[red]{len(blocking)} blocking requirement(s) unmet — "
                      f"{agent} cannot run here yet.[/red]")
        raise typer.Exit(1)
    console.print(f"\n[green]{agent} can run in this environment.[/green]")


@benchmarks_app.command("list")
def benchmarks_list() -> None:
    """List discoverable BenchmarkAdapter plugins."""
    _render_plugins("Benchmark adapters", discover_benchmarks())


@profiles_app.command("list")
def profiles_list() -> None:
    """List discoverable OptimizationProfile plugins.

    The "Applicable" column reflects this host's ISA: a profile requiring AMX
    cannot produce a meaningful measurement on a machine without it, so it is
    reported as unsupported rather than silently measuring the fallback path.
    """
    profiles = discover_optimization_profiles()
    if not profiles:
        _render_plugins("Optimization profiles", profiles)
        return

    from agentsysperf.platform import detect_platform

    plat = detect_platform()
    table = Table(title="Optimization profiles", show_lines=False)
    table.add_column("Name", style="cyan", no_wrap=True)
    table.add_column("Vendor", style="yellow")
    table.add_column("Requires", style="magenta")
    table.add_column("Host state", style="blue")
    table.add_column("Applicable here", style="green")
    table.add_column("Class", style="dim")
    for name, prof in sorted(profiles.items()):
        requires = getattr(prof, "requires", ()) or ()
        missing = prof.unsupported_on(plat) if hasattr(prof, "unsupported_on") else []
        host_fail = prof.host_state_failures() if hasattr(prof, "host_state_failures") else []
        if missing:
            applicable = f"[red]no — host lacks {', '.join(missing)}[/red]"
        elif host_fail:
            applicable = f"[yellow]not now — {len(host_fail)} host setting(s) differ[/yellow]"
        else:
            applicable = "[green]yes[/green]"
        spec = getattr(prof, "SPEC", None)
        hs = getattr(spec, "host_state", {}) or {}
        table.add_row(
            name,
            getattr(prof, "vendor", None) or "neutral",
            ", ".join(requires) or "—",
            ", ".join(f"{k}={v}" for k, v in hs.items()) or "—",
            applicable,
            type(prof).__name__,
        )
    console.print(table)
    console.print(
        f"[dim]Host: {plat.microarchitecture} · AMX={'yes' if plat.has_amx else 'no'} "
        f"· AVX-512={'yes' if plat.has_avx512 else 'no'}[/dim]"
    )
    console.print(
        "[dim]`agentsysperf run --profile NAME` checks host state and engagement "
        "counters and aborts if either cannot be verified; runs without --profile "
        "are recorded as 'uncontrolled'.[/dim]"
    )


@telemetry_app.command("list")
def telemetry_list() -> None:
    """List discoverable HardwareTelemetry plugins and the events they advertise.

    A telemetry plugin is the counter source behind
    ``OptimizationProfilePlugin.verify_engaged()`` — point-in-time reads
    checked against thresholds. Per-span counter *rows* come from a
    Measurement instead (``agentsysperf measurements list``).

    The "Advertised events" column is the load-bearing one: a profile can only
    be engagement-verified for counters some installed plugin advertises. The
    footer names the declared profile counters nothing advertises, so a failed
    ``verify_engaged`` is predictable from this command rather than a surprise
    mid-run.
    """
    plugins = discover_hardware_telemetry()
    if not plugins:
        _render_plugins("Hardware telemetry", plugins)
        return

    table = Table(title="Hardware telemetry", show_lines=False)
    table.add_column("Name", style="cyan", no_wrap=True)
    table.add_column("Advertised events", style="magenta")
    table.add_column("Class", style="green")
    table.add_column("Module", style="dim")
    advertised: set = set()
    for name, plugin in sorted(plugins.items()):
        events = sorted(getattr(plugin, "available_events", ()) or ())
        advertised.update(events)
        cls = type(plugin)
        table.add_row(name, ", ".join(events) or "—", cls.__name__, cls.__module__)
    console.print(table)
    console.print(
        "[dim]Counter source for OptimizationProfile.verify_engaged(); per-span "
        "counter rows are a Measurement (agentsysperf measurements list).[/dim]"
    )

    # Cross-reference what installed profiles want to verify against what any
    # installed plugin can actually read. Computed, not hardcoded: it stays
    # true if a vendor-aware plugin (e.g. intel_pcm) is installed later.
    wanted: set = set()
    for prof in discover_optimization_profiles().values():
        spec = getattr(prof, "SPEC", None)
        wanted.update(getattr(spec, "verify_counters", None) or ())
    unverifiable = sorted(wanted - advertised)
    if unverifiable:
        console.print(
            f"[yellow]Not advertised by any installed plugin: "
            f"{', '.join(unverifiable)}[/yellow]"
        )
        console.print(
            "[dim]Profiles declaring those counters fail engagement verify with an "
            "explicit \"counter not advertised\" — honest by design, not a bug. "
            "Those are derived metric names, not raw perf events, so closing the "
            "gap needs a plugin that computes them; vendor PMU codes alone are not "
            "enough, and the hugepage / QAT / oneDNN counters are not PMU "
            "quantities at all. See docs/measurement_layers.md.[/dim]"
        )
    elif wanted:
        console.print(
            "[dim]Every counter declared by an installed profile is advertised "
            "by some installed plugin.[/dim]"
        )
    console.print(
        "[dim]Whether this host actually permits the reads: agentsysperf preflight.[/dim]"
    )


@analyzers_app.command("list")
def analyzers_list() -> None:
    """List discoverable Analyzer plugins."""
    _render_plugins("Analyzer plugins", discover_analyzers(), layer_attr="input_layers")


@app.command("list")
def list_all() -> None:
    """List every discoverable plugin (benchmarks, measurements, profiles, telemetry, analyzers, engines).

    Shortcut for the five per-group subcommands. Useful for quick
    "what's installed?" checks; drill into a single group with
    ``agentsysperf benchmarks list``, ``agentsysperf measurements list``,
    etc.
    """
    _render_plugins("Benchmark adapters", discover_benchmarks())
    _render_plugins(
        "Measurement plugins", discover_measurements(), layer_attr="layer",
    )
    _render_plugins("Optimization profiles", discover_optimization_profiles())
    _render_plugins("Hardware telemetry", discover_hardware_telemetry())
    _render_plugins("Analyzer plugins", discover_analyzers())
    _render_plugins("Execution engines", discover_engines())


@app.command("analyze")
def analyze(
    results_dir: Path = typer.Argument(..., help="Directory containing measurement records (output_dir from a run)"),
    format: str = typer.Option("tree", help="Output format: 'tree' or 'json'"),
) -> None:
    """Analyze measurement records and produce insights.

    Loads MeasurementRecords from the specified results directory,
    runs all discovered Analyzer plugins, and displays the insights.

    Example:
        agentsysperf analyze /tmp/agentsysperf_scratch/synthetic_l1_l3/
    """
    # Load records from results_dir
    if not results_dir.exists():
        console.print(f"[red]Error: Directory not found: {results_dir}[/red]")
        raise typer.Exit(1)

    # For the initial implementation, we'll reconstruct records from the run
    # by looking for the known measurement output files
    records = _load_records_from_dir(results_dir)

    if not records:
        console.print(f"[yellow]No measurement records found in {results_dir}[/yellow]")
        console.print("[dim]Tip: Make sure you ran a benchmark with measurements enabled[/dim]")
        raise typer.Exit(1)

    # Discover and run analyzers
    analyzers = discover_analyzers()

    if not analyzers:
        console.print("[yellow]No analyzer plugins discovered[/yellow]")
        raise typer.Exit(1)

    console.print(f"\n[bold]Analyzing {len(records)} measurement records with {len(analyzers)} analyzers...[/bold]\n")

    all_results = []
    for analyzer_name, analyzer in sorted(analyzers.items()):
        try:
            results = list(analyzer.analyze(records))
            all_results.extend(results)
        except Exception as e:
            console.print(f"[red]Analyzer {analyzer_name} failed: {e}[/red]")

    if not all_results:
        console.print("[yellow]No analysis results produced[/yellow]")
        return

    # Display results
    if format == "json":
        _render_json(all_results)
    else:
        _render_tree(all_results, records)


def _load_records_from_dir(results_dir: Path) -> list[MeasurementRecord]:
    """Load MeasurementRecords from a results directory.

    This is a simplified implementation that reconstructs records from
    the known output files. In production, records would be serialized
    to a structured format (JSON, Parquet, etc.).
    """
    # For now, return empty list - the actual implementation would read
    # from serialized measurement records. The examples will need to be
    # updated to serialize records to JSON.
    records_file = results_dir / "measurement_records.json"
    if records_file.exists():
        with open(records_file) as f:
            data = json.load(f)
            return [MeasurementRecord(**r) for r in data]
    return []


def _render_tree(results: list, records: list[MeasurementRecord]) -> None:
    """Render analysis results as a rich tree."""
    # Group by span_id
    by_span = {}
    run_wide = []

    for result in results:
        if result.span_id:
            by_span.setdefault(result.span_id, []).append(result)
        else:
            run_wide.append(result)

    # Render per-span results
    for span_id in sorted(by_span.keys()):
        span_results = by_span[span_id]
        # Extract task name from span_id (format: run-id::task-id)
        task_name = span_id.split("::")[-1] if "::" in span_id else span_id

        tree = Tree(f"[bold cyan]{task_name}[/bold cyan]")
        for result in span_results:
            # No green/yellow/red: the value is fixed per rule, not a measured certainty.
            branch = tree.add(
                f"[bold]{result.analyzer_name}[/bold]: {result.verdict} "
                f"[dim](rule confidence: {result.confidence:.2f})[/dim]"
            )

            # Evidence
            if result.evidence:
                evidence_str = ", ".join(f"{k}={v}" for k, v in list(result.evidence.items())[:3])
                branch.add(f"[dim]Evidence: {evidence_str}[/dim]")

            # Recommendations
            if result.recommendations:
                rec_branch = branch.add("[bold]→[/bold] Recommendations:")
                for rec in result.recommendations[:2]:  # Show top 2
                    rec_branch.add(f"[dim]• {rec}[/dim]")

        console.print(tree)
        console.print()

    # Render run-wide results
    if run_wide:
        tree = Tree("[bold cyan]Run-wide Analysis[/bold cyan]")
        for result in run_wide:
            branch = tree.add(
                f"[bold]{result.analyzer_name}[/bold]: {result.verdict} "
                f"[dim](rule confidence: {result.confidence:.2f})[/dim]"
            )
            if result.evidence:
                evidence_str = ", ".join(f"{k}={v}" for k, v in result.evidence.items())
                branch.add(f"[dim]Evidence: {evidence_str}[/dim]")
            if result.recommendations:
                for rec in result.recommendations:
                    branch.add(f"[dim]→ {rec}[/dim]")
        console.print(tree)


def _render_json(results: list) -> None:
    """Render analysis results as JSON."""
    output = [
        {
            "analyzer": r.analyzer_name,
            "verdict": r.verdict,
            "confidence": r.confidence,
            "evidence": dict(r.evidence),
            "recommendations": list(r.recommendations),
            "span_id": r.span_id,
        }
        for r in results
    ]
    console.print_json(data=output)


@app.command("analytics")
def analytics(
    benchmark: Optional[str] = typer.Option(None, help="Filter to one benchmark_id"),
) -> None:
    """Cross-run analytical summary via DuckDB (optional 'analytics' extra).

    DuckDB reads the canonical store directly (zero copy) for wide aggregation.
    Falls over to a clear install hint if the extra isn't installed.

    Example:
        agentsysperf analytics
    """
    try:
        from agentsysperf.storage import duckdb_analytics as dk
    except ImportError as e:
        # markup=False: rich would read the extra's name, [analytics], as a tag.
        console.print(str(e), style="red", markup=False)
        raise typer.Exit(1)
    try:
        n = dk.measurement_count()
        console.print(f"[bold]Measurement rows in store:[/bold] {n}")
        if n < 10_000:
            console.print("[dim](For small stores a direct query is faster; DuckDB pays off as the store grows.)[/dim]")
        rows = dk.ipc_by_benchmark()
        if not rows:
            console.print("[yellow]No measurements with IPC in the store yet.[/yellow]")
            return
        table = Table(title="Mean IPC by benchmark (all runs)")
        for col in ("benchmark", "runs", "avg_ipc", "avg_cache_miss_%"):
            table.add_column(col)
        for b, runs, ipc, miss in rows:
            table.add_row(str(b), str(runs), str(ipc), str(miss))
        console.print(table)
    except ImportError as e:
        # markup=False: rich would read the extra's name, [analytics], as a tag.
        console.print(str(e), style="red", markup=False)
        raise typer.Exit(1)


@app.command("export")
def export(
    out: Path = typer.Argument(..., help="Output .parquet path"),
    table: str = typer.Option("measurements", help="Store table to export"),
) -> None:
    """Export a store table to Parquet (publishable / cold-tier bundle).

    Requires the optional 'analytics' extra (DuckDB). Example:
        agentsysperf export /tmp/measurements.parquet
    """
    try:
        from agentsysperf.storage import duckdb_analytics as dk
    except ImportError as e:
        # markup=False: rich would read the extra's name, [analytics], as a tag.
        console.print(str(e), style="red", markup=False)
        raise typer.Exit(1)
    try:
        written = dk.export_parquet(out, table=table)
        console.print(f"[green]Wrote {written}[/green]")
    except ImportError as e:
        # markup=False: rich would read the extra's name, [analytics], as a tag.
        console.print(str(e), style="red", markup=False)
        raise typer.Exit(1)


# ─── db: results-store management ─────────────────────────────────────

def _open_store(read_only: bool = True):
    """Open the canonical store: the configured DSN, else the local SQLite file.

    For read-only callers with no DSN, a missing DB file would raise lazily on
    first query (sqlite ro can't create it) — so we ensure it exists by opening
    it writable once (creates an empty, migrated store), which makes `db ls` on a
    fresh machine print 'No runs' instead of crashing.

    The store is closed when the command exits, on every path including
    ``typer.Exit``: a Postgres session left open holds its locks until the
    process dies."""
    import click

    from agentsysperf.home import default_db_path, store_dsn
    from agentsysperf.storage import open_store
    dsn = store_dsn()
    if read_only and not dsn and not default_db_path().exists():
        # Create+migrate an empty store, then reopen read-only.
        open_store(None).close()
    store = open_store(dsn, read_only=read_only)
    ctx = click.get_current_context(silent=True)
    if ctx is not None:
        ctx.call_on_close(store.close)
    return store


@db_app.command("ls")
def db_ls(
    benchmark: Optional[str] = typer.Option(None, help="Filter to one benchmark_id"),
    limit: int = typer.Option(50, help="Max runs to show (newest first)"),
) -> None:
    """List runs in the canonical store, newest first.

    ``passed`` is over the scored tasks; ``errors`` counts the tasks that ended in an
    execution error (status error), which are not scored.

    Example:
        agentsysperf db ls
        agentsysperf db ls --benchmark terminal-bench
    """
    store = _open_store()
    runs = store.list_runs(benchmark_id=benchmark, limit=limit)
    if not runs:
        console.print("[yellow]No runs in the store.[/yellow]")
        console.print(f"[dim]Store: {store.describe()}[/dim]")
        return
    from agentsysperf.storage.task_outcomes import run_counts

    table = Table(title=f"Runs ({len(runs)})")
    for col in ("run_id", "benchmark", "model", "hardware_sku", "owner", "tasks",
                "passed", "errors"):
        table.add_column(col, overflow="fold")
    for r in runs:
        # passed over scored: a task in an execution error is not a wrong answer.
        counts = run_counts(r)
        table.add_row(
            str(r.get("run_id")), str(r.get("benchmark_id") or "—"),
            str(r.get("model") or "—"), str(r.get("hardware_sku") or "—"),
            str(r.get("owner_id") or "—"), str(counts.total), counts.passed_label(),
            str(counts.errors) if counts.errors else "—",
        )
    console.print(table)
    console.print("[dim]passed: of the scored tasks. errors: tasks that ended in an "
                  "execution error (status error), not scored.[/dim]")
    console.print(f"[dim]Store: {store.describe()}[/dim]")


@db_app.command("show")
def db_show(run_id: str = typer.Argument(..., help="Run id to inspect")) -> None:
    """Show one run's metadata, tasks, and measurement-layer coverage.

    Example:
        agentsysperf db show dashboard_demo
    """
    store = _open_store()
    run = store.get_run(run_id)
    if run is None:
        console.print(f"[red]No run {run_id!r} in the store.[/red]")
        raise typer.Exit(1)
    from rich.markup import escape

    from agentsysperf.storage.provenance import built_from
    from agentsysperf.storage.task_outcomes import task_counts

    console.print(f"[bold]Run[/bold] {run_id}")
    for k in ("benchmark_id", "model", "hardware_sku", "optimization_profile",
              "owner_id", "host_id", "status"):
        if run.get(k) is not None:
            console.print(f"  {k}: {run[k]}")
    meta = run.get("metadata") or {}
    # The build that measured it (run_driver._provenance); agentsysperf_version is the same
    # for every commit of a release.
    for k, v in built_from(meta.get("provenance")).items():
        if v:
            console.print(f"  {k}: {escape(str(v))}")
    if run.get("status") == "aborted" and meta.get("abort_reason"):
        console.print(f"  abort reason: {escape(str(meta['abort_reason']))}")
    tasks = store.query_tasks(run_id)
    # Passed over scored (storage/task_outcomes.py), as db ls, the report and `run` count:
    # a task in an execution error is not a wrong answer, so the raw passed_tasks over
    # total_tasks is not shown as if it were the score.
    console.print(f"  tasks: {len(tasks)}, {task_counts(tasks).summary(rate=True)}")
    for t in tasks:
        status = t.get("status")
        # Only a scored task (or one stored before status existed) has a verdict.
        verdict = "" if status in ("error", "unscored") else (
            ", passed" if t.get("passed") else ", failed")
        error = f": {escape(str(t['error']))}" if t.get("error") else ""
        console.print(f"    {escape(str(t.get('task_id')))}: {status or 'no status'}"
                      f"{verdict}{error}")
    stopped = meta.get("stopped_early_tasks") or {}
    if stopped:
        # The agent loop ended before it submitted (runs.metadata says why).
        console.print(f"  stopped early: {len(stopped)} task(s): " + ", ".join(sorted(stopped)))
    meas = store.query_measurements(run_id)
    layers: dict = {}
    for m in meas:
        layers[m["layer"]] = layers.get(m["layer"], 0) + 1
    console.print(f"  measurements by layer: {layers or '—'}")


@db_app.command("rm")
def db_rm(
    run_id: str = typer.Argument(..., help="Run id to delete"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation"),
) -> None:
    """Delete a run and cascade its tasks/measurements/spans/verdicts.

    Destructive. Prompts unless --yes. Example:
        agentsysperf db rm bad_run --yes
    """
    store = _open_store(read_only=False)
    if store.get_run(run_id) is None:
        console.print(f"[red]No run {run_id!r} in the store.[/red]")
        raise typer.Exit(1)
    if not yes:
        typer.confirm(f"Delete run {run_id!r} and all its data?", abort=True)
    n = store.delete_run(run_id)
    console.print(f"[green]Deleted {n} run(s).[/green]" if n
                  else "[yellow]Nothing deleted.[/yellow]")


_ENGINE_HELP = ("Where tasks run: docker (default) | k8s-sandbox (Kubernetes agent-sandbox "
                "via the router; also accepted: sandbox) | host (this machine, no container; "
                "container tasks are refused) | an installed plugin. Env fallback: "
                "$AGENTSYSPERF_ENGINE. Installed engines: `agentsysperf list`.")
# run-streams' own: `host` runs `run` only (it has no stream backend), so it is not offered.
_STREAMS_ENGINE_HELP = ("Where tasks run: docker (default) | k8s-sandbox (Kubernetes agent-sandbox "
                        "via the router; also accepted: sandbox; also needs "
                        "--sandbox-provision image|pool) | an installed plugin that "
                        "supports run-streams. Env fallback: $AGENTSYSPERF_ENGINE. Installed "
                        "engines: `agentsysperf list`.")
_STREAMS_PROVISION_HELP = ("Sandbox pod source, required on k8s-sandbox: image (task's own image, "
                           "scorable) | pool (generic warm pod: admission and provisioning only, "
                           "Terminal-Bench cannot execute there). Env fallback: "
                           "$AGENTSYSPERF_STREAM_PROVISION")


def _resolve_engine_or_exit(command: str, **kw):
    """Validate the engine name only (no binding), or exit 2 naming why."""
    from agentsysperf.engines import EngineError, resolve_engine

    try:
        return resolve_engine(command, **kw)
    except EngineError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(2)


def _bind_engine(command: str, *, engine: Optional[str] = None, environment: Optional[str] = None,
                 run_id: str = "", options: Optional[dict] = None, benchmark: str = ""):
    """Resolve and bind the engine, or exit 2 naming why. Before any work: no Lease yet."""
    from agentsysperf.engines import EngineContext, bind, resolve_engine

    try:
        choice = resolve_engine(command, engine=engine, environment=environment)
        name, selected_by = choice.name, choice.source
        if benchmark:
            from agentsysperf.run_driver import benchmark_takes_engine

            if not benchmark_takes_engine(benchmark):
                # Its tasks run in this process and its adapter takes no factory, so an
                # engine named on the command line would be dropped without a word.
                # One exported in the environment is not a request about this run.
                if selected_by in ("--engine", "--environment") and name != "host":
                    raise ValueError(f"{selected_by} {name} does not apply to benchmark "
                                     f"{benchmark!r}: it runs its tasks in this process")
                if not (name == "host" and selected_by.startswith("--")):
                    name, selected_by = "host", "adapter"
        binding = bind(name, EngineContext(command, run_id, options or {}, benchmark),
                       selected_by=selected_by)
    except ValueError as e:  # EngineError, and the factories' own config refusals
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(2)
    except RuntimeError as e:
        # SandboxStreamBackend.pool(): no cluster, no warm pool with ready pods, or
        # two of them. The engine cannot be bound, which is the same refusal as a
        # misconfigured one; it used to escape as a traceback.
        console.print(f"[red]engine {name}: {e}[/red]")
        raise typer.Exit(2)
    if binding.banner:
        console.print(f"[cyan]{binding.banner}[/cyan]")
    for warning in binding.warnings:
        console.print(f"[yellow]{warning}[/yellow]")
    return binding


def _streams_boot_from_task_images(engine: Optional[str], provision: Optional[str]) -> bool:
    """Whether run-streams will boot each task's Sandbox from the task's own image: the
    k8s-sandbox engine with image provisioning (--sandbox-provision, else
    AGENTSYSPERF_STREAM_PROVISION, as the engine resolves it). An engine that does not
    resolve is not screened here: binding refuses it, before any work."""
    from agentsysperf.engines import EngineError, resolve_engine
    from agentsysperf.engines.builtin import stream_provision

    try:
        name = resolve_engine("run-streams", engine=engine).name
    except EngineError:
        return False
    return name == "k8s-sandbox" and stream_provision(flag=provision) == "image"


def _screen_tasks_or_exit(names: List[str], *, source: str, image: bool, dataset: str):
    """The shipped image screen applied to *names*, or exit 2 when it refuses the run."""
    from agentsysperf import image_screen

    selection = image_screen.select(names, source=source, image=image, dataset=dataset)
    refusal = selection.refusal()
    if refusal:
        console.print(f"[red]{refusal}[/red]")
        raise typer.Exit(2)
    return selection


def _print_screen_notes(selection) -> None:
    for line in selection.notes():
        console.print(f"[yellow]{line}[/yellow]")


def _parse_adapter_args(pairs: List[str]) -> dict:
    """``["k=v", ...]`` -> kwargs; values parsed as JSON when possible."""
    import json as _json

    out: dict = {}
    for pair in pairs:
        key, sep, raw = pair.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"--adapter-arg expects KEY=VALUE, got {pair!r}")
        try:
            out[key.strip()] = _json.loads(raw)
        except ValueError:
            out[key.strip()] = raw
    return out


@app.command("run")
def run(
    benchmark: str = typer.Option("terminal-bench", "--benchmark", "-b",
                                  help="Benchmark: terminal-bench | swe-bench | synthetic_cpu, or "
                                       "any installed adapter (`agentsysperf benchmarks list`)"),
    allow_profile_mismatch: bool = typer.Option(
        False, "--allow-profile-mismatch",
        help="Run even if the measurement profile's requirements are unmet (e.g. "
             "a live LLM under a profile that requires replay). The run is stored "
             "as measurement_profile_satisfied=False and is NOT comparable."),
    profile: Optional[str] = typer.Option(
        None, "--measurement-profile",
        help="Which measurement layers to collect (see `agentsysperf measurements "
             "profiles`). Omitted = every discovered layer. Use 'baseline' for "
             "cross-vendor comparisons. NOT --profile, which names the host tuning "
             "the run is taken under."),
    model: str = typer.Option("gpt-4o-mini", help="LiteLLM model (terminal-bench)"),
    num_tasks: Optional[int] = typer.Option(None, "--num-tasks", "-n",
                                            help="Run the first N tasks"),
    full: bool = typer.Option(False, "--full", help="Run all tasks in the dataset"),
    tasks: Optional[str] = typer.Option(None, "--tasks",
                                       help="Comma-separated explicit task names"),
    dataset: str = typer.Option("", "--dataset",
                                help="Harbor dataset: org/name (package registry) or a flat name (legacy registry). Default: the benchmark's own dataset"),
    ref: Optional[str] = typer.Option(None, "--ref",
                                      help="Dataset version, tag, or sha256: digest (default: the registry's latest)"),
    max_turns: int = typer.Option(200, help="Max agent turns per task"),
    timeout: int = typer.Option(3600, help="Per-task wall-clock cap (seconds)"),
    run_id: Optional[str] = typer.Option(None, "--run-id", help="Run id (default: benchmark+timestamp)"),
    output: Optional[Path] = typer.Option(None, "--output", help="Artifact dir"),
    record: Optional[Path] = typer.Option(None, "--record", help="Record LLM turns to this fixture"),
    replay: Optional[Path] = typer.Option(None, "--replay", help="Replay LLM turns from this fixture (no live LLM, no $)"),
    upstream: Optional[str] = typer.Option(None, "--upstream", help="Real LLM base URL for --record (default: $OPENAI_BASE_URL, else $OPENAI_API_BASE)"),
    llm_base_url: Optional[str] = typer.Option(
        None, "--llm-base-url",
        help="LLM base URL for the live run — e.g. a genai-gateway endpoint. "
             "Overrides $OPENAI_BASE_URL/$OPENAI_API_BASE; unset uses those."),
    llm_api_key: Optional[str] = typer.Option(
        None, "--llm-api-key",
        help="LLM API key for the live run. Overrides $OPENAI_API_KEY; unset "
             "uses it. Terminus-2 reads the key from the environment only."),
    engine: Optional[str] = typer.Option(None, "--engine", "-e", help=_ENGINE_HELP),
    # Pre-2.0 spelling, accepted silently in 2.x. A separate option, not an alias of
    # --engine, so `--engine X --environment Y` is detected instead of last-one-wins.
    environment: Optional[str] = typer.Option(None, "--environment", hidden=True,
                                              help="Pre-2.0 name of --engine"),
    sandbox_router: Optional[str] = typer.Option(None, "--sandbox-router",
                                                 help="Sandbox router URL (default: $SANDBOX_ROUTER_URL or auto-detect)"),
    sandbox_provision: Optional[str] = typer.Option(None, "--sandbox-provision",
                                          help="Sandbox pod source: auto (default) | image (task's own image, scorable) | pool (generic warm pod)"),
    sandbox_node: Optional[str] = typer.Option(None, "--sandbox-node",
                                               help="Pin sandbox pods to this node (placement must be deterministic to compare runs)"),
    agent: Optional[str] = typer.Option(None, "--agent",
                                        help="Agent invoker (see `agentsysperf agents list`). "
                                             "Default: litellm, or noop for synthetic"),
    adapter_arg: Optional[List[str]] = typer.Option(
        None, "--adapter-arg", "-A",
        help="KEY=VALUE passed to the benchmark adapter's constructor "
             "(repeatable; VALUE parsed as JSON when it parses, else a string), "
             "e.g. -A subset=verified -A split=test"),
    on_divergence: str = typer.Option(
        "abort", "--on-divergence",
        help="--replay: abort (fail a task whose command output differs from the "
             "recording) | flag (keep going; the run is stored as invalid)"),
    allow_unverified_fixture: bool = typer.Option(
        False, "--allow-unverified-fixture",
        help="--replay a legacy fixture with no observation fingerprints "
             "(the run is stored as invalid/unverified)"),
    optimization_profile: Optional[str] = typer.Option(
        None, "--profile",
        help="Optimization profile to run under (`agentsysperf profiles list`). "
             "Its host preconditions are checked before the run and its "
             "engagement counters verified; a profile that cannot be verified "
             "aborts the run. Omitted: the run is recorded as 'uncontrolled'."),
    verbose: bool = typer.Option(False, "--verbose", "-v",
                                 help="Show INFO logs, including why a probe or analyzer skipped"),
) -> None:
    """Run a benchmark and persist it to the canonical store.

    The result is immediately visible to `agentsysperf db ls`, the dashboards
    (via the data-access layer), and `agentsysperf report`.

    Replay journal (the cache): --record once to capture LLM turns, then
    --replay to re-run free — skips the costly/nondeterministic LLM calls while
    still measuring hardware on THIS machine. --replay requires --tasks: the
    fixture holds a fixed recorded set, and -n/--full would slice the dataset.

    Examples:
        agentsysperf run --benchmark synthetic_cpu --num-tasks 3
        agentsysperf run -b terminal-bench --tasks fix-git,regex-chess --record /tmp/tb2.jsonl   # live, needs OPENAI_API_KEY
        agentsysperf run -b terminal-bench --tasks fix-git,regex-chess --replay /tmp/tb2.jsonl   # free
        agentsysperf run -b swe-bench -n 2        # Harbor swebench-verified, scored

    Tasks that cannot be measured honestly (GPU, Windows, multi-step, separate
    verifier, MCP-driven) are refused at load and counted in run provenance
    rather than run and scored as zeros.

    Exits 1 when any task ended in an execution error (stored with status
    error: it never started, or its agent could not reach the model); such a
    task is not scored and is left out of the throughput. A task the agent ran
    and failed is a scored result and leaves the exit code 0.

    On k8s-sandbox with --sandbox-provision auto (the default) or image, a task
    boots from its own image, which needs python3 and pip, so the shipped image
    screen (data/tb2_screen.json) applies: a --tasks entry it failed is refused
    with exit 2 before any Sandbox, and a -n/--full slice drops the tasks it
    failed and says which, so the run can hold fewer than -n.
    """
    from agentsysperf.run_driver import RunConfig, run_benchmark

    _configure_logging(verbose)

    if record and replay:
        console.print("[red]--record and --replay are mutually exclusive.[/red]")
        raise typer.Exit(1)

    # --replay needs an EXPLICIT task list. -n/--full slice the dataset in its own
    # order, while a fixture holds whichever trials happened to be recorded, keyed
    # by sha256(first user message) — so the two sets coincide only by luck and
    # every non-overlapping task misses. We cannot intersect them for you: the
    # fixture stores trial_key hashes, not task names, and recovering a name would
    # mean building each task's prompt with the same agent that recorded it.
    # Checked here, before the engine binds and before the node Lease is taken.
    if replay and not tasks:
        selector = "--full" if full else f"-n {num_tasks}" if num_tasks else "no task selector"
        console.print(
            f"[red]--replay requires --tasks; got {selector}.[/red]\n"
            "  -n/--full pick tasks from the dataset, but the fixture holds a fixed\n"
            "  recorded set. Any task not in it misses, and a miss is fatal.\n"
            f"  Name the recorded tasks explicitly:  --tasks task-a,task-b"
        )
        if replay.exists():
            from agentsysperf.replay.fixture import fixture_stats

            st = fixture_stats(replay)
            console.print(
                f"  [dim]{replay} holds {st.n_trials} trial(s), {st.n_entries} turn(s), "
                f"avg {st.avg_turns:.1f} turns/trial. Trial keys are hashes, so the\n"
                f"  task names must come from whatever recorded it.[/dim]"
            )
        else:
            console.print(f"  [yellow]Note: {replay} does not exist.[/yellow]")
        raise typer.Exit(1)

    mode = "record" if record else "replay" if replay else "off"
    fixture = record or replay

    from agentsysperf.run_driver import benchmark_takes_engine

    try:
        extra_kwargs = _parse_adapter_args(adapter_arg or [])
    except ValueError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)
    # force_build is the Harbor adapters' argument; another adapter's constructor
    # would refuse it.
    adapter_kwargs: dict = {"force_build": False} if benchmark_takes_engine(benchmark) else {}
    adapter_kwargs.update(extra_kwargs)
    binding = _bind_engine("run", engine=engine, environment=environment, benchmark=benchmark,
                           options={"sandbox_router": sandbox_router,
                                    "sandbox_provision": sandbox_provision,
                                    "sandbox_node": sandbox_node})
    if binding.environment_factory is not None:
        adapter_kwargs["environment_factory"] = binding.environment_factory

    # Flag overrides env; unset falls through to the invoker's own env
    # precedence. Same env-var convention as AGENTSYSPERF_STREAM_* elsewhere.
    # Only for a live run: in record/replay the ReplayProxy owns the endpoint
    # (run_benchmark points the invoker at it via env), so an explicit base URL
    # here would bypass the proxy and defeat the journal.
    import os  # local, matching this module's convention (see below)
    resolved_base_url = resolved_api_key = None
    if mode == "off":
        resolved_base_url = (
            llm_base_url
            or os.environ.get("OPENAI_BASE_URL")
            or os.environ.get("OPENAI_API_BASE")
        )
        resolved_api_key = llm_api_key or os.environ.get("OPENAI_API_KEY")

    cfg = RunConfig(
        benchmark=benchmark, model=model,
        api_base=resolved_base_url, api_key=resolved_api_key,
        num_tasks=num_tasks, full=full,
        tasks=[t.strip() for t in tasks.split(",")] if tasks else None,
        max_turns=max_turns, timeout_s=timeout,
        run_id=run_id, output_dir=output,
        replay_mode=mode, fixture=fixture, upstream=upstream,
        dataset_name=dataset, dataset_ref=ref,
        adapter_kwargs=adapter_kwargs,
        engine=binding.metadata(),
        profile=profile,
        allow_profile_mismatch=allow_profile_mismatch,
        agent=agent,
        # Only here: run-streams workers copy a base cfg built without it, so
        # hundreds of slots never interleave progress text.
        progress=True,
        optimization_profile=optimization_profile,
        on_divergence=on_divergence,
        allow_unverified_fixture=allow_unverified_fixture,
    )
    # A Sandbox booted from the task's own image needs python3 and pip in it. `auto`, the
    # default, boots every task whose image resolves from that image, so it is screened
    # as `image` is. Named tasks are refused here; a -n/--full slice is trimmed once the
    # dataset has said which tasks it holds (run_driver._screen_dataset_slice).
    if binding.engine == "k8s-sandbox" and (sandbox_provision or "auto") in ("auto", "image"):
        from agentsysperf import image_screen

        if cfg.tasks:
            selection = _screen_tasks_or_exit(list(cfg.tasks), source=image_screen.NAMED,
                                              image=True, dataset=cfg.dataset_name)
            _print_screen_notes(selection)
            cfg.task_selection = selection.metadata()
        else:
            cfg.image_screen = True
    _install_sigterm()
    import time  # local, matching this module's convention
    from agentsysperf.launch import lease as _lease
    try:
        with _lease.held(cfg.run_id or f"run-{int(time.time())}", engine=binding.engine):
            summary = run_benchmark(cfg)
    except _lease.Busy as busy:
        console.print(f"[red]Refused: {busy}[/red]")
        raise typer.Exit(_BUSY_EXIT)
    except _Terminated:
        console.print(f"[red]Terminated (SIGTERM); cleanup ran. Exiting {_SIGTERM_EXIT}.[/red]")
        raise typer.Exit(_SIGTERM_EXIT)
    except Exception as e:
        # ALWAYS print the exception type. Several exceptions that surface here
        # have an empty str() -- httpx.ConnectTimeout is the one that bit us --
        # so an f-string on the instance alone renders "Run failed:" with no
        # cause at all, which is indistinguishable from a silent failure.
        detail = str(e).strip()
        console.print(
            f"[red]Run failed: {type(e).__name__}"
            f"{': ' + detail if detail else ' (no message)'}[/red]"
        )
        if verbose:
            console.print_exception()
        else:
            console.print("[dim]Re-run with --verbose for the traceback.[/dim]")
        raise typer.Exit(1)
    from agentsysperf.storage.task_outcomes import TaskCounts

    errors = summary.execution_failures
    # Passed over scored (storage/task_outcomes.py), as the reports and db ls count:
    # neither an execution error nor an unscored task is a wrong answer.
    counts = TaskCounts(summary.total, summary.passed, errors, summary.unscored)
    if errors:
        # Red and exit 1: a task that never ran, or whose agent never reached the
        # model, is not a wrong answer, and a 0/1 with exit 0 reads as one.
        rest = f"; {counts.passed_label()} of the rest passed" if counts.scored else ""
        if counts.unscored:
            rest += f"{',' if rest else ';'} {counts.unscored} unscored"
        console.print(
            f"[red]Run {summary.run_id}: {errors} of {summary.total} task(s) ended in an "
            f"execution error (stored with status error: not scored, not in the "
            f"throughput){rest}, {summary.records} records.[/red]"
        )
    else:
        console.print(
            f"[green]Run {summary.run_id}: {counts.summary()}, "
            f"{summary.records} records.[/green]"
        )
    if not summary.valid:
        console.print("[red]Run is INVALID (its data is stored, marked invalid):[/red]")
        for why in summary.invalid_reasons:
            console.print(f"  - {why}", style="red", markup=False)
    if summary.coverage is not None:
        cov = summary.coverage
        # Amber when anything was silent: "9 records" alone reads as success,
        # and a 3-of-5 run should not look like a 5-of-5 one.
        partial = bool(cov.measurements_silent or cov.analyzers_silent)
        style = "yellow" if partial else "green"
        for line in cov.as_lines():
            console.print(f"[{style}]{line}[/{style}]")
    console.print(f"[dim]Store: {summary.db_path} · inspect: agentsysperf db show {summary.run_id}[/dim]")
    # The per-task table is cosmetic: the run is stored either way, so a failure
    # to render it must never turn a finished run into a failed command.
    try:
        _render_run_metrics_table(summary.run_id)
    except Exception as e:  # noqa: BLE001 — see above
        logging.getLogger(__name__).debug("metrics table skipped: %s", e)
    _push_run_metrics(summary.run_id)
    if errors:
        raise typer.Exit(1)
    if not summary.valid:
        raise typer.Exit(2)


def _failure_text(exc: BaseException) -> str:
    """What went wrong, for one line: the errors inside an exception group, not the group.
    Measured: a ladder whose rungs failed printed only "unhandled errors in a TaskGroup
    (1 sub-exception)", which names no cause."""
    def leaves(e: BaseException) -> List[BaseException]:
        if isinstance(e, BaseExceptionGroup):
            return [x for sub in e.exceptions for x in leaves(sub)]
        return [e]
    return "; ".join(f"{type(e).__name__}: {e}" for e in leaves(exc))


@app.command("run-streams")
def run_streams(
    tasks: str | None = typer.Option(
        None,
        "--tasks",
        help=(
            "Comma-separated Terminal-Bench task names "
            "(default: clean_tasks_23.txt). Under image provisioning on k8s-sandbox, "
            "the default set drops the tasks the shipped image screen did not pass, "
            "and a named one is refused"
        ),
    ),
    slots: Optional[int] = typer.Option(
        None,
        "--slots",
        min=1,
        help="Exact number of unpinned task-sized worker slots",
    ),
    rungs: Optional[str] = typer.Option(
        None,
        "--rungs",
        help=(
            "Comma-separated slot counts run one after another as a ladder, e.g. "
            "1,8,16. Instead of --slots. Rung N stores each task run as "
            "<run-id>_n<N>_s<slot>_<task>[_r<k>]; no row is named after the rung."
        ),
    ),
    total_cores: Optional[int] = typer.Option(
        None,
        "--total-cores",
        min=1,
        help=(
            "Compatibility alias for --slots when unpinned; required CPU budget "
            "when --pin-cores is selected"
        ),
    ),
    pin_cores: bool = typer.Option(
        False,
        "--pin-cores",
        help="Opt into NUMA-local CPU sets and the pinned total-core planner",
    ),
    max_slots: int = typer.Option(
        4096,
        "--max-slots",
        min=1,
        help="Maximum allowed worker slots",
    ),
    stream_multiple: float = typer.Option(
        2.0,
        "--stream-multiple",
        min=0.1,
        help="Target task waves per planned worker slot",
    ),
    model: str = typer.Option(
        "openai/agentsysperf-proxy",
        help="LiteLLM model",
    ),
    replay: Optional[Path] = typer.Option(
        None,
        "--replay",
        help="Replay fixture. Without it, calls use the live model without recording.",
    ),
    on_divergence: str = typer.Option(
        "abort", "--on-divergence",
        help="--replay: abort (fail a task whose command output differs from the "
             "recording) | flag (keep going; its run is stored as invalid)"),
    allow_unverified_fixture: bool = typer.Option(
        False, "--allow-unverified-fixture",
        help="--replay a legacy fixture with no observation fingerprints "
             "(every task run is stored as invalid/unverified)"),
    timeout: int = typer.Option(3600, "--timeout", min=1,
                                help="Per-task wall-clock cap in seconds"),
    max_turns: int = typer.Option(
        1_000_000,
        "--max-turns",
        min=1,
        help="Maximum agent turns per task",
    ),
    launch_stagger: float = typer.Option(
        0.0,
        "--launch-stagger",
        min=0.0,
        help="Seconds to wait between worker starts",
    ),
    run_id: Optional[str] = typer.Option(
        None,
        "--run-id",
        help="Base run id (default: task-sized stream plus timestamp)",
    ),
    output: Optional[Path] = typer.Option(
        None,
        "--output",
        help="Artifact directory",
    ),
    dataset: str = typer.Option(
        "terminal-bench/terminal-bench-2",
        "--dataset",
        help="Harbor dataset identifier",
    ),
    ref: str = typer.Option(
        "1", "--ref",
        help=(
            "Harbor dataset revision. Pinned, where run takes the registry's latest, so "
            "every rung and repeat of a ladder runs one dataset revision; stored on every "
            "task run as dataset_ref, and what it resolved to as dataset_resolved_ref"
        ),
    ),
    engine: Optional[str] = typer.Option(
        None, "--engine", "-e",
        help=_STREAMS_ENGINE_HELP,
    ),
    sandbox_provision: Optional[str] = typer.Option(
        None, "--sandbox-provision",
        help=_STREAMS_PROVISION_HELP,
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Show INFO logs, including worker scheduling and cleanup details",
    ),
) -> None:
    """Run Terminal-Bench on runc workers sized from each task's metadata.

    The scheduler resolves all selected tasks before launch, pre-pulls their
    images, and routes every task only to a matching-size slot. Scheduling is
    unpinned by default; ``--pin-cores`` restores NUMA-local CPU sets.

    On k8s-sandbox with --sandbox-provision image (without the flag,
    AGENTSYSPERF_STREAM_PROVISION=image) the shipped image screen
    (data/tb2_screen.json) applies: the default set drops the tasks it
    failed and says which, and a --tasks entry it failed is refused with exit 2
    before any rung.
    """
    from agentsysperf import image_screen
    from agentsysperf.run_driver import RunConfig
    from agentsysperf.streams import run_task_sized_streams

    _configure_logging(verbose)
    default_set = tasks is None
    if tasks is None:
        try:
            tasks = load_default_task_text()
        except OSError as exc:
            console.print(
                f"[red]Default task file unavailable: "
                f"{DEFAULT_TASK_RESOURCE} ({exc})[/red]"
            )
            raise typer.Exit(1)

    task_names = [name.strip() for name in tasks.split(",") if name.strip()]
    if not task_names:
        console.print("[red]--tasks must include at least one task name.[/red]")
        raise typer.Exit(1)
    # Before any rung, lease or Sandbox: a Sandbox booted from a task image without
    # python3 or pip never becomes ready, and its task waits out --timeout.
    selection = _screen_tasks_or_exit(
        task_names, source=image_screen.DEFAULT_SET if default_set else image_screen.NAMED,
        image=_streams_boot_from_task_images(engine, sandbox_provision), dataset=dataset)
    task_names = list(selection.tasks)
    if rungs is not None:
        if slots is not None or total_cores is not None or pin_cores:
            console.print("[red]--rungs replaces --slots/--total-cores/--pin-cores.[/red]")
            raise typer.Exit(1)
        try:
            ladder = [int(n) for n in rungs.split(",") if n.strip()]
        except ValueError:
            ladder = []
        if not ladder or min(ladder) < 1:
            console.print(f"[red]--rungs must be positive slot counts, e.g. 1,8,16 (got {rungs!r}).[/red]")
            raise typer.Exit(1)
        import time

        # One base for the whole ladder: streams.summary keys a ladder on the
        # run id before `_n<N>`, so every rung must share it.
        base = run_id or f"task_sized_streams_{int(time.time())}"
        # An unknown or conflicting engine fails the ladder once, before the Lease.
        choice = _resolve_engine_or_exit("run-streams", engine=engine)
        from agentsysperf.launch import lease as _lease
        # One lease for the whole ladder: each rung's own run-streams call re-enters
        # held() and is a no-op, so the lease names the ladder and never lapses
        # between rungs.
        try:
          with _lease.held(base, engine=choice.name):
            failed = []
            for n in ladder:
                console.print(f"[cyan]== rung N={n}: {base}_n{n}[/cyan]")
                try:
                    run_streams(
                        # The rung selects again from what the ladder was given, and says
                        # what the screen dropped beside its own start line.
                        tasks=None if default_set else tasks,
                        slots=n, rungs=None, total_cores=None, pin_cores=False,
                        max_slots=max_slots, stream_multiple=stream_multiple, model=model,
                        replay=replay, on_divergence=on_divergence,
                        allow_unverified_fixture=allow_unverified_fixture, timeout=timeout, max_turns=max_turns,
                        launch_stagger=launch_stagger, run_id=f"{base}_n{n}", output=output,
                        dataset=dataset, ref=ref, engine=engine,
                        sandbox_provision=sandbox_provision, verbose=verbose,
                    )
                except typer.Exit as e:
                    # 2 = a refused configuration, the same for every rung: stop once.
                    if e.exit_code in (_SIGTERM_EXIT, 2):
                        raise
                    if e.exit_code:
                        failed.append(n)
                except _Terminated:  # between rungs: nothing of this ladder is running
                    console.print(f"[red]Terminated (SIGTERM) after rung {n}. Exiting {_SIGTERM_EXIT}.[/red]")
                    raise typer.Exit(_SIGTERM_EXIT)
            # A failed rung does not stop the ladder (the later rungs are still
            # measurements), but the ladder must not report success.
            if failed:
                console.print(f"[red]Ladder {base}: rung(s) {failed} failed.[/red]")
                raise typer.Exit(1)
        except _lease.Busy as busy:
            console.print(f"[red]Refused: {busy}[/red]")
            raise typer.Exit(_BUSY_EXIT)
        except _lease.Contended as exc:     # in one line, as a single run-streams says it
            console.print(f"[red]run-streams failed: {exc}[/red]")
            raise typer.Exit(1)
        console.print(f"[green]Ladder {base}: rungs {ladder} complete.[/green]")
        return
    if slots is not None and total_cores is not None:
        console.print("[red]--slots and --total-cores are mutually exclusive.[/red]")
        raise typer.Exit(1)
    if pin_cores and slots is not None:
        console.print("[red]--slots cannot be combined with --pin-cores.[/red]")
        raise typer.Exit(1)
    if pin_cores and total_cores is None:
        console.print("[red]--pin-cores requires --total-cores.[/red]")
        raise typer.Exit(1)
    requested = total_cores if slots is None else slots
    if requested is None:
        console.print("[red]Specify --slots (or deprecated --total-cores).[/red]")
        raise typer.Exit(1)
    if requested > max_slots:
        console.print(
            f"[red]Requested {requested} slots exceeds --max-slots={max_slots}.[/red]"
        )
        raise typer.Exit(1)
    if total_cores is not None and not pin_cores:
        console.print("[yellow]Warning: --total-cores is deprecated; use --slots.[/yellow]")

    # One engine yields BOTH halves: the StreamBackend (admission, preflight, cleanup)
    # and the per-task environment_factory. Chosen separately, they once disagreed:
    # capacity and preflight went through the sandbox backend while every task still
    # tried Docker and died on `No such file or directory: 'docker'`.
    import time

    # Minted here, not left to the orchestrator: the engine stamps it as every
    # task's run-group label, and the orchestrator's final sweep selects on that
    # label with the base id. Minted later, the label was empty without --run-id
    # and the sweep matched nothing. Same form the orchestrator would have used.
    run_id = run_id or f"task_sized_streams_{int(time.time())}"
    binding = _bind_engine("run-streams", engine=engine, run_id=run_id,
                           options={"sandbox_provision": sandbox_provision})
    adapter_kwargs: dict = {}
    if binding.environment_factory is not None:
        adapter_kwargs["environment_factory"] = binding.environment_factory

    cfg = RunConfig(
        benchmark="terminal-bench",
        model=model,
        max_turns=max_turns,
        timeout_s=timeout,
        run_id=run_id,
        output_dir=output,
        replay_mode="replay" if replay else "off",
        fixture=replay,
        on_divergence=on_divergence,
        allow_unverified_fixture=allow_unverified_fixture,
        dataset_name=dataset,
        dataset_ref=ref,
        adapter_kwargs=adapter_kwargs,
        engine=binding.metadata(),
        task_selection=selection.metadata(),
    )
    # Say what is about to happen: the first task's image build or pull can take
    # minutes with nothing else on the terminal. A --rungs ladder prints this
    # once per rung, which is intended.
    _print_screen_notes(selection)
    console.print(
        f"Running task-sized streams ({len(task_names)} tasks, {requested} slots, "
        f"engine={binding.engine}, mode={'replaying' if replay else 'live'})"
    )
    _hint = {
        "docker": "(tasks launch in parallel; Docker build on first run is slowest)",
        "k8s-sandbox": "(image-mode pods pull each task image on first use)",
    }.get(binding.engine)
    if _hint:
        console.print(f"  [dim]{_hint}[/dim]")
    _install_sigterm()
    from agentsysperf.launch import lease as _lease
    try:
        with _lease.held(run_id, engine=binding.engine):
            results = run_task_sized_streams(
                cfg,
                task_names,
                backend=binding.stream_backend,
                slots=None if pin_cores else requested,
                total_cores=requested if pin_cores else None,
                pin_cores=pin_cores,
                max_slots=max_slots,
                stream_multiple=stream_multiple,
                launch_stagger_s=launch_stagger,
                on_task_done=lambda item, done, total: console.print(
                    f"[dim]{done}/{total}[/dim] {item['task']} "
                    f"(slot {item['stream_id']})"
                ),
            )
    except _lease.Busy as busy:
        console.print(f"[red]Refused: {busy}[/red]")
        raise typer.Exit(_BUSY_EXIT)
    except _Terminated:
        console.print(f"[red]Terminated (SIGTERM); workers stopped and the run's "
                      f"Sandboxes swept. Exiting {_SIGTERM_EXIT}.[/red]")
        raise typer.Exit(_SIGTERM_EXIT)
    except Exception as exc:
        console.print(f"run-streams failed: {_failure_text(exc)}", style="red", markup=False)
        raise typer.Exit(1)

    passed = sum(result["passed"] for result in results)
    execution_failures = [
        result
        for result in results
        if result.get("error") or result.get("execution_failures", 0)
    ]
    oracle_failures = [
        result
        for result in results
        if result["passed"] < result["total"]
        and not result.get("error")
        and not result.get("execution_failures", 0)
    ]
    style = "red" if execution_failures else ("yellow" if oracle_failures else "green")
    console.print(
        f"[{style}]{len(results)} task runs complete: "
        f"{passed}/{len(results)} passed.[/{style}]"
    )
    for result in execution_failures:
        detail = result.get("error") or (
            f"{result.get('execution_failures', 0)} task execution failure(s); "
            f"{result['passed']}/{result['total']} passed"
        )
        console.print(f"[red]{result['task']}: {detail}[/red]")
    for result in oracle_failures:
        outcome = "oracle checks" if result.get("oracle_failures", 0) else "scoring"
        console.print(
            f"[yellow]{result['task']}: "
            f"{result['passed']}/{result['total']} {outcome} passed "
            "(recorded; non-fatal for stream execution)[/yellow]"
        )
    invalid = [r for r in results if r.get("invalid_reasons")]
    if invalid:
        console.print(f"[red]{len(invalid)} task run(s) are INVALID (stored, marked "
                      f"invalid):[/red]")
        for result in invalid:
            console.print(f"  - {result['task']}: {'; '.join(result['invalid_reasons'])}",
                          style="red", markup=False)
    # 1, not run's 2: a --rungs ladder reads 2 as a refused configuration and stops.
    if execution_failures or invalid:
        raise typer.Exit(1)


def _pick_report_generator(fmt: str, name: Optional[str] = None):
    """The report generator for ``fmt``: core markdown, or a discovered plugin.

    Vendor-branded generators are plugins, so the core never decides which
    vendor's deck a run gets. Raises ValueError naming what is installed.
    """
    if fmt == "md" and name in (None, "markdown"):
        from agentsysperf.reporting import MarkdownReportGenerator
        return MarkdownReportGenerator()
    gens = discover_report_generators()
    if name is not None:
        gen = gens.get(name)
        if gen is None:
            raise ValueError(f"report generator {name!r} is not installed "
                             f"(installed: {', '.join(sorted(gens)) or 'none'})")
        if fmt not in set(getattr(gen, "output_formats", ()) or ()):
            raise ValueError(f"{name!r} does not produce {fmt!r} "
                             f"(it produces: {sorted(getattr(gen, 'output_formats', ()))})")
        return gen
    able = sorted(n for n, g in gens.items()
                  if fmt in set(getattr(g, "output_formats", ()) or ()))
    if not able:
        hint = (" The Intel-branded PowerPoint deck is in the Intel plugin: "
                "pip install -e plugins/intel (it needs matplotlib, seaborn and "
                "python-pptx). --format md needs no plugin." if fmt == "pptx" else "")
        raise ValueError(f"no installed report generator produces {fmt!r}.{hint}")
    if len(able) > 1:
        raise ValueError(f"several report generators produce {fmt!r} ({', '.join(able)}); "
                         f"choose one with --generator")
    return gens[able[0]]


@app.command("report")
def report(
    run_id: str = typer.Argument(..., help="Run id to report on"),
    format: str = typer.Option("md", "--format",
                               help="Report format: md (core) or any format an installed "
                                    "report-generator plugin provides (e.g. pptx via "
                                    "plugins/intel)"),
    out: Optional[Path] = typer.Option(None, "--out", help="Output path (default: <run_id>.<ext>)"),
    generator: Optional[str] = typer.Option(
        None, "--generator",
        help="Report-generator plugin to use when several provide --format "
             "(`agentsysperf list` shows them)"),
) -> None:
    """Generate a report for a run from the canonical store.

    Examples:
        agentsysperf report dashboard_demo --format md
        agentsysperf report dashboard_demo --format pptx --out /tmp/report.pptx   # needs a pptx plugin
    """
    store = _open_store()
    if store.get_run(run_id) is None:
        console.print(f"[red]No run {run_id!r} in the store.[/red]")
        raise typer.Exit(1)

    try:
        gen = _pick_report_generator(format, generator)
    except ValueError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(2)

    ext = format
    output_path = out or Path(f"{run_id}.{ext}")
    try:
        written = gen.generate_report(run_id=run_id, store=store, output_path=output_path)
    except Exception as e:
        console.print(f"[red]Report generation failed: {e}[/red]")
        raise typer.Exit(1)
    console.print(f"[green]Wrote {written}[/green]")


@app.command("preflight")
def preflight(
    fix: bool = typer.Option(
        False,
        "--fix",
        help="Apply the suggested fixes (prompts for confirmation; needs sudo).",
    ),
    yes: bool = typer.Option(
        False, "--yes", "-y", help="With --fix, skip the confirmation prompt."
    ),
    require_perfspect: bool = typer.Option(
        False, "--require-perfspect", help="Treat a missing PerfSpect as a failure."
    ),
    json_out: bool = typer.Option(
        False, "--json",
        help="Emit the report as JSON: stdout holds that one document, and hints go to "
             "stderr. Not with --fix.",
    ),
) -> None:
    """Check whether this host is configured for accurate measurement.

    Check-only by default: it reports what is misconfigured and prints the
    command that would fix it, without changing anything. Settings like the
    CPU governor and kernel.perf_event_paranoid materially change measured
    numbers, so this is worth running before any benchmark you intend to cite.

    Examples:
        agentsysperf preflight
        agentsysperf preflight --fix
    """
    from agentsysperf.preflight.system_check import SystemCheck

    # --json is for a program reading stdout; --fix prompts, echoes each command and
    # prints the re-check, none of which is JSON.
    if json_out and fix:
        Console(stderr=True).print(
            "[red]--json and --fix cannot be combined: the fix prompts and prints a "
            "transcript. Run `preflight --fix`, then `preflight --json`.[/red]")
        raise typer.Exit(2)

    report = SystemCheck(require_perfspect=require_perfspect).run()

    if json_out:
        console.print_json(
            json.dumps(
                {
                    "ready": report.ready,
                    "platform": report.platform_info,
                    "checks": [
                        {
                            "name": c.name,
                            "category": c.category,
                            "status": c.status.value,
                            "current": c.current_value,
                            "expected": c.expected_value,
                            "fix_command": c.fix_command,
                            "notes": c.notes,
                        }
                        for c in report.checks
                    ],
                }
            )
        )
    else:
        console.print(report.summary())

    fixable = [c for c in report.checks if not c.passed and c.fix_command]

    if not fix:
        if fixable:
            # stderr under --json: stdout must stay one JSON document. Each check's
            # fix_command is in that document already.
            (Console(stderr=True) if json_out else console).print(
                f"\n[yellow]{len(fixable)} issue(s) have a known fix. "
                f"Re-run with --fix to apply them.[/yellow]"
            )
        raise typer.Exit(0 if report.ready else 1)

    if not fixable:
        console.print("\n[green]Nothing to fix.[/green]")
        raise typer.Exit(0 if report.ready else 1)

    # Applying changes is explicit and visible: every command is echoed before
    # it runs, so what touched the machine is auditable from the transcript.
    console.print("\n[bold]The following commands will be run:[/bold]")
    for c in fixable:
        console.print(f"  [cyan]{c.fix_command}[/cyan]   [dim]# {c.name}[/dim]")

    if not yes and not typer.confirm("\nApply these changes?", default=False):
        console.print("[yellow]Aborted; nothing was changed.[/yellow]")
        raise typer.Exit(1)

    import shlex
    import subprocess

    # shell=False by default: these run under sudo, and one fix_command
    # interpolates a runtime value (platform.release() into the
    # linux-headers-* package name), so a shell would make that an injection
    # vector. Only the two commands that genuinely need shell metacharacters —
    # a pipeline and a command substitution — declare fix_needs_shell.
    failed = 0
    for c in fixable:
        console.print(f"\n[bold]$ {c.fix_command}[/bold]")
        if c.fix_needs_shell:
            # fix_needs_shell commands are static literals in
            # system_check.py (one pipeline, one command substitution) that
            # interpolate nothing; test_fix_commands.py enforces both that
            # invariant and that the one interpolating command stays argv-only.
            result = subprocess.run(c.fix_command, shell=True)  # nosec B602
        else:
            result = subprocess.run(shlex.split(c.fix_command))
        if result.returncode != 0:
            failed += 1
            console.print(
                f"[red]failed (exit {result.returncode}): {c.name}[/red]"
            )

    # Re-check rather than assuming the fixes took effect.
    console.print("\n[bold]Re-checking...[/bold]")
    after = SystemCheck(require_perfspect=require_perfspect).run()
    console.print(after.summary())
    if failed:
        console.print(f"[red]{failed} fix command(s) failed.[/red]")
    raise typer.Exit(0 if after.ready else 1)


_LLM_MODES = ("replay", "off", "record")
_BASES = ("physical_cores", "logical_cpus")
_NUMA_POLICIES = ("unpinned", "socket_pinned", "interleaved")


def _choice(value: str, allowed: tuple, flag: str) -> str:
    """Validate a string option against its allowed set, or exit with the set."""
    if value not in allowed:
        console.print(
            f"[red]{flag}={value!r} is not one of: {', '.join(allowed)}[/red]"
        )
        raise typer.Exit(2)
    return value


@sweep_app.command("run")
def sweep_run(
    densities: List[float] = typer.Option(
        [0.25, 0.5, 1.0, 1.5, 2.0, 3.0], "--density", "-d",
        help="Density operating point(s); concurrency = round(density x basis). Repeatable.",
    ),
    replicates: int = typer.Option(1, help="Repeats per density point"),
    attempts: Optional[int] = typer.Option(
        None, "--attempts", min=1, show_default="sized per cell",
        help="Harbor -k: passes through the task set in every cell. Unset, each cell "
             "gets max(1, ceil(waves x concurrency / tasks)); a number is used for "
             "every cell and is refused if a cell's concurrency exceeds tasks x attempts.",
    ),
    waves: float = typer.Option(
        2.0, "--waves",
        help="With --attempts unset: rounds of trials per concurrency slot in a cell "
             "(a finite number > 0). A cell never runs more agents at once than it has "
             "trials.",
    ),
    tasks: Optional[List[str]] = typer.Option(
        None, "--task",
        help="Task id(s). Repeatable. Default: the 10 curated TB2 tasks "
             "(see DEFAULT_TB2_TASKS in src/agentsysperf/sweep/spec.py).",
    ),
    fixture: Optional[Path] = typer.Option(
        None, help="Recorded replay fixture (required for --llm-mode replay)",
    ),
    dataset_path: Optional[Path] = typer.Option(
        None, "--dataset-path",
        help="Load tasks from this local dir (one real directory per task) instead of "
             "the Harbor registry. Required on hosts without egress to "
             "raw.githubusercontent.com, and on hosts that reach it only through an "
             "HTTP proxy: harbor runs with NO_PROXY=* so its model calls reach the "
             "replay proxy",
    ),
    llm_mode: str = typer.Option("replay", "--llm-mode", help="replay | off | record"),
    command_wait: str = typer.Option(
        "fixed", "--command-wait",
        help="Terminus-2 command wait: fixed (stock: sleep the model's duration) | "
             "completion (wait for each shell command to finish; use for "
             "cross-CPU comparisons). Record and replay must match."),
    on_divergence: str = typer.Option(
        "abort", "--on-divergence",
        help="Replay: abort (fail a trial whose command output differs from the "
             "recording) | flag (keep going, mark the cell invalid)"),
    allow_unverified_fixture: bool = typer.Option(
        False, "--allow-unverified-fixture",
        help="Replay a legacy fixture with no observation fingerprints "
             "(cells are marked unverified/invalid)"),
    basis: str = typer.Option(
        "physical_cores", "--basis", help="Density basis: physical_cores | logical_cpus",
    ),
    numa: str = typer.Option(
        "unpinned", "--numa", help="NUMA policy: unpinned | socket_pinned | interleaved",
    ),
    agent_timeout_multiplier: float = typer.Option(
        2.0, "--agent-timeout-multiplier", help="Scale each task's agent timeout",
    ),
    # No literal default: the spec resolves it under gettempdir() when the sweep runs.
    # A default computed here would print this host's TMPDIR into --help and docs/CLI.md.
    output_dir: Optional[Path] = typer.Option(
        None, "--output-dir", show_default="$TMPDIR/agentsysperf_sweep",
        help="Per-cell artifact dir (/tmp when TMPDIR is unset)",
    ),
    force_build: bool = typer.Option(
        False, "--force-build",
        help="Build every trial's image from the task's Dockerfile inside the cell "
             "(Harbor --force-build) instead of running the task's prebuilt image. "
             "Each task is built once before the first cell, and a task that does "
             "not build refuses the sweep. Default: prebuilt images, pulled before "
             "the first cell when missing.",
    ),
    emon: bool = typer.Option(
        False, "--emon",
        help="Collect EMON EDP per cell. A plugin hook: it needs the separate, "
             "Intel-only agentsysperf-emon plugin and is refused when that is not "
             "installed.",
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run",
        help="Produce SYNTHETIC modeled cells instead of running Harbor. Exercises "
             "the pipeline offline; the points are NOT measurements and are stored "
             "with data_source=synthetic so the dashboard badges them.",
    ),
    sweep_id: Optional[str] = typer.Option(None, help="Sweep id (default: sweep_<epoch>_<8 hex>)"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation prompt"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show INFO logs"),
) -> None:
    """Run a concurrency-scaling sweep and persist it for the dashboard.

    Finds the saturation knee — how many agents per vCPU the box sustains before
    throughput floors — and classifies the bottleneck. Density normalizes the
    x-axis, so a knee found here is comparable to one found on a smaller box.

    A real sweep drives Harbor over containerized tasks at rising concurrency
    and takes hours; `--dry-run` exercises the same pipeline in seconds with
    modeled points that are explicitly labelled synthetic. Every `harbor run` it
    launches has HARBOR_TELEMETRY=0 unless you exported the variable yourself.

    A cell's concurrency is Harbor's -n, a ceiling: Harbor never runs more
    agents at once than the cell has trials (attempts x tasks). With --attempts
    unset, each cell gets enough attempts for --waves rounds of trials per
    concurrency slot; the plan shows each cell's attempts and trials, and every
    stored point records them.

    Tasks run their prebuilt images, made local (pulled if missing) after the
    confirmation and before the first cell, so no cell times an image build;
    a task without one refuses the sweep. --force-build builds each trial's
    image from its Dockerfile inside the cell instead, after building every
    task once first. --dry-run prepares no images.

    Replay is deterministic but strict: the fixture must be recorded with the
    SAME agent you replay, and only tasks present in it will hit.

    Examples:
        agentsysperf sweep run --dry-run
        agentsysperf sweep run --fixture path/to/fixture.jsonl -d 0.5 -d 1.0 -d 2.0
    """
    _configure_logging(verbose)
    from rich.markup import escape

    from agentsysperf.sweep import DEFAULT_TB2_TASKS, HarborSweep, SweepRefused, SweepSpec

    llm_mode = _choice(llm_mode, _LLM_MODES, "--llm-mode")
    basis = _choice(basis, _BASES, "--basis")
    numa = _choice(numa, _NUMA_POLICIES, "--numa")
    if not (math.isfinite(waves) and waves > 0):
        console.print(f"[red]--waves must be a finite number > 0, not {waves:g}[/red]")
        raise typer.Exit(2)

    # A dry run never contacts an LLM, so it must not carry a replay fixture
    # into the spec — mirrors examples/run_scaling_sweep_tb2.py.
    effective_llm_mode = "off" if dry_run else llm_mode
    spec = SweepSpec(
        densities=densities,
        replicates=replicates,
        attempts=attempts,
        waves=waves,
        tasks=list(tasks) if tasks else list(DEFAULT_TB2_TASKS),
        vcpu_basis_kind=basis,
        llm_mode=effective_llm_mode,
        fixture=None if effective_llm_mode == "off" else fixture,
        dataset_path=dataset_path,
        agent_timeout_multiplier=agent_timeout_multiplier,
        numa_policy=numa,
        emon=emon,
        force_build=force_build,
        **({} if output_dir is None else {"output_dir": output_dir}),
        command_wait=command_wait,
        on_divergence=on_divergence,
        allow_unverified_fixture=allow_unverified_fixture,
    )

    # Fail before doing any work, with the remedy, rather than partway through.
    if effective_llm_mode == "replay":
        if spec.fixture is None:
            console.print(
                "[red]--llm-mode replay requires --fixture[/red]\n"
                "Record one with the same agent you intend to replay, or use "
                "--llm-mode off, or --dry-run for a synthetic pipeline check."
            )
            raise typer.Exit(2)
        # HarborSweep.run() validates the fixture's contents, but only after the
        # confirmation prompt. Catch a missing file here so a typo'd path does
        # not first ask the user to approve hours of work.
        if not spec.fixture.exists():
            console.print(f"[red]--fixture {spec.fixture} does not exist[/red]")
            raise typer.Exit(2)

    # --emon is a plugin hook: the collector lives in the separate, Intel-only
    # agentsysperf-emon plugin, which registers the 'emon' measurement. Without
    # it the hook has nothing to run, so refuse here rather than spend hours on
    # a sweep whose cells then carry no EDP. A dry run never enters the cell
    # runner, so it is only told below that --emon collects nothing.
    if emon and not dry_run and "emon" not in discover_measurements():
        console.print(
            "[red]--emon requires the agentsysperf-emon plugin, which is not "
            "installed.[/red]\n"
            "  It registers the 'emon' measurement (agentsysperf measurements list). "
            "Install it, or drop --emon."
        )
        raise typer.Exit(2)

    # HarborSweep resolves vcpu_basis from the platform in __init__, so build it
    # before quoting concurrency numbers back to the user.
    sweep = HarborSweep(spec)
    cells = spec.cells()
    # Harbor never runs more agents at once than a cell has trials: refuse a cell
    # that would store a concurrency it cannot reach, before the prompt.
    try:
        spec.check_cells_fill()
    except SweepRefused as e:
        console.print(f"[red]{escape(str(e))}[/red]")
        raise typer.Exit(2)

    table = Table(title=f"Sweep plan ({len(cells)} cells; attempts and trials per cell)")
    table.add_column("density", justify="right")
    table.add_column("concurrency", justify="right")
    table.add_column("attempts", justify="right")
    table.add_column("trials", justify="right")
    table.add_column("replicates", justify="right")
    for d in spec.densities:
        c = spec.concurrency_for(d)
        table.add_row(f"{d:g}", str(c), str(spec.attempts_for(c)),
                      str(spec.trials_for(c)), str(replicates))
    console.print(table)
    console.print(
        f"[dim]basis={spec.vcpu_basis} {spec.vcpu_basis_kind} · "
        f"tasks={len(spec.tasks)} · "
        f"attempts={attempts if attempts is not None else f'per cell (waves={waves:g})'} · "
        f"numa={numa} · llm_mode={effective_llm_mode}[/dim]"
    )

    if dry_run:
        console.print(
            "[yellow]--dry-run: cells are SYNTHETIC modeled points, not "
            "measurements.[/yellow] Stored with data_source=synthetic; the "
            "dashboard badges them. Do not cite them as results."
        )
        if emon:
            # A dry run never enters the cell runner, which is the only place
            # EMON is started — so --emon would collect nothing at all. Say so
            # rather than let the user wait for hardware data that cannot come.
            console.print(
                "[yellow]--emon is ignored under --dry-run[/yellow] (no cell is "
                "actually executed, so there is nothing to profile). Drop "
                "--dry-run for EMON collection."
            )
    else:
        trials = sum(spec.trials_for(c) for _, c, _ in cells)
        console.print(
            f"[yellow]Real sweep: {len(cells)} cell(s), {trials} agent trials under "
            f"Harbor (each cell: its attempts x {len(spec.tasks)} tasks).[/yellow] "
            "This typically runs for hours and needs Harbor plus a container runtime."
        )
        console.print(
            "Images: built from each task's Dockerfile in every trial (--force-build); "
            "each task is built once first." if force_build else
            "Images: each task's prebuilt image, pulled first where it is not local.",
            markup=False,
        )
        if not yes and not typer.confirm("Proceed?", default=False):
            console.print("Aborted.")
            raise typer.Exit(1)

    try:
        resolved_id = sweep.run(sweep_id=sweep_id, dry_run=dry_run)
    except SweepRefused as e:
        # Escaped: a refusal can quote build output, whose "[internal]" and
        # "[stage-0 2/3]" would otherwise be read as markup and dropped.
        console.print(f"[red]{escape(str(e))}[/red]")
        raise typer.Exit(2)
    except (ValueError, FileNotFoundError) as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)

    console.print(
        f"\nSweep complete: [bold]{resolved_id}[/bold]"
        f"{' [yellow](synthetic)[/yellow]' if dry_run else ''}"
    )
    console.print(f"[dim]Store: {sweep.store.describe()}[/dim]")
    hint = _dashboard_command()
    console.print("View: the Concurrency Sweep page of the demo app"
                  + (f" ({hint})." if hint else "."), markup=False)


@sweep_app.command("import")
def sweep_import(
    results_dir: Path = typer.Argument(..., help="Dir holding n*_r*/point.json cells"),
    sweep_id: Optional[str] = typer.Option(None, help="Sweep id (default: derived from dir + timestamp)"),
    benchmark: Optional[str] = typer.Option(
        None, help="Override the benchmark slug; default: read from provenance.txt"),
    include_failed: bool = typer.Option(
        False, "--include-failed",
        help="Import cells whose cell_status != ok (their throughput denominator is wrong)",
    ),
    group_id: Optional[str] = typer.Option(
        None, "--group-id",
        help="Join this sweep to a multi-node experiment (sweep_groups). The node's "
             "hardware/config provenance is probed from the node itself; a sweep "
             "spanning two nodes, or an unreachable node, is refused."),
    group_label: str = typer.Option("", "--group-label", help="Human name for the group"),
    scenario: str = typer.Option("", "--scenario",
                                 help="s1_density | s2_oversubscription | s3_pipeline"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show INFO logs"),
) -> None:
    """Import a shell-runner sweep into the store so the dashboard can read it.

    `harness/scripts/run_density_test_cwf.sh` writes one `point.json` per density
    cell; the dashboard reads the `sweeps`/`sweep_points` tables. This bridges
    them, preserving the agent name, the cpuset, and the density basis.

    The density basis is the CPUSET size, not the machine's core count — a
    16-core pinned run at 16 agents is density 1.0, not 0.056. `vcpu_basis_kind`
    is recorded as `cpuset_cores` so the two definitions are never confused.

    Example (the directory is the shell runner's *output*, produced by the run —
    `harness/results/` ships no data and is not in the repository):
        OUTDIR=harness/results/density_cwf_16core harness/scripts/run_density_test_cwf.sh
        agentsysperf sweep import harness/results/density_cwf_16core
    """
    _configure_logging(verbose)
    from agentsysperf.sweep.import_points import import_sweep

    try:
        summary = import_sweep(
            results_dir, sweep_id=sweep_id, benchmark=benchmark,
            include_failed=include_failed,
            group_id=group_id, group_label=group_label, scenario=scenario,
        )
    except (FileNotFoundError, ValueError) as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)

    console.print(
        f"Imported [bold]{summary['imported']}[/bold] cell(s) into sweep "
        f"[bold]{summary['sweep_id']}[/bold] "
        f"(agent={summary['agent']}, basis={summary['vcpu_basis']} cpuset cores)"
    )
    for s in summary["skipped"]:
        console.print(f"  [yellow]skipped {s['cell']}: {s['reason']}[/yellow]")
    if summary.get("group_id"):
        console.print(
            f"Joined group [bold]{summary['group_id']}[/bold] as node "
            f"[bold]{summary['group_node']}[/bold] "
            f"(aggregate: scripts/multinode_aggregate.py --group {summary['group_id']})"
        )
    console.print("View: Scaling → Concurrency Sweep in demo_app.")


def main() -> None:
    """The console script.

    A run stopped by SIGTERM has cleaned up by the time it exits 143, but its in-flight
    task may still be running in the run's worker thread (waiting on a sandbox pod, say),
    and the interpreter joins that thread before it exits. Measured in a Job: the driver
    printed its cleanup at once and then lived until the kubelet's SIGKILL 120 s later, and
    its Sandbox, which the pod owns, went only then. So after a 143 it runs the atexit
    handlers (samplers stop there) and leaves without the join.
    """
    try:
        app()
    except SystemExit as e:
        if e.code == _SIGTERM_EXIT:
            import atexit
            import os
            import sys

            atexit._run_exitfuncs()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(_SIGTERM_EXIT)
        raise


if __name__ == "__main__":
    main()
