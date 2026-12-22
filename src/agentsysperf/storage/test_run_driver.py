#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""`agentsysperf run` via the synthetic_cpu benchmark (no LLM,
no network, no key) — exercises the full run->persist->read loop end to end.

Run: pytest src/agentsysperf/storage/test_run_driver.py -q
"""
from __future__ import annotations

import pytest
from typer.testing import CliRunner

from agentsysperf.cli import app
from agentsysperf.run_driver import RunConfig, _run_metadata, run_benchmark
from agentsysperf.protocols import TaskResult, TaskSpec

runner = CliRunner()


def test_run_synthetic_persists_to_store(store):
    cfg = RunConfig(benchmark="synthetic_cpu", num_tasks=3, run_id="synth_test")
    summary = run_benchmark(cfg, store=store, stamp=123)
    assert summary.run_id == "synth_test"
    assert summary.total == 3
    # tasks actually RAN (not swallowed by error isolation) — guards the
    # run_context-kwarg-mismatch regression.
    assert summary.passed == 3, "synthetic tasks did not pass (run_task signature mismatch?)"
    # run + tasks + measurements all landed via persist_run
    assert store.get_run("synth_test") is not None
    assert len(store.query_tasks("synth_test")) == 3
    assert len(store.query_measurements("synth_test")) > 0
    # provenance captured (hardware_sku from detect, owner from $USER)
    run = store.get_run("synth_test")
    assert run["benchmark_id"] == "synthetic-cpu"
    assert run["status"] == "complete"


def test_progress_prints_a_header_and_one_line_per_task(store, capsys):
    """`agentsysperf run` sets progress; the header and the [i/n] lines are
    what a user watching a Docker build sees instead of silence."""
    cfg = RunConfig(benchmark="synthetic_cpu", num_tasks=2, run_id="prog", progress=True)
    run_benchmark(cfg, store=store, stamp=1)
    out = capsys.readouterr().out
    assert "Running synthetic_cpu (2 tasks, mode=live)" in out
    assert "[1/2]" in out and "[2/2]" in out
    assert out.count(" PASS (") == 2
    # Synthetic runs call no model, so no endpoint or model is claimed.
    assert "LLM endpoint" not in out and "Model:" not in out


def test_library_and_worker_runs_stay_silent(store, capsys):
    """A run-streams worker copies a base cfg built without progress (the
    default), so hundreds of slots never interleave progress text."""
    cfg = RunConfig(benchmark="synthetic_cpu", num_tasks=2, run_id="quiet")
    assert cfg.progress is False
    run_benchmark(cfg, store=store, stamp=1)
    out = capsys.readouterr().out
    assert "Running synthetic_cpu" not in out and "[1/2]" not in out


def test_run_id_is_deterministic_with_stamp(store, monkeypatch):
    monkeypatch.delenv("JOB_COMPLETION_INDEX", raising=False)
    cfg = RunConfig(benchmark="synthetic_cpu", num_tasks=1)  # no explicit run_id
    s = run_benchmark(cfg, store=store, stamp=999)
    assert s.run_id == "synthetic_cpu_999"


def test_indexed_job_pods_mint_distinct_run_ids(monkeypatch):
    """Fan-out pods start in the same second; the completion index keeps their
    auto-minted ids apart, so a shared store does not refuse all but the first."""
    from agentsysperf.run_driver import _resolve_run_id

    cfg = RunConfig(benchmark="synthetic_cpu")
    ids = set()
    for shard in ("0", "1"):
        monkeypatch.setenv("JOB_COMPLETION_INDEX", shard)
        ids.add(_resolve_run_id(cfg, 999))
    assert ids == {"synthetic_cpu_999_shard0", "synthetic_cpu_999_shard1"}
    # an explicit --run-id is the caller's to own, index or not
    assert _resolve_run_id(RunConfig(benchmark="synthetic_cpu", run_id="mine"), 999) == "mine"


def test_run_persists_adapter_elapsed_s(store, monkeypatch):
    class Adapter:
        def run_task(self, task, *, agent_invoker):
            return TaskResult(
                task_id=task.id,
                passed=True,
                reward=1.0,
                extra={"measured_s": 4.0, "elapsed_s": 2.5},
            )

        def teardown(self):
            return None

    monkeypatch.setattr(
        "agentsysperf.run_driver._build_adapter_and_tasks",
        lambda _cfg: (Adapter(), [TaskSpec(id="task", instruction="")]),
    )
    monkeypatch.setattr("agentsysperf.run_driver._build_invoker",
                        lambda _cfg: (object(), "noop", "driver"))

    run_benchmark(RunConfig(benchmark="synthetic_cpu", run_id="elapsed"), store=store, stamp=1)

    row = store._get_connection().execute(
        "SELECT duration_s, elapsed_s FROM task_results WHERE run_id='elapsed'"
    ).fetchone()
    assert (row["duration_s"], row["elapsed_s"]) == (4.0, 2.5)


def test_run_persists_agent_effort_counters(store, monkeypatch):
    """num_turns AND num_commands must reach the store.

    num_commands was dropped when building the task_results row, so the column
    was NULL for every run ever stored — which reads as "the agent ran no
    commands" rather than "nobody recorded it". The counts were only recoverable
    by counting ``*/turn_*_cmd`` spans.
    """
    class Adapter:
        def run_task(self, task, *, agent_invoker):
            return TaskResult(
                task_id=task.id,
                passed=True,
                reward=1.0,
                extra={"num_turns": 17, "num_commands": 12},
            )

        def teardown(self):
            return None

    monkeypatch.setattr(
        "agentsysperf.run_driver._build_adapter_and_tasks",
        lambda _cfg: (Adapter(), [TaskSpec(id="task", instruction="")]),
    )
    monkeypatch.setattr("agentsysperf.run_driver._build_invoker",
                        lambda _cfg: (object(), "noop", "driver"))

    run_benchmark(RunConfig(benchmark="synthetic_cpu", run_id="effort"), store=store, stamp=1)

    (row,) = store.query_tasks("effort")
    assert (row["num_turns"], row["num_commands"]) == (17, 12)


def test_run_summary_separates_execution_and_oracle_failures(store, monkeypatch):
    class Adapter:
        def __init__(self):
            self.results = iter(
                [
                    TaskResult(
                        task_id="oracle",
                        passed=False,
                        extra={"oracle_run": True},
                    ),
                    TaskResult(task_id="execution", passed=False, error="agent failed"),
                ]
            )

        def run_task(self, task, *, agent_invoker):
            return next(self.results)

        def teardown(self):
            return None

    monkeypatch.setattr(
        "agentsysperf.run_driver._build_adapter_and_tasks",
        lambda _cfg: (
            Adapter(),
            [
                TaskSpec(id="oracle", instruction=""),
                TaskSpec(id="execution", instruction=""),
            ],
        ),
    )
    monkeypatch.setattr("agentsysperf.run_driver._build_invoker",
                        lambda _cfg: (object(), "noop", "driver"))

    summary = run_benchmark(
        RunConfig(benchmark="synthetic_cpu", run_id="failure-kinds"),
        store=store,
        stamp=1,
    )

    assert summary.passed == 0
    assert summary.execution_failures == 1
    assert summary.oracle_failures == 1
    metadata = store.get_run("failure-kinds")["metadata"]
    assert metadata["execution_failures"] == 1
    assert metadata["oracle_failures"] == 1


def test_a_verdict_nobody_reached_is_unscored_not_a_zero(store, monkeypatch):
    """An oracle that ran without a verdict, or an adapter that says so, must not store the self-report."""
    results = {
        "no_verdict": TaskResult(task_id="no_verdict", passed=False, reward=0.0,
                                 extra={"oracle_run": False, "oracle_reward_source": "harbor_verifier_download_failed"}),
        "self_flagged": TaskResult(task_id="self_flagged", passed=False, reward=0.0, extra={"unscored": True}),
        "self_reported_pass": TaskResult(task_id="self_reported_pass", passed=True, reward=1.0,
                                         extra={"oracle_run": False, "oracle_reward_source": "harbor_verifier_download_failed"}),
        "scored_zero": TaskResult(task_id="scored_zero", passed=False, reward=0.0, extra={"oracle_run": True}),
        "no_oracle_concept": TaskResult(task_id="no_oracle_concept", passed=True, reward=1.0),
    }

    class Adapter:
        def run_task(self, task, *, agent_invoker):
            return results[task.id]

        def teardown(self):
            return None

    monkeypatch.setattr(
        "agentsysperf.run_driver._build_adapter_and_tasks",
        lambda _cfg: (Adapter(), [TaskSpec(id=k, instruction="") for k in results]),
    )
    monkeypatch.setattr("agentsysperf.run_driver._build_invoker",
                        lambda _cfg: (object(), "noop", "driver"))
    summary = run_benchmark(RunConfig(benchmark="synthetic_cpu", run_id="unscored"), store=store, stamp=1)
    rows = {r["task_id"]: (r["status"], r["reward"], bool(r["passed"])) for r in store._get_connection().execute(
        "SELECT task_id, status, reward, passed FROM task_results WHERE run_id='unscored'")}
    assert rows == {"no_verdict": ("unscored", None, False), "self_flagged": ("unscored", None, False),
                    "self_reported_pass": ("unscored", None, False),
                    "scored_zero": ("scored", 0.0, False), "no_oracle_concept": ("scored", 1.0, True)}
    # The agent's own "passed" on an unscored task is not a pass either.
    assert summary.passed == 1


def test_num_tasks_limits(store):
    s2 = run_benchmark(RunConfig(benchmark="synthetic_cpu", num_tasks=2, run_id="a"),
                       store=store, stamp=1)
    assert s2.total == 2


def test_run_metadata_records_stream_admission_mode():
    cfg = RunConfig(
        benchmark="terminal-bench",
        stream_metadata={
            "mode": "unpinned",
            "requested_slots": 4,
            "intentional_oversubscription": True,
        },
    )
    metadata = _run_metadata(cfg, 1)
    assert metadata["stream_scheduling"]["mode"] == "unpinned"
    assert metadata["stream_scheduling"]["requested_slots"] == 4
    assert metadata["numa_policy"] == "unpinned"


def test_run_metadata_leaves_numa_policy_empty_for_ordinary_runs():
    metadata = _run_metadata(RunConfig(benchmark="synthetic_cpu"), 1)
    assert metadata["numa_policy"] is None


def test_run_metadata_records_actual_cpuset():
    from agentsysperf.streams.resources import ResourceBudget

    cfg = RunConfig(
        benchmark="terminal-bench",
        adapter_kwargs={"resource_budget": ResourceBudget((4, 5))},
    )
    metadata = _run_metadata(cfg, 1)
    assert metadata["numa_policy"] == "cpuset:4-5"


def test_cli_run_synthetic(monkeypatch, store):
    monkeypatch.setenv("AGENTSYSPERF_STORE_DSN", store.dsn)
    monkeypatch.delenv("AGENTSYSPERF_STORE_URL", raising=False)
    res = runner.invoke(app, ["run", "--benchmark", "synthetic_cpu",
                              "--num-tasks", "2", "--run-id", "cli_synth"])
    assert res.exit_code == 0, res.output
    assert "cli_synth" in res.output and "passed" in res.output
    # readable back via db show
    res2 = runner.invoke(app, ["db", "show", "cli_synth"])
    assert res2.exit_code == 0 and "synthetic" in res2.output


def test_cli_run_then_report(tmp_path, monkeypatch, store):
    monkeypatch.setenv("AGENTSYSPERF_STORE_DSN", store.dsn)
    monkeypatch.delenv("AGENTSYSPERF_STORE_URL", raising=False)
    runner.invoke(app, ["run", "-b", "synthetic_cpu", "-n", "2", "--run-id", "r2r"])
    out = tmp_path / "r2r.md"
    res = runner.invoke(app, ["report", "r2r", "--format", "md", "--out", str(out)])
    assert res.exit_code == 0, res.output
    assert out.exists() and "AgentSysPerf Report" in out.read_text()


def test_record_replay_mutually_exclusive(monkeypatch, store):
    monkeypatch.setenv("AGENTSYSPERF_STORE_DSN", store.dsn)
    res = runner.invoke(app, ["run", "-b", "synthetic_cpu",
                              "--record", "a.jsonl", "--replay", "b.jsonl"])
    assert res.exit_code == 1
    assert "mutually exclusive" in res.output


def test_a_foreign_run_id_is_refused_before_any_task_runs(store, monkeypatch):
    """The store refuses another host's run id only when it persists, after every
    task has run. A driver pod's hostname is new on every Job, so re-running one
    run id spent the whole run and then stored nothing."""
    import pytest

    from agentsysperf.storage.errors import StoreError

    store.store_run_metadata(run_id="rerun", metadata={"start_time": 1, "host_id": "ft8-abc12"})
    monkeypatch.setattr("socket.gethostname", lambda: "ft8-xyz98")
    monkeypatch.delenv("AGENTSYSPERF_HOST_ID", raising=False)

    def _no_work(_cfg):
        raise AssertionError("tasks were built before the run id was checked")

    monkeypatch.setattr("agentsysperf.run_driver._build_adapter_and_tasks", _no_work)
    with pytest.raises(StoreError, match="AGENTSYSPERF_HOST_ID=ft8-abc12"):
        run_benchmark(RunConfig(benchmark="synthetic_cpu", run_id="rerun"), store=store, stamp=1)


def test_a_refused_measurement_persist_commits_no_task_results(store, monkeypatch):
    """RunContext's persist (measurements, spans, provisions) and the driver's
    (task results, verdicts) are separate transactions. When the store refused the
    first -- a drifted column, 2026-10-08 -- the second still committed: 50 runs with
    no spans or measurements that read as complete, and an exit code of 0."""
    import pytest

    from agentsysperf.storage.errors import StoreError

    real = store.persist_run

    def refuse_the_measurement_half(**kw):
        if "records" in kw:  # RunContext.stop()'s call; the driver's has no records
            raise StoreError('column "warm_start" is of type smallint')
        return real(**kw)

    monkeypatch.setattr(store, "persist_run", refuse_the_measurement_half)
    with pytest.raises(StoreError, match="not writing its task results alone"):
        run_benchmark(RunConfig(benchmark="synthetic_cpu", num_tasks=2, run_id="half"),
                      store=store, stamp=1)
    assert store.get_run("half") is None
    assert store.query_tasks("half") == []


def test_agentsysperf_host_id_names_a_driver_that_outlives_its_pods(store, monkeypatch):
    store.store_run_metadata(run_id="rerun", metadata={"start_time": 1, "host_id": "ft8-driver"})
    monkeypatch.setattr("socket.gethostname", lambda: "ft8-xyz98")
    monkeypatch.setenv("AGENTSYSPERF_HOST_ID", "ft8-driver")

    s = run_benchmark(RunConfig(benchmark="synthetic_cpu", num_tasks=1, run_id="rerun"),
                      store=store, stamp=2)

    assert s.passed == 1
    assert store.get_run("rerun")["host_id"] == "ft8-driver"


def _stub_tasks(monkeypatch, adapter, ids):
    monkeypatch.setattr(
        "agentsysperf.run_driver._build_adapter_and_tasks",
        lambda _cfg: (adapter, [TaskSpec(id=i, instruction="") for i in ids]))
    monkeypatch.setattr("agentsysperf.run_driver._build_invoker",
                        lambda _cfg: (object(), "noop", "driver"))


def _persisted_tasks(store, monkeypatch) -> dict:
    """The task rows as the driver hands them to persist_run, before the store
    maps them onto its columns."""
    rows: dict = {}
    real = store.persist_run

    def spy(**kw):
        rows.update(dict(kw.get("task_results") or []))
        return real(**kw)

    monkeypatch.setattr(store, "persist_run", spy)
    return rows


def test_a_timed_out_task_is_cancelled_before_the_next_one_runs(store, monkeypatch):
    """The driver used to stop waiting and move on: the task ran on with its pod,
    and the next task queued behind it in the one-worker pool."""
    import threading

    class Adapter:
        def __init__(self):
            self.release = threading.Event()
            self.cancelled: list = []
            self.overlapped = False
            self.running = 0

        def run_task(self, task, *, agent_invoker):
            self.running += 1
            self.overlapped |= self.running > 1
            try:
                if task.id == "hang":
                    self.release.wait(10)
                return TaskResult(task_id=task.id, passed=True)
            finally:
                self.running -= 1

        def cancel_task(self, task_id):
            self.cancelled.append(task_id)
            self.release.set()
            return True

    adapter = Adapter()
    _stub_tasks(monkeypatch, adapter, ["hang", "next"])
    rows = _persisted_tasks(store, monkeypatch)

    summary = run_benchmark(RunConfig(benchmark="synthetic_cpu", run_id="cancel-1",
                                      timeout_s=1), store=store, stamp=1)

    assert adapter.cancelled == ["hang"]
    assert not adapter.overlapped
    assert rows["hang"]["status"] == "error"
    assert rows["next"]["status"] == "scored"
    assert summary.passed == 1
    assert store.get_run("cancel-1")["status"] == "complete"


def test_a_task_that_survives_its_cancel_aborts_the_run(store, monkeypatch):
    import threading

    import pytest

    from agentsysperf import run_driver as rd

    release = threading.Event()

    class Adapter:
        ran: list = []

        def run_task(self, task, *, agent_invoker):
            self.ran.append(task.id)
            release.wait(10)
            return TaskResult(task_id=task.id, passed=True)

        def cancel_task(self, task_id):
            return True  # and yet it keeps running

    monkeypatch.setattr(rd, "TASK_CANCEL_GRACE_S", 0.2)
    adapter = Adapter()
    _stub_tasks(monkeypatch, adapter, ["stuck", "b", "c"])
    rows = _persisted_tasks(store, monkeypatch)

    try:
        with pytest.raises(rd.TaskOrphanedError, match="stuck"):
            run_benchmark(RunConfig(benchmark="synthetic_cpu", run_id="orphan-1",
                                    timeout_s=1), store=store, stamp=1)
    finally:
        release.set()

    assert adapter.ran == ["stuck"]
    run = store.get_run("orphan-1")
    assert run["status"] == "aborted"
    assert "stuck" in run["metadata"]["abort_reason"]
    assert run["metadata"]["execution_failures"] == 3
    assert set(rows) == {"stuck", "b", "c"}
    assert rows["b"]["status"] == "error" and rows["b"]["error"].startswith("not run:")


def test_an_errored_task_is_neither_a_pass_nor_a_reward(store, monkeypatch):
    """The oracle may still judge a trial whose agent failed; the error row keeps neither."""
    class Adapter:
        def run_task(self, task, *, agent_invoker):
            return TaskResult(task_id=task.id, passed=True, reward=1.0,
                              error="model generation failed 3 times: HTTP 500",
                              extra={"oracle_run": True})

    _stub_tasks(monkeypatch, Adapter(), ["t"])
    rows = _persisted_tasks(store, monkeypatch)
    summary = run_benchmark(RunConfig(benchmark="synthetic_cpu", run_id="errored"),
                            store=store, stamp=1)
    assert summary.passed == 0 and summary.execution_failures == 1
    assert rows["t"]["status"] == "error" and rows["t"]["reward"] is None
    assert rows["t"]["passed"] is False


def test_the_run_records_which_tasks_left_native_tool_calls(store, monkeypatch, capsys):
    reason = "after turn 3, 2 replies in a row named no action"

    class Adapter:
        def run_task(self, task, *, agent_invoker):
            extra = {"react_fallback": reason} if task.id == "degraded" else {}
            return TaskResult(task_id=task.id, passed=True, extra=extra)

    _stub_tasks(monkeypatch, Adapter(), ["degraded", "native"])
    run_benchmark(RunConfig(benchmark="synthetic_cpu", run_id="react-1", progress=True),
                  store=store, stamp=1)
    meta = store.get_run("react-1")["metadata"]
    assert meta["react_fallback_tasks"] == {"degraded": reason}
    out = capsys.readouterr().out
    assert out.count("[ReACT fallback]") == 1 and " PASS [ReACT fallback] (" in out

    _stub_tasks(monkeypatch, Adapter(), ["native"])
    run_benchmark(RunConfig(benchmark="synthetic_cpu", run_id="react-0"), store=store, stamp=1)
    assert store.get_run("react-0")["metadata"]["react_fallback_tasks"] is None


def test_the_run_records_which_tasks_the_agent_loop_stopped_early(store, monkeypatch, capsys):
    reason = "after turn 4 and 2 command(s): Empty model reply twice in a row"

    class Adapter:
        def run_task(self, task, *, agent_invoker):
            extra = {"stopped_early": reason} if task.id == "cut" else {}
            return TaskResult(task_id=task.id, passed=True, reward=1.0, extra=extra)

    _stub_tasks(monkeypatch, Adapter(), ["cut", "whole"])
    rows = _persisted_tasks(store, monkeypatch)
    summary = run_benchmark(RunConfig(benchmark="synthetic_cpu", run_id="stopped-1",
                                      progress=True), store=store, stamp=1)
    assert store.get_run("stopped-1")["metadata"]["stopped_early_tasks"] == {"cut": reason}
    # Scored as it stood: not an execution error, and its pass counts.
    assert summary.passed == 2 and summary.execution_failures == 0
    assert rows["cut"]["status"] == "scored" and rows["cut"]["reward"] == 1.0
    out = capsys.readouterr().out
    assert out.count("[stopped early]") == 1 and " PASS [stopped early] (" in out

    _stub_tasks(monkeypatch, Adapter(), ["whole"])
    run_benchmark(RunConfig(benchmark="synthetic_cpu", run_id="stopped-0"), store=store, stamp=1)
    assert store.get_run("stopped-0")["metadata"]["stopped_early_tasks"] is None


def test_a_task_that_asks_to_stop_the_run_stops_it(store, monkeypatch):
    """A model client that cannot import what it needs fails every task the same way,
    so the run stops at the first one instead of storing each as one more error."""
    import pytest

    from agentsysperf import run_driver as rd

    reason = ("the model client cannot run: litellm 1.106.2 raised ModuleNotFoundError: "
              "No module named 'mcp'")

    class Adapter:
        ran: list = []

        def run_task(self, task, *, agent_invoker):
            self.ran.append(task.id)
            return TaskResult(task_id=task.id, passed=False, error=reason,
                              extra={"abort_run": reason})

    adapter = Adapter()
    _stub_tasks(monkeypatch, adapter, ["first", "b", "c"])
    rows = _persisted_tasks(store, monkeypatch)

    with pytest.raises(rd.RunAbortedError, match="No module named 'mcp'"):
        run_benchmark(RunConfig(benchmark="synthetic_cpu", run_id="abort-1"),
                      store=store, stamp=1)

    assert adapter.ran == ["first"]
    run = store.get_run("abort-1")
    assert run["status"] == "aborted"
    assert run["metadata"]["abort_reason"] == reason
    assert run["metadata"]["execution_failures"] == 3
    assert rows["first"]["status"] == "error" and rows["first"]["error"] == reason
    assert rows["b"]["error"] == rows["c"]["error"] == f"not run: {reason}"


def test_cli_run_exits_1_and_counts_the_errored_tasks_in_red(monkeypatch, store):
    class Adapter:
        def run_task(self, task, *, agent_invoker):
            if task.id == "broken":
                return TaskResult(task_id=task.id, passed=False,
                                  error="model generation failed 3 times: HTTP 500")
            return TaskResult(task_id=task.id, passed=True, extra={"measured_s": 2.0})

    _stub_tasks(monkeypatch, Adapter(), ["broken", "fine"])
    monkeypatch.setenv("AGENTSYSPERF_STORE_DSN", store.dsn)
    monkeypatch.delenv("AGENTSYSPERF_STORE_URL", raising=False)
    res = runner.invoke(app, ["run", "-b", "synthetic_cpu", "--run-id", "cli-mixed"],
                        env={"COLUMNS": "200"})
    assert res.exit_code == 1, res.output
    out = " ".join(res.output.split())
    assert "Run cli-mixed: 1 of 2 task(s) ended in an execution error" in out
    assert "1/1 of the rest passed" in out
    assert "Throughput: 30.00 tasks/min over the 1 task(s) that ran; 1 ended in an error" in out


def test_cli_run_pushes_metrics_only_when_a_pushgateway_is_named(monkeypatch, store):
    pushed = []

    class Exporter:
        def __init__(self, *, mode, pushgateway_url):
            assert mode == "push"
            self.url = pushgateway_url

        def export_run_from_store(self, _store, run_id):
            pushed.append((self.url, run_id))

    monkeypatch.setattr("agentsysperf.exporters.prometheus_exporter.PrometheusExporter", Exporter)
    monkeypatch.setenv("AGENTSYSPERF_STORE_DSN", store.dsn)
    monkeypatch.delenv("AGENTSYSPERF_STORE_URL", raising=False)
    monkeypatch.delenv("AGENTSYSPERF_PUSHGATEWAY", raising=False)
    args = ["run", "--benchmark", "synthetic_cpu", "--num-tasks", "1", "--run-id"]
    assert runner.invoke(app, args + ["quiet"]).exit_code == 0
    assert pushed == []

    monkeypatch.setenv("AGENTSYSPERF_PUSHGATEWAY", "http://pgw.example:9091")
    res = runner.invoke(app, args + ["pushed"])
    assert res.exit_code == 0, res.output
    assert pushed == [("http://pgw.example:9091", "pushed")]


def test_run_benchmark_closes_the_store_it_opened(monkeypatch):
    """A store run_benchmark opens is closed on return, and when the run raises.

    The run context outlives the call, so ``__del__`` never ran: each task held its
    Postgres connection until the worker process exited (49 at N=16 over 50 task
    runs). A caller's own store is left open — the synthetic test above reads it back.
    """
    import agentsysperf.run_driver as rd
    import agentsysperf.storage as storage

    closed = []

    class _Store:
        def close(self):
            closed.append(self)

    monkeypatch.setattr(storage, "open_store", lambda dsn: _Store())
    monkeypatch.setattr(rd, "_run_benchmark", lambda cfg, *, store, stamp: "summary")
    assert rd.run_benchmark(RunConfig(benchmark="synthetic_cpu")) == "summary"
    assert len(closed) == 1

    def _fails(cfg, *, store, stamp):
        raise RuntimeError("the run failed")

    monkeypatch.setattr(rd, "_run_benchmark", _fails)
    with pytest.raises(RuntimeError):
        rd.run_benchmark(RunConfig(benchmark="synthetic_cpu"))
    assert len(closed) == 2


_GATEWAY_URL = "http://litellm.litellm.svc.cluster.local:4000"
_GATEWAY_KEY = "sk-test-not-a-real-key"


@pytest.mark.parametrize("benchmark", ["synthetic_cpu", "terminal-bench"])
def test_a_toolkit_run_records_what_produced_it(monkeypatch, benchmark):
    for k, v in {
        "AGENTSYSPERF_SOURCE_REF": "v2.0.0rc1-5-g4567cdef",
        "AGENTSYSPERF_DRIVER_IMAGE": "agentsysperf-driver:v2.0.0rc1-5-g4567cdef",
        "AGENTSYSPERF_CONTRACT_DRIVER_IMAGE": "agentsysperf-driver:v2.0.0rc1-5-g4567cdef",
        "AGENTSYSPERF_CHART": "agentsysperf-driver-0.2.4", "AGENTSYSPERF_RELEASE": "n192/1",
        "AGENTSYSPERF_PROFILE": "example-cluster sha=f558b2fca8309250 commit=db7f3e0e",
        "AGENTSYSPERF_SANDBOX_NODES": '["worker1", "worker2"]',
        "AGENTSYSPERF_SANDBOX_POOL": "python-pool-worker1",
        "OPENAI_API_BASE": _GATEWAY_URL, "OPENAI_API_KEY": _GATEWAY_KEY, "NODE_NAME": "master1",
        "AGENTSYSPERF_GATEWAY_GUARDRAILS": "true", "AGENTSYSPERF_GATEWAY_CACHE": "true",
        "AGENTSYSPERF_GATEWAY_HYBRID_ROUTER": "true",
    }.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("AGENTSYSPERF_LLM_PATH", raising=False)
    md = _run_metadata(RunConfig(benchmark=benchmark), stamp=1, llm_cache_bypass=True)
    prov = md["provenance"]
    assert prov["source_ref"] == "v2.0.0rc1-5-g4567cdef"
    assert prov["driver_image"] == "agentsysperf-driver:v2.0.0rc1-5-g4567cdef"
    assert prov["release"] == "n192/1" and prov["profile"].startswith("example-cluster sha=")
    assert prov["contract"] == {"AGENTSYSPERF_SANDBOX_NODES": '["worker1", "worker2"]',
                                "AGENTSYSPERF_SANDBOX_POOL": "python-pool-worker1"}
    assert prov["driver_node"] == "master1"
    assert isinstance(prov.get("mesh_ambient", False), bool)
    # The path by class and the gateway's flags, never its URL or the key: cluster URLs
    # are not run facts, and a key is a secret.
    stored = str(md)
    assert "OPENAI_API_BASE" not in str(prov)
    assert _GATEWAY_URL not in stored and "litellm.litellm" not in stored
    assert _GATEWAY_KEY not in stored
    if benchmark == "synthetic_cpu":
        assert md["llm_path"] is None, "a run that calls no model has no path"
    else:
        assert md["llm_path"] == {
            "class": "litellm", "class_source": "base_url",
            "gateway": {"guardrails": True, "cache": True, "hybrid_router": True},
            "cache_bypass": True, "litellm_version": None}


def test_a_run_records_whose_cpu_policy_placed_it(monkeypatch):
    """AGENTSYSPERF_NRI_OWNER says whether the profile's balloons or the toolkit's reserved
    pool held the pods. Recorded when the contract sets it; absent, as before."""
    monkeypatch.setenv("AGENTSYSPERF_CHART", "agentsysperf-driver-0.2.1")
    monkeypatch.setenv("AGENTSYSPERF_SANDBOX_POOL", "python-pool-worker1")
    monkeypatch.delenv("AGENTSYSPERF_NRI_OWNER", raising=False)
    prov = _run_metadata(RunConfig(benchmark="synthetic_cpu"), stamp=1)["provenance"]
    assert "AGENTSYSPERF_NRI_OWNER" not in prov["contract"]
    monkeypatch.setenv("AGENTSYSPERF_NRI_OWNER", "toolkit")
    prov = _run_metadata(RunConfig(benchmark="synthetic_cpu"), stamp=1)["provenance"]
    assert prov["contract"]["AGENTSYSPERF_NRI_OWNER"] == "toolkit"


_BUILD_ENV = ("AGENTSYSPERF_SOURCE_REF", "AGENTSYSPERF_DRIVER_IMAGE", "AGENTSYSPERF_CHART",
              "AGENTSYSPERF_IMAGE_SOURCE_REF", "AGENTSYSPERF_CONTRACT_DRIVER_IMAGE")
_BUILD_KEYS = ("source_ref", "contract_source_ref", "driver_image", "contract_driver_image")


def test_a_host_run_has_no_provenance_block(monkeypatch):
    for k in _BUILD_ENV:
        monkeypatch.delenv(k, raising=False)
    assert _run_metadata(RunConfig(benchmark="synthetic_cpu"), stamp=1)["provenance"] is None
    # An image built without the build arg says "unknown": that is no ref.
    monkeypatch.setenv("AGENTSYSPERF_IMAGE_SOURCE_REF", "unknown")
    assert _run_metadata(RunConfig(benchmark="synthetic_cpu"), stamp=1)["provenance"] is None


_RC1 = "agentsysperf-driver:2.0.0rc1"
_PR = "agentsysperf-driver:pr-89abcdef"
_CHART = "agentsysperf-driver-0.2.4"   # the first that passes the running image
_OLD_CHART = "agentsysperf-driver-0.2.3"   # 2.0.0rc4's: the contract's image by envFrom only


@pytest.mark.parametrize("chart, contract_ref, image_ref, image, contract_image, recorded", [
    # The chart's default: the contract's image, built from the contract's ref. One value each.
    (_CHART, "v2.0.0rc1-5-g4567cdef", "v2.0.0rc1-5-g4567cdef", _RC1, _RC1,
     {"source_ref": "v2.0.0rc1-5-g4567cdef", "driver_image": _RC1}),
    # toolkit.image=another build: what ran, and the contract's two beside it.
    (_CHART, "v2.0.0rc1-5-g4567cdef", "v2.0.0rc1-7-g89abcdef-dirty", _PR, _RC1,
     {"source_ref": "v2.0.0rc1-7-g89abcdef-dirty", "contract_source_ref": "v2.0.0rc1-5-g4567cdef",
      "driver_image": _PR, "contract_driver_image": _RC1}),
    # The contract's image name, rebuilt from other source: the refs tell them apart.
    (_CHART, "v2.0.0rc1-5-g4567cdef", "v2.0.0rc1-7-g89abcdef", _RC1, _RC1,
     {"source_ref": "v2.0.0rc1-7-g89abcdef", "contract_source_ref": "v2.0.0rc1-5-g4567cdef",
      "driver_image": _RC1}),
    # No ref in the contract: the image's own is the source.
    (_CHART, None, "v2.0.0rc1-7-g89abcdef", _RC1, _RC1,
     {"source_ref": "v2.0.0rc1-7-g89abcdef", "driver_image": _RC1}),
    # The contract's image built without the arg ("unknown"): the contract's ref stands in.
    (_CHART, "v2.0.0rc1-5-g4567cdef", "unknown", _RC1, _RC1,
     {"source_ref": "v2.0.0rc1-5-g4567cdef", "driver_image": _RC1}),
    # Another image that names no ref (devRepoMount's stock python, or a build without
    # the arg): the contract's ref names the contract's image, so it is not this run's.
    (_CHART, "v2.0.0rc1-5-g4567cdef", "unknown", "python:3.12-slim", _RC1,
     {"contract_source_ref": "v2.0.0rc1-5-g4567cdef", "driver_image": "python:3.12-slim",
      "contract_driver_image": _RC1}),
    # Without the toolkit the chart passes no contract copy, so the pod is not known to
    # run the contract's image: a contract brought in by envFrom (here with devRepoMount)
    # does not name the build.
    (_CHART, "v2.0.0rc1-5-g4567cdef", None, "python:3.12-slim", None,
     {"contract_source_ref": "v2.0.0rc1-5-g4567cdef", "driver_image": "python:3.12-slim"}),
    # Without the toolkit and without a contract: the image and its own ref.
    (_CHART, None, "v2.0.0rc1-7-g89abcdef", _PR, None,
     {"source_ref": "v2.0.0rc1-7-g89abcdef", "driver_image": _PR}),
    # This driver under 2.0.0rc4's chart on toolkit.image=another build: that chart passes
    # only the contract's image (envFrom), so it is kept as the contract's and which image
    # ran is not recorded; the image's own ref still names the build.
    (_OLD_CHART, "v2.0.0rc1-5-g4567cdef", "v2.0.0rc1-7-g89abcdef-dirty", _RC1, None,
     {"source_ref": "v2.0.0rc1-7-g89abcdef-dirty", "contract_source_ref": "v2.0.0rc1-5-g4567cdef",
      "contract_driver_image": _RC1}),
    # ... and on an image built without the arg: neither the image nor its build is known.
    (_OLD_CHART, "v2.0.0rc1-5-g4567cdef", "unknown", _RC1, None,
     {"contract_source_ref": "v2.0.0rc1-5-g4567cdef", "contract_driver_image": _RC1}),
    # A Job no chart rendered (the contract's image from envFrom): as under an older chart.
    (None, "v2.0.0rc1-5-g4567cdef", "v2.0.0rc1-7-g89abcdef", _RC1, None,
     {"source_ref": "v2.0.0rc1-7-g89abcdef", "contract_source_ref": "v2.0.0rc1-5-g4567cdef",
      "contract_driver_image": _RC1}),
])
def test_a_run_names_the_build_and_image_that_ran_and_the_contracts_only_when_they_differ(
        monkeypatch, chart, contract_ref, image_ref, image, contract_image, recorded):
    from agentsysperf.storage.provenance import built_from

    for k in _BUILD_ENV:
        monkeypatch.delenv(k, raising=False)
    for k, v in (("AGENTSYSPERF_CHART", chart), ("AGENTSYSPERF_SOURCE_REF", contract_ref),
                 ("AGENTSYSPERF_IMAGE_SOURCE_REF", image_ref), ("AGENTSYSPERF_DRIVER_IMAGE", image),
                 ("AGENTSYSPERF_CONTRACT_DRIVER_IMAGE", contract_image)):
        if v:
            monkeypatch.setenv(k, v)
    prov = _run_metadata(RunConfig(benchmark="synthetic_cpu"), stamp=1)["provenance"]
    assert {k: v for k, v in prov.items() if k in _BUILD_KEYS} == recorded
    assert "image_source_ref" not in prov, "the pre-2.0.0rc5 field is no longer written"
    assert built_from(prov) == {k: recorded.get(k) for k in _BUILD_KEYS}, "a new record reads as written"


def test_only_a_chart_that_passes_the_running_image_is_trusted_for_it():
    """Up to 0.2.3 (2.0.0rc4) the driver chart passed only the contract's image, by envFrom."""
    from agentsysperf.storage.provenance import chart_sets_driver_image

    assert all(chart_sets_driver_image(c) for c in (
        "agentsysperf-driver-0.2.4", "agentsysperf-driver-0.3.0", "agentsysperf-driver-1.0.0"))
    assert not any(chart_sets_driver_image(c) for c in (
        "agentsysperf-driver-0.2.3", "agentsysperf-driver-0.1.0", "other-chart-9.9.9",
        "agentsysperf-driver-", "agentsysperf-driver-x.y.z", "", None))


_RC4_REF, _PR_REF = "v2.0.0rc3-15-g6b234e8b9", "v2.0.0rc3-17-g7662d1d58"


@pytest.mark.parametrize("stored, read", [
    # A run on toolkit.image under 2.0.0rc4's chart, as the store holds it: the contract's
    # ref as source_ref, the running image's as image_source_ref, and the contract's image
    # as driver_image. Read in today's terms: the image's ref is the source, and the image
    # is the contract's; which image ran was not recorded.
    ({"source_ref": _RC4_REF, "image_source_ref": _PR_REF,
      "driver_image": f"agentsysperf-driver:{_RC4_REF}", "chart": _OLD_CHART, "release": "t/1"},
     {"source_ref": _PR_REF, "contract_source_ref": _RC4_REF,
      "driver_image": None, "contract_driver_image": f"agentsysperf-driver:{_RC4_REF}"}),
    # Without a mismatch the refs already have today's meaning; the image is still the
    # contract's, whichever ran.
    ({"source_ref": "v2.0.0rc1-5-g4567cdef", "driver_image": _RC1, "chart": _OLD_CHART},
     {"source_ref": "v2.0.0rc1-5-g4567cdef", "contract_source_ref": None,
      "driver_image": None, "contract_driver_image": _RC1}),
    # From before the Job named its chart: the image came from the contract too.
    ({"source_ref": "v2.0.0rc1-5-g4567cdef", "driver_image": _RC1},
     {"source_ref": "v2.0.0rc1-5-g4567cdef", "contract_source_ref": None,
      "driver_image": None, "contract_driver_image": _RC1}),
    # A driver from before 2.0.0rc5 under a chart that passes the running image: that is
    # its driver_image, and its refs read as above.
    ({"source_ref": "v2.0.0rc1-5-g4567cdef", "image_source_ref": "v2.0.0rc1-7-g89abcdef",
      "driver_image": _PR, "chart": _CHART},
     {"source_ref": "v2.0.0rc1-7-g89abcdef", "contract_source_ref": "v2.0.0rc1-5-g4567cdef",
      "driver_image": _PR, "contract_driver_image": None}),
    # A host run, or a row with no provenance at all.
    (None, dict.fromkeys(_BUILD_KEYS)),
    ({"chart": "agentsysperf-driver-0.1.0"}, dict.fromkeys(_BUILD_KEYS)),
])
def test_a_record_from_before_2_0_0rc5_reads_in_todays_terms(stored, read):
    from agentsysperf.storage.provenance import built_from

    assert built_from(stored) == read


def test_a_plain_run_with_no_run_id_still_runs(monkeypatch):
    # The lease wrapper's fallback holder name used `time` before the module imported it,
    # and every `agentsysperf run` without --run-id failed with NameError.
    monkeypatch.setenv("AGENTSYSPERF_EXPERIMENT_LEASE", "off")
    res = runner.invoke(app, ["run", "-b", "synthetic_cpu", "--agent", "noop", "--tasks", "linalg",
                              "--measurement-profile", "density", "--num-tasks", "1"])
    assert res.exit_code == 0, res.output
    assert "1/1 passed" in res.output
