# Design 0013 — environment provisioning telemetry

**Status:** implemented end to end — schema, seam, store, both backends, and the consumers.
Measured live on Kubernetes image mode, Kubernetes pool mode and Harbor (Docker and nerdctl).
**Date:** 2026-09-04.
**Supersedes:** the magnitude heuristics in `dashboard/inference_split_views.py`
(`PROVISION_CAP_SHARE`, `POOL_CLAIM_REFERENCE_MS`, `IMAGE_READY_TIMEOUT_DEFAULT_S`), which stay in
place as the pre-0013 fallback path and are not deleted.

## Why

Today the only stored trace of provisioning is one duration in `measurements` under span id
`<task>/admit/provision`. The mode, the backend, the runtime, the node, and **whether the number is a
measurement or an expired deadline** are all absent. So the dashboard reconstructs them from
magnitude — and its own comments admit the pool/image discriminator does not work on the fastest
backend measured (a 0.18 s nerdctl provision is only 2× the 84 ms pool-claim reference).

The fix is to record what the backend knew at the time and threw away, not to infer it later.

## Shape

Two tables, `environment_provisions` (one row per environment start attempt) and
`environment_provision_stages` (one row per sub-step **the backend could actually observe**).

The load-bearing property is in the child table: **a stage the backend cannot observe has no row.**
Not `duration_us = 0`. That makes "unobservable" structurally distinct from "instant", so no
aggregate can average the first in as the second. Four deliberately distinct states:

| State | Meaning |
|---|---|
| no row with that name | this backend cannot observe that sub-step |
| `duration_us IS NULL` | it happened; it was not timed |
| `outcome = 'deadline'` | it consumed its timeout and never finished |
| a number | measured, at `resolution_us` |

`op` is in the natural key from the start, so teardown lands later as data rather than DDL.

The backend-agnostic seam is `ProvisionFacts` / `ProvisionStage` / `SupportsProvisionFacts` in
`environments/base.py`, placed next to `NetCounters` / `SupportsNetCounters` because that module is
stdlib-only — a backend can produce the record without importing the measurement runner. The
capability is `isinstance`-detected and optional: a backend that cannot report contributes no row,
which the dashboards already treat as absent rather than zero.

## Deliberately out of scope

- **No backfill of the 12 existing runs.** Their mode was never recorded, and the only way to fill it
  is the heuristic this change retires. They stay on the fallback path, flagged
  `mode_source='inferred'`, and the two populations never mix into one median.
- **No containerd event-stream decomposition**, though it is the only nanosecond-resolution
  client-side breakdown available (measured: unpack 773 ms, snapshot 12 ms, create→task-create
  249 ms, task-create→start 7 ms). It is live-only, host-global and root-only: not attributable to
  one task on a shared node, not replayable after the fact. The schema accepts it later
  (`source='containerd_event'`, `resolution_us=1`); nothing subscribes.
- **No Kubernetes pod-condition stage sourcing.** Those timestamps are 1-second quantised — coarser
  than an 84 ms pool claim — and kubelet's `Pulled` events expire (`--event-ttl=1h`, zero retained).
  Every stage here is `source='driver_clock'`.
- **No teardown instrumentation.** The shape holds it, but both backends return when the delete is
  merely *accepted*, so an honest number needs a watcher on the pod actually disappearing.
  Publishing the driver's release cost as "teardown duration" would understate the reclaim queue at
  high density — precisely where it matters.
- **No `image_digest`.** Resolving one needs a registry or runtime probe nothing here performs, and a
  column nothing populates reads as "unknown for every row".
- **No `spans`-table routing.** `StepTrace` is frozen with `extra="forbid"` and a closed 5-value
  `SpanKind` at schema 0.3, and `(run_id, span_id)` already identifies the `measurements` row holding
  the provision duration. A second home for the same number is a divergence waiting to happen.
- **No `ALTER TABLE runs`.** Reproduced negative result:
  `test_migration_adds_elapsed_s_to_v8_database` rewinds a migrated store to `user_version = 8`
  without dropping columns later migrations added, so a new `ALTER` on `runs` fails with "duplicate
  column name". Also, mode is resolved **per task** (`--sandbox-provision auto` is the CLI default
  and resolves inside the per-task factory), so one run can contain both modes — a run-level column
  would record one task's answer and attribute it to all of them.
- **No widening of `SpanSink`.** It is `Callable[[str], ContextManager[Any]]` and cannot carry a
  payload by design; `observe_span` is plugin ABI. The facts travel on their own Protocol.
- **No host column on `measurements`' UNIQUE key.** That is the pre-existing multinode blocker and is
  orthogonal; `environment_provisions` records the observed node per attempt, which is what a
  per-node provisioning comparison needs.
- **No new Prometheus/Grafana surface.** The exporter reads `measurements`, which is unchanged.

## Security

`payload` is written through a module-level allow-list, never
`dataclasses.asdict(config)`: `SandboxEnvironmentConfig.router_token` defaults from
`$SANDBOX_ROUTER_TOKEN` and is a live bearer token, and this is the first table to carry backend
config into a database that `agentsysperf export` publishes.

## Remaining open question

The `docker version` probe for `runtime` / `runtime_version` costs one subprocess (~60 ms), cached
per process and taken outside the provision span. Recommendation: **keep it** — `runtime_binary`
alone unmasks the nerdctl shim, but the version string is what makes a cross-run comparison
auditable, and 60 ms once per process is not a measurement risk.

## Implementation

Shipped in three steps, each with its tests: the migration, the `ProvisionFacts` seam and
the store methods (`storage/test_provisioning_telemetry.py`); the backend instrumentation
in `sandbox.py`, `harbor.py`, `phase_spans.py` (`env_provision_facts`),
`harbor_adapter.py` and `runner.py` (`add_provision` / `provisions`, flushed by `stop()`;
`benchmarks/environments/test_provisioning_instrumentation.py`); and the consumers in
`dashboard/inference_split_views.py` and the multinode dashboard
(`dashboard/test_inference_split_views.py`).

Points the implementation settled that the design above had left open:

* **Failure is classified by exception type, never by call site.** Only a genuine timeout
  yields `outcome='deadline'` with its `timeout_kind` and `timeout_s`; every other
  exception is `outcome='failed'` with both NULL. `_await_runtime`'s own expiry has a
  dedicated class so it is not confused with the SDK's errors, which also subclass
  `RuntimeError`.
* **Durations are stamped in a `finally` inside `start()`**, so a failed provision records
  how long it took rather than a zero, and the window never includes the staging that
  follows the provision span.
* **`warm_start` is observed, not requested.** It compares the claimed Sandbox's
  `creationTimestamp` with the wall clock at which the claim started: a pod that existed
  before the claim was reused, one created inside the window was built for this task,
  and inside the one-second quantisation band the answer is `None`. Harbor always reports
  `0` (a cached image still gets a fresh container); image mode is `0` by construction.
* **A fourth image-mode stage, `sdk_connect`**, because building the SDK handle is
  separately observable and normally sub-millisecond, which is exactly why it is worth
  recording.
* **`_pod_node()` honours `config.node` only in image mode**, which fixed a live
  mislabelling: a `--sandbox-node` given with pool provisioning used to label every
  record with that node whatever the scheduler did.
* **The dashboard's capped/timed-out classification reads `outcome`**, not a magnitude
  threshold, so a fast failure is not hidden inside a healthy median and a fast provision
  on a short task is not labelled a timeout. An untimed provision (`duration_us IS NULL`)
  draws no bar; a stage the backend could not observe draws no segment; the
  parent-minus-stages shortfall is drawn as `unattributed`.
* **The pool-claim reference constant moved from 84 ms to the 210 ms this telemetry
  measured**, and the "which provisioning mode, backend, image or node" absence row is
  retired per run only when that run has rows; the narrower absence that remains (no
  image digest; pool rows record no image) replaces it.

Verified against a store holding the three live backends (Kubernetes image mode, pool
mode, Harbor), against a pre-0013 run (whose fallback rendering is unchanged), and against
a synthetic run holding one `deadline`, one `failed` and one untimed row with no breakdown
verdicts at all.
