--=========================== begin_copyright_notice ============================
--
-- Copyright (C) 2026 Intel Corporation
--
-- SPDX-License-Identifier: Apache-2.0
--
--============================ end_copyright_notice =============================

-- AgentSysPerf PostgreSQL 16 schema for benchmark result storage.
--
-- This is a SINGLE baseline that reproduces the END STATE of the SQLite backend
-- (storage/schema.sql + migrations 0002..0014), NOT a replay of the SQLite DDL.
-- The Postgres backend does not run the numbered SQLite migrations; it applies
-- this file once, when the schema_migrations table is absent.
--
-- Translation from the SQLite reference:
--   INTEGER PRIMARY KEY AUTOINCREMENT -> bigserial primary key
--   INTEGER (non-PK)                  -> bigint   (Python epoch ints / counts)
--   REAL                              -> double precision
--   TEXT                              -> text
--   BOOLEAN                           -> boolean  (passed; warm_start)
--   JSON                              -> text     (the Python code does explicit
--                                        json.dumps/json.loads; jsonb would
--                                        double-encode — this is deliberate)
-- Timestamps stay bigint (Python epoch ints), NOT timestamptz.
--
-- Every statement is idempotent (IF NOT EXISTS) so this file is safe to re-run;
-- the backend still guards it behind an existence check on schema_migrations.

-- Runs — end state after 0004 (provenance/owner columns), 0007 (agentperf ->
-- agentsysperf rename), 0008 (no hardware_sku DEFAULT: an unknown SKU is NULL,
-- not a fabricated label), 0011 (dataset provenance) and 0014 (agent identity).
CREATE TABLE IF NOT EXISTS runs (
    run_id text PRIMARY KEY,
    start_time bigint NOT NULL,
    end_time bigint,
    hardware_sku text,
    model text,
    total_tasks bigint DEFAULT 0,
    passed_tasks bigint DEFAULT 0,
    metadata text,
    benchmark_id text,
    optimization_profile text,
    numa_policy text,
    agentsysperf_version text,
    result_digest text,
    owner_id text,
    owner_kind text,
    host_id text,
    status text,
    dataset_name text,               -- "terminal-bench/terminal-bench-2"
    dataset_ref text,                -- as requested: "1", "latest", NULL
    dataset_resolved_ref text,       -- as pinned: "sha256:..." or a version
    dataset_tasks_skipped bigint,    -- tasks refused at admission
    agent text,                      -- entry-point name: 'litellm', 'noop', ...
    agent_execution_locus text       -- 'driver' | 'pod'
);

CREATE INDEX IF NOT EXISTS idx_runs_benchmark ON runs(benchmark_id);
CREATE INDEX IF NOT EXISTS idx_runs_owner ON runs(owner_id);
CREATE INDEX IF NOT EXISTS idx_runs_dataset ON runs(dataset_name, dataset_resolved_ref);
CREATE INDEX IF NOT EXISTS idx_runs_agent ON runs(agent, agent_execution_locus);

-- Task results — end state after 0003 (composite PK + logical_task_key + cascade),
-- 0009 (elapsed_s) and 0012 (reward/status/error).
CREATE TABLE IF NOT EXISTS task_results (
    run_id text NOT NULL,
    task_id text NOT NULL,
    logical_task_key text,           -- "{benchmark}::{task_id}" — cross-run agg key
    workload_type text,
    passed boolean NOT NULL,
    duration_s double precision,
    num_turns bigint,
    num_commands bigint,
    elapsed_s double precision,      -- agent invocation latency (0009)
    reward double precision,         -- partial credit; passed alone can't carry it (0012)
    status text,                     -- 'scored' | 'unscored' | 'error' | NULL (0012)
    error text,                      -- why it failed, when status='error' (0012)
    PRIMARY KEY (run_id, task_id),
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_task_workload ON task_results(workload_type);
CREATE INDEX IF NOT EXISTS idx_task_logical ON task_results(logical_task_key);
CREATE INDEX IF NOT EXISTS idx_task_status ON task_results(status);

-- Analyzer verdicts — end state after 0005 (UNIQUE identity + cascade).
CREATE TABLE IF NOT EXISTS analyzer_verdicts (
    verdict_id bigserial PRIMARY KEY,
    run_id text NOT NULL,
    task_id text NOT NULL,
    analyzer_name text NOT NULL,
    verdict text NOT NULL,
    confidence double precision NOT NULL,
    evidence text NOT NULL,
    recommendations text,
    UNIQUE(run_id, task_id, analyzer_name),
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_verdict_analyzer ON analyzer_verdicts(analyzer_name, verdict);

-- Measurements (0002). Promoted hot metrics as NULLable columns; the full
-- free-form payload stays in `payload` (text JSON). Cascade on run delete.
CREATE TABLE IF NOT EXISTS measurements (
    measurement_id bigserial PRIMARY KEY,
    run_id text NOT NULL,
    span_id text NOT NULL,
    layer text NOT NULL,             -- l1 | l3 | emon | perfspect | ...
    task_id text,
    duration_us bigint,
    cpu_time_s double precision,
    cpu_pct_mean double precision,
    rss_kb_peak bigint,
    ipc double precision,
    cache_miss_pct double precision,
    payload text NOT NULL,
    seq bigint,
    schema_version text DEFAULT '0.4',
    UNIQUE(run_id, span_id, layer),
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_meas_run_layer ON measurements(run_id, layer);
CREATE INDEX IF NOT EXISTS idx_meas_span ON measurements(run_id, span_id);
CREATE INDEX IF NOT EXISTS idx_meas_run_task ON measurements(run_id, task_id);

-- Step-level execution trace (StepTrace v0.3). No cascade FK: spans are pruned
-- app-level by delete_run (see PostgresResultStore.delete_run).
CREATE TABLE IF NOT EXISTS spans (
    span_id text NOT NULL,
    run_id text NOT NULL,
    parent_span_id text,
    task_id text,
    span_kind text NOT NULL,         -- llm_call | tool_call | agent_step | ...
    node_id text,
    start_ts_us bigint DEFAULT 0,
    end_ts_us bigint DEFAULT 0,
    duration_us bigint DEFAULT 0,
    model_id text,
    tokens_in bigint DEFAULT 0,
    tokens_out bigint DEFAULT 0,
    cost_usd double precision DEFAULT 0.0,
    tool_name text,
    resource_tier text,
    status text DEFAULT 'ok',
    error text,
    extra text,
    schema_version text DEFAULT '0.3',
    PRIMARY KEY (run_id, span_id),
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);

CREATE INDEX IF NOT EXISTS idx_spans_task ON spans(run_id, task_id);
CREATE INDEX IF NOT EXISTS idx_spans_kind ON spans(run_id, span_kind);

-- Benchmarks entity (0004). benchmark_id is deliberately not a FK target from
-- runs (a run may be written before its benchmark row exists).
CREATE TABLE IF NOT EXISTS benchmarks (
    benchmark_id text PRIMARY KEY,   -- adapter slug: "terminal-bench", "tau-bench"
    display_name text,
    version text,
    created_at bigint,
    metadata text
);

-- Artifacts (0006). Cascade on run delete.
CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id bigserial PRIMARY KEY,
    run_id text NOT NULL,
    kind text NOT NULL,              -- emon_csv | scaling_plot | analysis_report | ...
    name text NOT NULL,              -- file basename (or logical name)
    path text NOT NULL,              -- resolvable filesystem path
    created_at bigint,
    metadata text,
    UNIQUE(run_id, kind, name),
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_artifacts_run_kind ON artifacts(run_id, kind);

-- Concurrency-scaling sweep header — end state after 0010 (group linkage).
CREATE TABLE IF NOT EXISTS sweeps (
    sweep_id text PRIMARY KEY,
    created_at bigint NOT NULL,
    hardware_sku text,
    vcpu_basis bigint,               -- denominator for density (physical cores)
    vcpu_basis_kind text,            -- 'physical_cores' | 'logical_cpus'
    numa_policy text,                -- 'unpinned' | 'socket_pinned' | 'interleaved'
    model text,
    replay_fixture text,             -- fixture path (provenance)
    benchmark text,
    metadata text,
    sweep_group_id text,             -- 0010: the multi-node experiment, if any
    host_id text                     -- 0010: which node produced this sweep
);

CREATE INDEX IF NOT EXISTS idx_sweeps_group ON sweeps(sweep_group_id);

-- Per-cell rollup. No cascade FK: sweep_points are pruned app-level by
-- delete_run / delete_sweep.
CREATE TABLE IF NOT EXISTS sweep_points (
    sweep_id text NOT NULL,
    run_id text NOT NULL,            -- the per-cell run this point summarizes
    density double precision,        -- concurrency / vcpu_basis
    concurrency bigint,              -- N agents run in parallel for this cell
    replicate bigint,
    elapsed_s double precision,      -- cell wall time
    throughput_per_min double precision,
    completed_trials bigint,
    p95_trial_latency_s double precision,
    cpu_avg double precision,
    cpu_p95 double precision,
    cpu_peak double precision,
    runqueue_max double precision,
    ctx_sw_per_s double precision,
    mem_avail_mb_min double precision,
    iowait_pct_avg double precision,
    metadata text,
    PRIMARY KEY (sweep_id, run_id),
    FOREIGN KEY (sweep_id) REFERENCES sweeps(sweep_id)
);

CREATE INDEX IF NOT EXISTS idx_sweep_points_density ON sweep_points(sweep_id, density);

-- Multi-node experiment identity (0010). One group is many sweeps (one per node).
CREATE TABLE IF NOT EXISTS sweep_groups (
    group_id text PRIMARY KEY,       -- e.g. "mngrp-20260731-density"
    label text,                      -- human name for the experiment
    scenario text,                   -- 's1_density' | 's2_oversubscription' | ...
    created_at bigint NOT NULL,
    spec_json text,                  -- the SweepSpec shared by every node
    metadata text
);

-- One row per participating node (0010): the provenance that proves nodes are
-- comparable. Cascade on group delete.
CREATE TABLE IF NOT EXISTS sweep_group_nodes (
    group_id text NOT NULL,
    host_id text NOT NULL,           -- hostname, matches runs.host_id
    sweep_id text,                   -- this node's sweep, once it exists
    platform_json text,              -- serialized PlatformInfo
    cpu_model text,
    physical_cores bigint,
    logical_cpus bigint,
    numa_nodes bigint,
    mem_total_mb bigint,
    kernel text,                     -- uname -r
    microcode text,                  -- /proc/cpuinfo microcode
    governor text,                   -- scaling_governor (may be mixed)
    thp text,                        -- transparent_hugepage/enabled
    captured_at bigint,
    metadata text,
    PRIMARY KEY (group_id, host_id),
    FOREIGN KEY (group_id) REFERENCES sweep_groups(group_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_sweep_group_nodes_host ON sweep_group_nodes(host_id);

-- Environment provisioning telemetry (0013): how each task environment was built.
-- duration_us is NULLABLE and MUST be left NULL when unknown — the deadline rows
-- are this table's entire reason to exist, and a 0 would read as a free provision.
CREATE TABLE IF NOT EXISTS environment_provisions (
    provision_id bigserial PRIMARY KEY,
    run_id text NOT NULL,
    task_id text,                    -- NULL for run-level/shared environments
    op text NOT NULL DEFAULT 'provision'
        CHECK (op IN ('provision', 'teardown')),
    attempt bigint NOT NULL DEFAULT 1,

    -- Who built it, and how.
    backend text NOT NULL,           -- 'k8s_sandbox' | 'harbor' | ...
    mode text,                       -- 'pool' | 'image' | 'build' | 'prebuilt'
    warm_start boolean,              -- observed: context already existed; NULL = can't say
    runtime text,                    -- 'containerd' | 'docker' | 'nerdctl' | ...
    runtime_version text,
    runtime_binary text,             -- resolved path; unmasks a shim

    -- What happened.
    outcome text NOT NULL CHECK (outcome IN ('ok', 'deadline', 'failed')),
    duration_us bigint,              -- NULL when not captured; never 0-for-unknown
    timeout_kind text,               -- 'image_ready' | 'runtime_ready' | 'sandbox_ready'
    timeout_s double precision,      -- the deadline that expired
    error_kind text,                 -- exception class name
    error_text text,                 -- truncated message
    ready_gate text,                 -- what "ready" meant here

    -- Where it landed, and what it was asked for.
    node text,                       -- observed node; NULL when unknown
    image text,
    cpus_requested double precision,
    memory_mb_requested bigint,

    -- Backend-specific extras, from a module-level allow-list (never asdict()).
    payload text NOT NULL,

    seq bigint,                      -- order within the run, when known
    schema_version text DEFAULT '0.1',

    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
);

-- The natural key as an EXPRESSION index: COALESCE collapses NULL task_id (a
-- run-level environment) so the upsert's ON CONFLICT fires for both row kinds.
-- Writers must use this exact conflict target.
CREATE UNIQUE INDEX IF NOT EXISTS idx_provisions_key
    ON environment_provisions(run_id, COALESCE(task_id, ''), op, attempt);

CREATE INDEX IF NOT EXISTS idx_provisions_run ON environment_provisions(run_id);
CREATE INDEX IF NOT EXISTS idx_provisions_backend ON environment_provisions(backend, mode);

-- One row per sub-step the backend COULD observe (0013). `source` and
-- `resolution_us` are mandatory: a 1s-quantised k8s condition and a monotonic
-- driver clock are not comparable, and a reader must be able to tell them apart.
CREATE TABLE IF NOT EXISTS environment_provision_stages (
    stage_id bigserial PRIMARY KEY,
    provision_id bigint NOT NULL,
    ordinal bigint NOT NULL,         -- order within the provision
    name text NOT NULL,              -- 'claim' | 'cr_create' | 'image_ready' | ...
    outcome text NOT NULL CHECK (outcome IN ('ok', 'deadline', 'failed')),
    duration_us bigint,              -- NULL = happened, not timed
    source text NOT NULL
        CHECK (source IN ('driver_clock', 'k8s_condition',
                          'containerd_event', 'runtime_api')),
    resolution_us bigint NOT NULL,   -- the clock's granularity
    attributes text,
    UNIQUE (provision_id, name),
    FOREIGN KEY (provision_id) REFERENCES environment_provisions(provision_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_provision_stages ON environment_provision_stages(provision_id, ordinal);

-- Schema version marker. The SQLite backend uses PRAGMA user_version; Postgres
-- uses this table. Its presence is the "schema exists" sentinel the backend
-- checks before applying this file. Baseline == the highest SQLite migration
-- reproduced above (0014).
CREATE TABLE IF NOT EXISTS schema_migrations (
    version int PRIMARY KEY,
    applied_at bigint
);

INSERT INTO schema_migrations (version, applied_at)
VALUES (14, 0)
ON CONFLICT (version) DO NOTHING;
