--=========================== begin_copyright_notice ============================
--
-- Copyright (C) 2026 Intel Corporation
--
-- SPDX-License-Identifier: Apache-2.0
--
--============================ end_copyright_notice =============================

-- Migration 0013 — environment_provisions: how each task environment was built.
--
-- Today the only stored trace of provisioning is ONE duration in `measurements`
-- under span id "<task>/admit/provision". The backend, the mode, the runtime, the
-- node, and — most damaging — whether that number is a measurement or an EXPIRED
-- DEADLINE are all discarded at the moment they are known. So the dashboard
-- reconstructs them from magnitude, and its own comments concede the pool-vs-image
-- discriminator does not work on the fastest backend measured (a 0.18 s nerdctl
-- provision is only ~2x the 84 ms pool-claim reference). This records what the
-- backend knew instead of inferring it later.
--
-- New TABLES, not new `runs` columns, for two independent reasons:
--
--   1. Mode is resolved PER TASK. `--sandbox-provision auto` is the CLI default and
--      resolves inside the per-task environment factory, so one run can legitimately
--      contain both pool and image provisions. A run-level column would record one
--      task's answer and silently attribute it to every task in the run.
--   2. `ALTER TABLE runs` is not safely repeatable here. The regression test
--      test_migration_adds_elapsed_s_to_v8_database rewinds a migrated store to
--      user_version = 8 WITHOUT dropping the columns later migrations added, so any
--      new ALTER on `runs` fails with "duplicate column name" on replay.
--
-- Additive DDL only (CREATE TABLE / CREATE INDEX) — no table rebuild, no embedded
-- BEGIN/COMMIT; the migration runner versions this atomically. Following the
-- sweep_groups precedent (migration 0010), these tables live ONLY here and are
-- deliberately not copied into schema.sql: fresh databases get them by running the
-- migration, so there is exactly one definition to keep correct.
--
-- ── The doctrine this schema exists to enforce ──────────────────────────────
--
-- A sub-step the backend CANNOT OBSERVE gets NO ROW. Never a zero. That keeps four
-- states structurally distinct, so no aggregate can average "unobservable" in as
-- "instant":
--
--   no row with that name  -> this backend cannot observe that sub-step
--   duration_us IS NULL    -> it happened; it was not timed
--   outcome = 'deadline'   -> it consumed its timeout and never finished
--   a number               -> measured, at the stated `resolution_us`
--
-- Corollary, binding on every writer: `duration_us` is NULLABLE and MUST be left
-- NULL when unknown. A failed provision whose wall clock was not captured stores
-- NULL, never 0 — the deadline rows are this table's entire reason to exist and a
-- 0 there would read as a free provision.
--
-- `warm_start` is an OBSERVATION, not the request flag: 1 means the execution
-- context demonstrably already existed (a pooled sandbox created before we asked
-- for it), 0 means it was created for this task, NULL means the backend genuinely
-- cannot say. A cached image that still yields a fresh container is warm_start = 0;
-- that story belongs to `mode`.
--
-- `op` is in the natural key from the start so teardown lands later as data rather
-- than as another migration.

CREATE TABLE IF NOT EXISTS environment_provisions (
    provision_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id              TEXT NOT NULL,
    task_id             TEXT,                    -- NULL for run-level/shared environments
    op                  TEXT NOT NULL DEFAULT 'provision'
                            CHECK (op IN ('provision', 'teardown')),
    attempt             INTEGER NOT NULL DEFAULT 1,

    -- Who built it, and how.
    backend             TEXT NOT NULL,           -- 'k8s_sandbox' | 'harbor' | ...
    mode                TEXT,                    -- 'pool' | 'image' | 'build' | 'prebuilt'
    warm_start          INTEGER CHECK (warm_start IN (0, 1)),   -- observed, see above
    runtime             TEXT,                    -- 'containerd' | 'docker' | 'nerdctl' | ...
    runtime_version     TEXT,
    runtime_binary      TEXT,                    -- resolved path; unmasks a shim

    -- What happened. 'deadline' is reserved for a genuine timeout and is NEVER
    -- inferred from which call raised: an auth failure out of a wait-for-ready
    -- helper is 'failed', with timeout_kind/timeout_s left NULL.
    outcome             TEXT NOT NULL CHECK (outcome IN ('ok', 'deadline', 'failed')),
    duration_us         INTEGER,                 -- NULL when not captured; never 0-for-unknown
    timeout_kind        TEXT,                    -- 'image_ready' | 'runtime_ready' | 'sandbox_ready'
    timeout_s           REAL,                    -- the deadline that expired
    error_kind          TEXT,                    -- exception class name
    error_text          TEXT,                    -- truncated message
    ready_gate          TEXT,                    -- what "ready" meant here

    -- Where it landed, and what it was asked for.
    node                TEXT,                    -- observed node; NULL when unknown
    image               TEXT,
    cpus_requested      REAL,
    memory_mb_requested INTEGER,

    -- Backend-specific extras. Written from a module-level ALLOW-LIST, never from
    -- dataclasses.asdict(config): the sandbox config carries a live router bearer
    -- token, and `agentsysperf export` publishes this table.
    payload             JSON NOT NULL,

    seq                 INTEGER,                 -- order within the run, when known
    schema_version      TEXT DEFAULT '0.1',

    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
);

-- The natural key, as an EXPRESSION index rather than an inline
-- UNIQUE(run_id, task_id, op, attempt). SQLite treats NULLs as distinct in a
-- unique index, and task_id is NULL for a run-level environment — so a plain
-- UNIQUE would never fire ON CONFLICT for those rows and a re-flush of the same
-- run would silently append a duplicate provision instead of updating it
-- (verified, not assumed). COALESCE collapses the NULL so the upsert works for
-- both row kinds. Writers must use this exact conflict target.
CREATE UNIQUE INDEX IF NOT EXISTS idx_provisions_key
    ON environment_provisions(run_id, COALESCE(task_id, ''), op, attempt);

CREATE INDEX IF NOT EXISTS idx_provisions_run ON environment_provisions(run_id);
CREATE INDEX IF NOT EXISTS idx_provisions_backend ON environment_provisions(backend, mode);

-- One row per sub-step the backend COULD ACTUALLY OBSERVE. `source` and
-- `resolution_us` are mandatory because a 1-second-quantised Kubernetes pod
-- condition and a monotonic driver clock are not comparable numbers, and a reader
-- who cannot tell them apart will compare them anyway. Kubernetes condition
-- timestamps are 1 s (resolution_us = 1000000) — coarser than an 84 ms pool claim,
-- which is precisely why every stage written today is 'driver_clock'.
CREATE TABLE IF NOT EXISTS environment_provision_stages (
    stage_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    provision_id  INTEGER NOT NULL,
    ordinal       INTEGER NOT NULL,              -- order within the provision
    name          TEXT NOT NULL,                 -- 'claim' | 'cr_create' | 'image_ready' | ...
    outcome       TEXT NOT NULL CHECK (outcome IN ('ok', 'deadline', 'failed')),
    duration_us   INTEGER,                       -- NULL = happened, not timed
    source        TEXT NOT NULL
                      CHECK (source IN ('driver_clock', 'k8s_condition',
                                        'containerd_event', 'runtime_api')),
    resolution_us INTEGER NOT NULL,              -- the clock's granularity
    attributes    JSON,
    UNIQUE (provision_id, name),
    FOREIGN KEY (provision_id) REFERENCES environment_provisions(provision_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_provision_stages ON environment_provision_stages(provision_id, ordinal);
