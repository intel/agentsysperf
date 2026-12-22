--=========================== begin_copyright_notice ============================
--
-- Copyright (C) 2026 Intel Corporation
--
-- SPDX-License-Identifier: Apache-2.0
--
--============================ end_copyright_notice =============================

-- Migration 0010 — sweep_groups: multi-node run identity (multi-node Xeon design).
--
-- A "multi-node experiment" was previously unrepresentable. `runs.host_id`
-- (migration 0004) is a single scalar populated from socket.gethostname(), so
-- one run = one host, and `sweeps` groups the density cells of ONE node's
-- ladder. Nothing sat above that to say "these N sweeps are the same experiment
-- run on different boxes".
--
-- The group therefore attaches to `sweeps`, NOT to `runs`: sweeps already own
-- the per-node ladder (vcpu_basis, numa_policy, replay_fixture), so grouping at
-- the run level would duplicate that relationship one layer too low.
--
--   sweep_groups  1 ──── N  sweeps  1 ──── N  sweep_points  1 ──── 1  runs
--   (experiment)            (one node)        (density cell)
--
-- sweep_group_nodes is NOT optional bookkeeping. Without per-node kernel /
-- microcode / governor / THP provenance, an apparent "SKU difference" in a
-- cross-node knee comparison may actually be a config difference, and the whole
-- comparison is confounded. Storing it is what makes the comparison defensible.
--
-- Additive DDL only (CREATE TABLE + ALTER ... ADD COLUMN) — no table rebuild, so
-- no embedded BEGIN/COMMIT and no FK churn; the migration runner versions this
-- atomically. sweep_group_id is a plain indexed column, not a FK: a sweep may be
-- written before its group row exists (node finishes before the coordinator
-- registers the group), and a sweep insert must never fail on a missing group.

CREATE TABLE IF NOT EXISTS sweep_groups (
    group_id   TEXT PRIMARY KEY,       -- e.g. "mngrp-20260731-density"
    label      TEXT,                   -- human name for the experiment
    scenario   TEXT,                   -- 's1_density' | 's2_oversubscription' | 's3_pipeline'
    created_at INTEGER NOT NULL,
    spec_json  JSON,                   -- the SweepSpec shared by every node
    metadata   JSON
);

-- One row per participating node: the provenance that proves nodes are
-- comparable. platform_json is a serialized PlatformInfo (detect_platform()).
CREATE TABLE IF NOT EXISTS sweep_group_nodes (
    group_id      TEXT NOT NULL,
    host_id       TEXT NOT NULL,       -- hostname, matches runs.host_id
    sweep_id      TEXT,                -- this node's sweep, once it exists
    platform_json JSON,                -- serialized PlatformInfo
    cpu_model     TEXT,
    physical_cores INTEGER,
    logical_cpus  INTEGER,
    numa_nodes    INTEGER,
    mem_total_mb  INTEGER,
    kernel        TEXT,                -- uname -r
    microcode     TEXT,                -- /proc/cpuinfo microcode
    governor      TEXT,                -- scaling_governor (may be mixed)
    thp           TEXT,                -- transparent_hugepage/enabled
    captured_at   INTEGER,
    metadata      JSON,
    PRIMARY KEY (group_id, host_id),
    FOREIGN KEY (group_id) REFERENCES sweep_groups(group_id) ON DELETE CASCADE
);

-- Link an existing per-node sweep up to its group.
ALTER TABLE sweeps ADD COLUMN sweep_group_id TEXT;
ALTER TABLE sweeps ADD COLUMN host_id TEXT;        -- which node produced this sweep

CREATE INDEX IF NOT EXISTS idx_sweeps_group ON sweeps(sweep_group_id);
CREATE INDEX IF NOT EXISTS idx_sweep_group_nodes_host ON sweep_group_nodes(host_id);
