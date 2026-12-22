--=========================== begin_copyright_notice ============================
--
-- Copyright (C) 2026 Intel Corporation
--
-- SPDX-License-Identifier: Apache-2.0
--
--============================ end_copyright_notice =============================

-- Migration 0011 — dataset provenance on runs.
--
-- Until now a run recorded WHAT was measured (benchmark_id, task ids) and WHERE
-- (host_id, hardware_sku), but not WHICH corpus the tasks came from. That was
-- survivable while exactly one dataset existed. It is not survivable now that
-- the loader is registry-agnostic: `terminal-bench/terminal-bench-2@1` and
-- `@latest` are different task sets under the same benchmark_id and the same
-- task names, so two runs would look comparable when they are not.
--
-- dataset_resolved_ref is the pin, not the request: for a package dataset it is
-- the sha256 content hash over the sorted task-digest set, so it identifies the
-- corpus even when the human-facing tag (`latest`, `1`) later moves.
--
-- Refusals are counted, not just implied by a lower task total: a run over 89
-- admitted tasks and a run over 89 admitted tasks with 286 refused are the same
-- number of rows and completely different claims. The per-reason counts live in
-- the metadata JSON blob (`dataset_tasks_skipped`); this column is the total, so
-- SQL can filter on "did this run refuse anything" without JSON extraction.
--
-- Pure additive DDL — no BEGIN/COMMIT needed (the runner versions it
-- atomically); ALTER ... ADD COLUMN is safe on existing rows (new columns are
-- NULL, which correctly reads as "this run predates dataset provenance").

ALTER TABLE runs ADD COLUMN dataset_name TEXT;          -- "terminal-bench/terminal-bench-2"
ALTER TABLE runs ADD COLUMN dataset_ref TEXT;           -- as requested: "1", "latest", NULL
ALTER TABLE runs ADD COLUMN dataset_resolved_ref TEXT;  -- as pinned: "sha256:..." or a version
ALTER TABLE runs ADD COLUMN dataset_tasks_skipped INTEGER;  -- tasks refused at admission

CREATE INDEX IF NOT EXISTS idx_runs_dataset ON runs(dataset_name, dataset_resolved_ref);
