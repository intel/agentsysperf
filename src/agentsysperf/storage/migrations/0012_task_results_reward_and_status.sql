--=========================== begin_copyright_notice ============================
--
-- Copyright (C) 2026 Intel Corporation
--
-- SPDX-License-Identifier: Apache-2.0
--
--============================ end_copyright_notice =============================

-- Migration 0012 — record the reward and WHY a task failed.
--
-- Two gaps this closes, both of which turned real failures into silent zeros.
--
-- 1. ``reward``. run_driver has always passed a ``reward`` key into
--    store_task_result(); no column existed, so the INSERT dropped it. Every
--    scored benchmark (Terminal-Bench, SWE-bench, tau-bench) computes a reward
--    and none of it was ever persisted — ``passed`` alone cannot express a
--    partial-credit reward, and it forced the pass rate to be re-derived from
--    prose.
--
-- 2. ``status`` / ``error``. A pod that never became Ready was stored
--    identically to an agent that ran and got the wrong answer: passed=0. On one
--    10-task live-model run, 3 of 10 tasks failed in-pod runtime bootstrap
--    (no python3 / no pip in the task image) and burned the full 300s
--    image_ready_timeout without ever invoking the agent. That deflated the
--    reported pass rate from 5/7 of the tasks that STARTED to 5/10, and the only
--    discriminator available was the incidental "num_turns IS NULL AND
--    elapsed_s IS NULL".
--
-- ``status`` values in use:
--    'scored'    — the agent ran and the benchmark produced a verdict
--    'unscored'  — the agent ran but nothing scored it (see the swe_bench note)
--    'error'     — the task failed before or during the agent invocation
-- NULL means a pre-0012 row whose status was never recorded; readers must treat
-- NULL as unknown rather than assuming 'scored', or they re-introduce exactly
-- the conflation this migration removes.

ALTER TABLE task_results ADD COLUMN reward REAL;
ALTER TABLE task_results ADD COLUMN status TEXT;
ALTER TABLE task_results ADD COLUMN error TEXT;

-- Aggregate queries filter on status constantly ("pass rate among tasks that
-- started"), and it is low-cardinality, so the index earns its keep.
CREATE INDEX IF NOT EXISTS idx_task_status ON task_results(status);
