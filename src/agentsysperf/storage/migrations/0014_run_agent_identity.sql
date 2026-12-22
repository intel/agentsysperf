--=========================== begin_copyright_notice ============================
--
-- Copyright (C) 2026 Intel Corporation
--
-- SPDX-License-Identifier: Apache-2.0
--
--============================ end_copyright_notice =============================

-- Migration 0014 — the agent becomes a recorded parameter of a run.
--
-- ADR 0001 states the rule plainly: "the agent is a recorded parameter, never
-- implied by which file was run." That rule was **unimplemented in the schema.**
-- `runs` had 21 columns — run_id, hardware_sku, model, host_id, benchmark_id,
-- dataset_*, optimization_profile, numa_policy, ... — and not one of them named
-- the agent. Over all 83 runs in the reference store the metadata JSON carried no
-- agent key either, so two runs driven by different agents were indistinguishable
-- in the database. Nothing downstream could group, filter or refuse on it.
--
-- Why a column and not another JSON key: this is the axis a cross-machine or
-- cross-vendor comparison must hold constant, alongside hardware_sku and
-- benchmark_id, and those are columns for the same reason — "GROUP BY agent"
-- has to work without JSON extraction, and a reader has to be able to see at a
-- glance whether a comparison mixed agents.
--
-- agent_execution_locus is the second column because agent identity alone is not
-- enough to know what a row means:
--
--   'driver' — the agent loop runs in the AgentSysPerf process. Its CPU is on the
--              harness host, the five-phase breakdown (admit/retrieve/reason/
--              act/commit) is available, and per-turn spans exist.
--   'pod'    — the loop runs inside the task container (harbor's installed agents
--              npm/uv-install themselves and run as one opaque exec). reason and
--              act collapse into a single span, and the LLM client's CPU and
--              network traffic move into the pod.
--
-- Rows from the two are **not comparable**, and no amount of care downstream can
-- recover which one produced a row if it was not written down. Declared by the
-- invoker (AgentInvoker.execution_locus), never inferred from the agent's name.
--
-- Pure additive DDL — ALTER ... ADD COLUMN is safe on existing rows. Both columns
-- are NULL on every pre-0014 run, which correctly reads as "this run predates
-- agent provenance" rather than as any particular agent. They are deliberately
-- NOT backfilled: the 83 existing runs were all driven by the LiteLLM loop as far
-- as the code allowed, but "as far as the code allowed" is an inference, and
-- writing an inference into a provenance column is exactly what this migration
-- exists to stop.

ALTER TABLE runs ADD COLUMN agent TEXT;                  -- entry-point name: 'litellm', 'noop', ...
ALTER TABLE runs ADD COLUMN agent_execution_locus TEXT;  -- 'driver' | 'pod'

-- Comparisons group on (benchmark, agent, hardware): the index mirrors how the
-- read side actually filters, so adding agent to a query does not cost a scan.
CREATE INDEX IF NOT EXISTS idx_runs_agent ON runs(agent, agent_execution_locus);
