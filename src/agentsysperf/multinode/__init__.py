#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Multi-node sweep support: group identity, node provenance, cross-node analysis.

The base layer of the multi-node sweep design. It
deliberately avoids a runtime orchestrator (no gRPC, no remote worker):
each node runs a complete self-contained sweep, and the coordinator aggregates
afterward. That works because ``SweepSpec`` normalizes the x-axis as
density = concurrency / vcpu_basis, and ``ReplayProxy`` hashes trial keys
identically across hosts — so independent per-node sweeps are already
comparable.

What this package adds is the part that was genuinely missing: **run identity**
(which sweeps belong to one experiment), **node provenance** (proof the nodes are
comparable), and **cross-node aggregation** (per-node knees side by side).
"""
from agentsysperf.multinode.node_identity import (
    CONFOUNDING_AXES,
    NodeIdentity,
    capture_node_identity,
    compare_nodes,
)
from agentsysperf.multinode.group import (
    SweepGroup,
    aggregate_group,
    register_group,
    register_node,
)

__all__ = [
    "NodeIdentity",
    "capture_node_identity",
    "compare_nodes",
    "CONFOUNDING_AXES",
    "SweepGroup",
    "register_group",
    "register_node",
    "aggregate_group",
]
