#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Shared exceptions for AgentSysPerf result-store backends.

A backend-neutral error type so callers can catch storage failures without
depending on the driver's exception hierarchy (``psycopg.Error``). The
Postgres backend raises this at its connection
boundary so a missing driver or an unreachable server fails loud with a
clear message.
"""

from __future__ import annotations


class StoreError(Exception):
    """A result-store backend failed (missing driver, connection, or query)."""
