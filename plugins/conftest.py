#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The suite's fixtures, for the plugins' tests: the ``store`` fixtures, and the session
fixtures that give a test process its own temp directory and node lease."""
from agentsysperf.conftest import (  # noqa: F401
    _pg_admin,
    _private_node_lease,
    _private_temp_dirs,
    store,
    store_factory,
)
