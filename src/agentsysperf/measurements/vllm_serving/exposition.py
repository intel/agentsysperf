#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Prometheus text exposition (0.0.4) parser, standard library only.

The implementation lives in :mod:`.scrape` so that ``scrape.py`` stays runnable as
a single file (``python3 -I scrape.py``, where no sibling module is importable);
this module is the package's stable name for it.
"""

from .scrape import Sample, Snapshot, parse, parse_types

__all__ = ["Sample", "Snapshot", "parse", "parse_types"]
