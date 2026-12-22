#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Bracket tool: ``python -m agentsysperf.measurements.vllm_serving --vllm name=URL
[--vllm …] [--dcgm URL --dcgm-pod REGEX | --dcgm-gpu 0,1] [--sample 1.0]
[--max-time 10] [--require-idle] --out window.json -- <command …>``."""

import sys

from .scrape import main

if __name__ == "__main__":
    sys.exit(main())
