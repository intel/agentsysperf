#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""``vllm_serving`` measurement layer: GET-only vLLM ``/metrics`` (+ DCGM) windows.

- :mod:`.scrape` — stdlib-only parser, snapshots, window maths and the bracket tool
  (runnable as one file: ``python3 -I scrape.py --vllm name=URL --out w.json -- cmd``)
- :mod:`.exposition` — the package name for the Prometheus text parser
- :mod:`.probe` — :class:`VllmServingMeasurement`, the ``Measurement`` plugin
- ``python -m agentsysperf.measurements.vllm_serving`` — the bracket tool

Payload schema: ``vllm-serving-window/v1`` (see :func:`.scrape.serving_window`).
"""

from .probe import VllmServingMeasurement

__all__ = ["VllmServingMeasurement"]
