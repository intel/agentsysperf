#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Launching a run from the dashboard (proof of concept).

Deliberately free of any Streamlit import so the same seam serves the eventual
in-pod HTTP service: :mod:`agentsysperf.launch.launcher` is callable from a web
request, a test, or a shell. Rendering lives in
``src/agentsysperf/dashboard/launch_views.py``.
"""
