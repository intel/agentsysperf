#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The notice every dashboard shows: the UIs are a reference implementation.

The supported product is the command-line tool. The Streamlit apps
(``multinode_demo.py``, ``demo_app.py``, ``live_dashboard.py``) have no login,
roles or session identity, so each one says so at the top of every page, in
the words the chart, the READMEs and the release notes use.
"""

REFERENCE_NOTICE = (
    "The AgentSysPerf dashboard is a sample UI provided for demonstration and "
    "evaluation. It is not part of the supported AgentSysPerf product, which is the "
    "command-line tool. It has no authentication of its own and is not intended for "
    "production use. If you deploy it, you are responsible for securing it, for "
    "example behind ingress-nginx basic-auth or your platform's gateway, and for "
    "restricting network access."
)


def show_reference_notice(st) -> None:
    """Draw the notice at the current position of the Streamlit page *st*."""
    st.warning(f"**Reference implementation only.** {REFERENCE_NOTICE}")
