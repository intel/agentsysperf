#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Which build and image a stored run names, read the same way by every reader.

``runs.metadata.provenance`` (run_driver._provenance) names the running driver: its
``source_ref`` is the ref the image was built from, its ``driver_image`` the image the
chart ran, and ``contract_source_ref`` / ``contract_driver_image`` are the cluster
contract's, kept only where they differ from those. Before 2.0.0rc5 ``source_ref`` was
the contract's, and the running image's ref was kept beside it as ``image_source_ref``
when the two differed; such a record reads here in the current terms.

``driver_image`` is the running image only where the chart that rendered the Job passed
it (chart_sets_driver_image). Under an older chart, or a Job no chart rendered, the
driver's AGENTSYSPERF_DRIVER_IMAGE is the contract's (envFrom), whatever image ran: the
driver keeps it as ``contract_driver_image``, and a record from before 2.0.0rc5 that
stored it as ``driver_image`` reads so too.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Mapping, Optional

#: The first agentsysperf-driver chart that sets AGENTSYSPERF_DRIVER_IMAGE to the image its
#: container runs (deploy/chart/templates/job.yaml). Charts up to 0.2.3 (2.0.0rc4) pass
#: only the contract's, through envFrom.
_CHART = "agentsysperf-driver-"
_FIRST_CHART_SETTING_IMAGE = (0, 2, 4)
_VERSION = re.compile(r"(\d+)\.(\d+)\.(\d+)")


def chart_sets_driver_image(chart: Optional[str]) -> bool:
    """Whether the chart ``<name>-<version>`` (AGENTSYSPERF_CHART, a run's ``chart``) set
    AGENTSYSPERF_DRIVER_IMAGE to the image its container runs. False for an older chart,
    one of another name, and a Job no chart rendered (no ``chart``)."""
    m = _VERSION.match(chart, len(_CHART)) if chart and chart.startswith(_CHART) else None
    return bool(m) and tuple(map(int, m.groups())) >= _FIRST_CHART_SETTING_IMAGE


def built_from(provenance: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """``source_ref``, ``contract_source_ref``, ``driver_image`` and
    ``contract_driver_image`` of a run's provenance; None where not recorded."""
    p = provenance or {}
    if p.get("image_source_ref"):   # before 2.0.0rc5: source_ref is the contract's
        source, contract = p["image_source_ref"], p.get("source_ref")
    else:
        source, contract = p.get("source_ref"), p.get("contract_source_ref")
    if chart_sets_driver_image(p.get("chart")):
        image, contract_image = p.get("driver_image"), p.get("contract_driver_image")
    else:   # the stored image is the contract's (envFrom), not what ran
        image, contract_image = None, p.get("contract_driver_image") or p.get("driver_image")
    return {"source_ref": source, "contract_source_ref": contract,
            "driver_image": image, "contract_driver_image": contract_image}
