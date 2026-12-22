#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""What both container images put in their environment.

Docker cannot run on every host the suite runs on, so these read the Dockerfiles: the
ENV values that keep network calls nobody asked for out of a measured run have to be in
the image, where a hand-run container gets them too, not only in a chart's PodSpec.

Run: python -m pytest src/agentsysperf/test_image_env.py -q
"""

import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

import agentsysperf

REPO_ROOT = Path(agentsysperf.__file__).resolve().parents[2]
IMAGES = ("deploy/driver/Dockerfile", "deploy/dashboard/Dockerfile")

pytestmark = pytest.mark.skipif(
    not all((REPO_ROOT / image).exists() for image in IMAGES),
    reason="agentsysperf is imported from an installed package, not a checkout",
)


def _image_env(dockerfile: str) -> dict:
    """Every ``ENV key=value`` in *dockerfile*. Docker drops comment lines inside a
    continued instruction, so they are dropped before the continuations are joined."""
    lines = [ln for ln in (REPO_ROOT / dockerfile).read_text().splitlines()
             if not ln.lstrip().startswith("#")]
    env = {}
    for instruction in re.sub(r"\\\n", " ", "\n".join(lines)).splitlines():
        if instruction.startswith("ENV "):
            env.update(word.split("=", 1) for word in shlex.split(instruction[4:]))
    return env


@pytest.mark.parametrize("dockerfile", IMAGES)
def test_both_images_keep_cloud_and_cost_map_probes_out_of_the_run(dockerfile):
    env = _image_env(dockerfile)
    # botocore honours only the literal "true"; litellm compares with "true" ignoring case.
    assert env.get("AWS_EC2_METADATA_DISABLED") == "true"
    assert env.get("LITELLM_LOCAL_MODEL_COST_MAP", "").lower() == "true"


def test_the_dashboard_image_turns_streamlit_usage_statistics_off():
    """The chart passes the flag; the image's own CMD did not, so a bare container sent
    usage statistics. Streamlit's `config show` proves it reads the variable's name."""
    env = _image_env("deploy/dashboard/Dockerfile")
    assert env.get("STREAMLIT_BROWSER_GATHER_USAGE_STATS") == "false"

    pytest.importorskip("streamlit")
    shown = subprocess.run(
        [sys.executable, "-m", "streamlit", "config", "show"], capture_output=True, text=True,
        timeout=120, env={**os.environ, "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false"},
    )
    assert shown.returncode == 0, shown.stderr
    assert re.search(r"^gatherUsageStats = false$", shown.stdout, re.M), shown.stdout[-2000:]
