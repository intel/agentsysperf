#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""One version, stated the same way everywhere a release states it.

``pyproject.toml``'s ``version`` is the source. The installed distribution has to report
it, because run provenance reads the distribution (``run_driver._run_metadata`` writes
``agentsysperf_version``), so a stale install stamps every run with the wrong build. Both
charts name it as their ``appVersion`` and keep a SemVer 2 chart ``version`` of their
own, and ``CHANGELOG.md`` leads with its entry.

Run: python -m pytest src/agentsysperf/test_release_metadata.py -q
"""

import re
import tomllib
from importlib.metadata import version as dist_version
from pathlib import Path

import pytest
import yaml

import agentsysperf

REPO_ROOT = Path(agentsysperf.__file__).resolve().parents[2]

checkout_only = pytest.mark.skipif(
    not (REPO_ROOT / "pyproject.toml").exists(),
    reason="agentsysperf is imported from an installed package, not a checkout",
)

# semver.org's grammar without build metadata: Helm puts the chart version into the
# helm.sh/chart label, and a label value cannot carry '+'.
_SEMVER = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(-[0-9A-Za-z-]+(\.[0-9A-Za-z-]+)*)?$")


def _project_version() -> str:
    return tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"]["version"]


@checkout_only
def test_the_installed_distribution_is_this_checkout():
    assert dist_version("agentsysperf") == _project_version(), (
        "the installed agentsysperf is not this checkout's version: pip install -e . --no-deps"
    )


def test_a_run_records_the_installed_version():
    from agentsysperf.run_driver import RunConfig, _run_metadata

    meta = _run_metadata(RunConfig(benchmark="synthetic_cpu"), 0)
    assert meta["agentsysperf_version"] == dist_version("agentsysperf")


@checkout_only
@pytest.mark.parametrize("chart", ["deploy/chart", "deploy/dashboard/chart"])
def test_each_chart_names_the_package_version(chart):
    meta = yaml.safe_load((REPO_ROOT / chart / "Chart.yaml").read_text())
    assert meta["appVersion"] == _project_version()
    assert _SEMVER.match(str(meta["version"])), f"{chart}: chart version {meta['version']!r} is not SemVer 2"


@checkout_only
def test_the_changelog_leads_with_this_version():
    first = re.search(r"^## (\S+)", (REPO_ROOT / "CHANGELOG.md").read_text(), re.M)
    assert first is not None and first.group(1) == _project_version(), (
        f"CHANGELOG.md's newest entry is {first and first.group(1)!r}, not {_project_version()!r}"
    )


#: Every place that tells someone how to build an image.
_BUILD_DOCS = ("docs/KUBERNETES.md", "docs/TOOLKIT_ONBOARDING.md", "deploy/dashboard/README.md",
               "deploy/driver/Dockerfile", "deploy/dashboard/Dockerfile", "deploy/chart/values.yaml")
_BUILD = re.compile(r"\bnerdctl\b.*\bbuild\b.*-f\s+deploy/\S+/Dockerfile")


def _build_commands(text: str) -> list:
    """Each image build command in ``text``, comment marks dropped and continuations joined."""
    lines = (re.sub(r"^\s*#\s?", "", line) for line in text.splitlines())
    joined = re.sub(r"\\\n\s*", " ", "\n".join(lines))
    return [line.strip() for line in joined.splitlines() if _BUILD.search(line)]


@checkout_only
@pytest.mark.parametrize("doc", _BUILD_DOCS)
def test_every_documented_image_build_records_its_source_and_tags_this_version(doc):
    """As documented, an image was built without the source ref (its revision read
    `unknown`), with a nerdctl that needs root for the kubelet's namespace and failed
    without it, and under `:dev`, a tag another build already held on a shared node."""
    commands = _build_commands((REPO_ROOT / doc).read_text())
    assert commands, f"{doc}: no image build command found"
    for cmd in commands:
        assert cmd.startswith("sudo nerdctl -n k8s.io build "), cmd
        # Release tags only: `git describe` alone names the nearest annotated tag, which in a
        # clone with an archive tag named the build after the archive tag.
        assert ("--build-arg AGENTSYSPERF_SOURCE_REF="
                "\"$(git describe --always --dirty --match 'v[0-9]*')\"") in cmd, cmd
        (tag,) = re.findall(r"-t\s+\S+?:(\S+)", cmd)
        assert re.match(r"\d", tag) and _project_version().startswith(tag), (
            f"{doc}: tag {tag!r} is not this release's version {_project_version()!r}: {cmd}")
