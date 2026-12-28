#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

# Containerized agentsysperf driver.
#
# Build context is the REPO ROOT, not this directory, and the build runs as root: k8s.io,
# the containerd namespace the kubelet reads, belongs to the rootful containerd.
#   sudo nerdctl -n k8s.io build --build-arg AGENTSYSPERF_SOURCE_REF="$(git describe --always --dirty --match 'v[0-9]*')" \
#     -f deploy/driver/Dockerfile -t agentsysperf-driver:2.0.1 .
# The tag is the chart's appVersion, which its image.tag defaults to; the source ref is
# the image's revision label and goes into every run's provenance (see the ARG below).
#
# WHAT THIS IMAGE IS FOR: running `agentsysperf run` as a Kubernetes Job — the agent
# loop, the LLM client and harbor all execute here, while task pods are reached over
# the sandbox-router's HTTP /execute.
#
# python:3.12-slim matches the project floor (>=3.12,<3.15) and the 3.12 the venv
# was built against. Debian-slim, not Alpine: harbor and litellm pull manylinux
# wheels, and musl would force source builds.
FROM python:3.12-slim

# PerfSpect shells out to these; without them it dies at `exec: "uname"`. lscpu is
# util-linux and ps is procps — neither is in the slim base. git is harbor's task
# registry; ca-certificates is TLS to the LLM endpoint and the registry.
#   NOTE: this is the driver's own dependency set. Task images bring their own, and
#   the injected pod runtime installs its server deps inside the task pod.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        git \
        procps \
        util-linux \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    # Hard rule, and it belongs in the image rather than every PodSpec: off EC2,
    # boto3 probes 169.254.169.254 on every call and times out at ~2.01 s, charged
    # to the `act` phase — which once inverted PhaseProfiler's verdict. Must be
    # exactly "true"; botocore ignores 1/yes.
    AWS_EC2_METADATA_DISABLED=true \
    # Same class of trap: without it every process that imports litellm fetches the
    # model-cost map from GitHub as it starts, inside whatever window that is; offline
    # the failed fetch leaves a retry thread running beside the measured tasks, and
    # online the map can change between two runs. True loads the packaged map.
    LITELLM_LOCAL_MODEL_COST_MAP=True \
    # The harbor CLI sends usage telemetry unless this is set to an off value. Every
    # `harbor run` the package launches already defaults it off; set here too so a
    # harbor invoked by hand inside the image behaves the same. Override to opt in.
    HARBOR_TELEMETRY=0 \
    # The store and harbor's task cache must land on a mounted volume; a container
    # filesystem is ephemeral, so both would vanish on pod exit. The Job overrides
    # these if it mounts elsewhere.
    AGENTSYSPERF_HOME=/work/agentsysperf \
    # HOME is the ONLY lever on harbor's task cache: harbor/constants.py hardcodes
    # `CACHE_DIR = Path("~/.cache/harbor").expanduser()` as a module-level constant —
    # there is no HARBOR_CACHE_DIR or equivalent (checked; the only *_cache_dir
    # settings in harbor are singularity-specific). Because it is expanded at import
    # time, HOME must be set before the process starts, which is why it lives here
    # and not in an entrypoint script.
    HOME=/work/home

# Dependencies first, as their own layer: they change far less often than the source,
# so editing src/agentsysperf/ does not re-resolve the dependency graph.
# requirements.txt (the repo's pip-audited lock) is a constraints file here: every
# package it pins is installed at that version, so the image ships the versions that
# were audited instead of whatever the floors in requirements-driver.txt resolve to on
# the day of the build. Packages the lock does not cover (the Kubernetes client, the
# agent-sandbox SDK, psycopg and their dependencies) still resolve from their floors.
# The base image's own pip (25.0.1 in python:3.12-slim) has published advisories, fixed
# by 26.2. It installs everything below and stays in the image, so upgrade it first.
# setuptools likewise: whichever copy the base image or a dependency brings stays in the
# image, and releases before 78.1.1 have published advisories. Nothing below pins it, so
# the floor set here holds.
RUN pip install --no-cache-dir --upgrade "pip>=26.2" "setuptools>=78.1.1"
COPY requirements.txt /tmp/requirements.txt
COPY deploy/driver/requirements-driver.txt /tmp/requirements-driver.txt
RUN pip install --no-cache-dir -r /tmp/requirements-driver.txt -c /tmp/requirements.txt

# Build in /src and delete it after installing, so the image ends up with EXACTLY ONE
# copy of the code. Keeping the source tree as WORKDIR is subtly wrong: the CWD is on
# sys.path, so `import agentsysperf` resolves to the source copy and shadows the
# installed package — which made `parents[3]` resolve to the source root instead of
# site-packages and sent the synthetic-workload lookup to the wrong place. Caught by
# the selfcheck below rather than at run time.
WORKDIR /src

# Only what the driver needs. Notably absent: harness/results/ (other people's
# baseline data), docs/, experiments/, and the repo's .venv. .dockerignore enforces
# the same so the context stays small.
COPY pyproject.toml README.md ./
COPY src/agentsysperf/ ./src/agentsysperf/
COPY plugins/intel/ ./plugins/intel/

# --no-deps because requirements-driver.txt is the curated set; a plain install would
# re-resolve pyproject and add back the core packages that list leaves out on purpose
# (analysis, plotting and deck generation; see its header). This registers the
# console script and the dist-info that makes the 8 measurement / 9 analyzer entry
# points discoverable — entry-point discovery is the reason this must be a real
# install and not a PYTHONPATH.
# plugins/intel registers the PerfSpect layer, which `intel-deep` selects. Its PowerPoint
# report stays unusable here: the image leaves out matplotlib and python-pptx.
RUN pip install --no-cache-dir --no-deps . ./plugins/intel

# synthetic_cpu's workloads are a RUNTIME asset, not baseline data. `harness/` is two
# different things under one name: `harness/results/` is other people's measurement
# data (never ship it), while `harness/scripts/` holds code the package loads. This
# was found the hard way — the first image built clean and then failed at run time
# with "workload script not found at site-packages/harness/scripts/synthetic_tasks.py".
#
# The destination is not arbitrary: SyntheticCpuAdapter resolves the script as
# `Path(__file__).resolve().parents[3] / "harness" / "scripts"` (the directory holding
# the package), which for an installed (non-editable) package is site-packages. Its own comment notes this
# resolution should go away when the workloads move under the package — until then
# the layout has to be reproduced. Single file, stdlib-only imports, so no siblings
# are needed.
ARG SITE_PACKAGES=/usr/local/lib/python3.12/site-packages
COPY harness/scripts/synthetic_tasks.py ${SITE_PACKAGES}/harness/scripts/synthetic_tasks.py

# No replay fixture is baked in: the repository ships only the format placeholder
# under fixtures/ (every lookup misses, and a miss is fatal), so a replay ladder mounts
# a fixture the operator recorded and names it in the chart's `streams.replay`.

# The source the image was built from (`git describe` on the build host — .git is not
# in the context), so a running pod can say which commit it is. run_driver records it
# as the run's source_ref, with the cluster contract's beside it as contract_source_ref
# when the two differ. `unknown` (built without the arg) is recorded as no ref at all.
ARG AGENTSYSPERF_SOURCE_REF=unknown
LABEL org.opencontainers.image.revision="${AGENTSYSPERF_SOURCE_REF}"
ENV AGENTSYSPERF_IMAGE_SOURCE_REF="${AGENTSYSPERF_SOURCE_REF}"

# One copy of the code only — see the WORKDIR /src note above. /work is a neutral CWD
# that the Job mounts a volume over, so nothing shadows site-packages.
WORKDIR /work
RUN rm -rf /src

# Fail the BUILD, not the first Job, if the image cannot do its job. Each of these
# has been a real failure mode: a missing dep, or an entry-point group that silently
# resolves to nothing.
RUN python -c "\
import agentsysperf; \
from importlib.metadata import entry_points; \
import agentsysperf.cli, agentsysperf.run_driver; \
import agentsysperf.benchmarks.environments.sandbox; \
import agentsysperf.benchmarks.harbor_adapter; \
import agentsysperf.agent_loops.litellm_terminal_loop; \
m = sorted(e.name for e in entry_points().select(group='agentsysperf.measurements')); \
a = sorted(e.name for e in entry_points().select(group='agentsysperf.analyzers')); \
assert len(m) >= 6, f'measurement entry points missing: {m}'; \
assert 'perfspect' in m, f'plugins/intel missing: {m}'; \
assert len(a) >= 9, f'analyzer entry points missing: {a}'; \
from agentsysperf.benchmarks.synthetic_cpu.adapter import _SYNTHETIC_SCRIPT as p; \
assert p.exists(), f'synthetic workloads missing at {p} — see the harness/scripts COPY'; \
from importlib.resources import files; \
d = sorted(f.name for f in files('agentsysperf').joinpath('data').iterdir()); \
assert {'clean_tasks_23.txt', 'tb2_screen.json'} <= set(d), f'packaged data missing: {d} — see [tool.setuptools.package-data]'; \
print('selfcheck OK: measurements', m); \
print('selfcheck OK: analyzers', a); \
print('selfcheck OK: synthetic workloads at', p); \
print('selfcheck OK: packaged data', d)"

# Runs as a non-root user, asp (10001:10001), which the charts' podSecurityContext names.
# Its HOME and work directories are its own, for the modes that mount no volume there;
# the rest of the image stays root-owned and read-only to it.
RUN groupadd --gid 10001 asp \
    && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /work/home \
        --shell /usr/sbin/nologin asp \
    && mkdir -p /work/home /work/harbor-home && chown -R 10001:10001 /work
USER 10001:10001
# No ENTRYPOINT wrapper: the Job supplies the full command, and a wrapper would hide
# which subcommand ran in `kubectl describe`.
CMD ["agentsysperf", "--help"]
