#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

# Containerized agentsysperf DASHBOARD (the Streamlit multinode demo).
#
# Build context is the REPO ROOT, not this directory, and the build runs as root: k8s.io,
# the containerd namespace the kubelet reads, belongs to the rootful containerd.
#   sudo nerdctl -n k8s.io build --build-arg AGENTSYSPERF_SOURCE_REF="$(git describe --always --dirty --match 'v[0-9]*')" \
#     -f deploy/dashboard/Dockerfile -t agentsysperf-dashboard:2.0.0 .
# The tag is the dashboard chart's appVersion, which its image.tag defaults to.
#
# WHAT THIS IMAGE IS FOR: serving `streamlit run multinode_demo.py` — the read-side
# dashboard that renders the store the driver Job wrote to. It does NOT run agents,
# task pods or synthetic workloads; it opens $AGENTSYSPERF_HOME and draws it. That is
# why it needs pandas/plotly/streamlit (which the driver dropped) but not the driver's
# synthetic-workload asset.
#
# python:3.12-slim: identical base to deploy/driver/Dockerfile — same project floor
# (>=3.12,<3.15), same reason (harbor/litellm ship manylinux wheels; musl would force
# source builds). Keeping the base identical means the two images share layers.
FROM python:3.12-slim

# Same shell-outs as the driver: platform.detect_platform() / preflight.SystemCheck()
# run lscpu (util-linux) and ps (procps), neither in the slim base; ca-certificates is
# TLS to the Langfuse API the "Recent Traces" panel calls; git is harbor's task
# registry, pulled in transitively by the benchmarks package the dashboard imports.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        git \
        procps \
        util-linux \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    # Same hard rule as the driver: off EC2, boto3 probes 169.254.169.254 on every
    # call and times out at ~2.01 s. The dashboard's Reason-phase views read litellm
    # code paths, so the trap is reachable here too. Must be exactly "true".
    AWS_EC2_METADATA_DISABLED=true \
    # As in the driver: litellm loads its packaged model-cost map instead of fetching
    # one from GitHub each time a process imports it.
    LITELLM_LOCAL_MODEL_COST_MAP=True \
    # Streamlit sends usage statistics unless told not to. The chart passes
    # --browser.gatherUsageStats false; this is the same switch for every `streamlit`
    # command in the image, the default CMD and a hand-run container included.
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    # Headless on 0.0.0.0, Streamlit 1.66.1 sends a GET to checkip.amazonaws.com at
    # start-up for the "External URL" line of its welcome banner. Hiding the banner (a
    # hidden option, valid as flag and variable) skips the lookup; the chart passes
    # --logger.hideWelcomeMessage true.
    STREAMLIT_LOGGER_HIDE_WELCOME_MESSAGE=true \
    # An uncaught exception shows its type and a generic message in the browser, not the
    # message or the traceback: remote users get no internal details. The full
    # traceback still goes to the container log. The chart passes the same flag; pass
    # --client.showErrorDetails full to a hand-run container to debug in the browser.
    STREAMLIT_CLIENT_SHOW_ERROR_DETAILS=type \
    # The dashboard READS the same store the driver WROTE, over the PostgreSQL DSN
    # (AGENTSYSPERF_STORE_URL). $AGENTSYSPERF_HOME here is just scratch/artifacts; the
    # chart overrides it if it mounts
    # elsewhere. The container filesystem is ephemeral — the data must be on a volume.
    AGENTSYSPERF_HOME=/work/agentsysperf \
    # HOME is set for the same reason as the driver: harbor/constants.py expands
    # `~/.cache/harbor` at import time, and the benchmarks package the dashboard
    # imports pulls harbor in, so HOME must exist before the process starts.
    HOME=/work/home

# Dependencies first, as their own layer (they change far less than the source). BOTH
# files are copied because requirements-dashboard.txt does `-r requirements-driver.txt`
# — the relative ref resolves against the file's own dir, so they must sit together.
# The repo's pip-audited lock constrains every package it pins, as in the driver image
# (see the note there); streamlit, plotly and the other dashboard-only packages are not
# in it and resolve from their floors.
# The base image's own pip (25.0.1 in python:3.12-slim) has published advisories, fixed
# by 26.2. It installs everything below and stays in the image, so upgrade it first.
# setuptools likewise: whichever copy the base image or a dependency brings stays in the
# image, and releases before 78.1.1 have published advisories. Nothing below pins it, so
# the floor set here holds.
RUN pip install --no-cache-dir --upgrade "pip>=26.2" "setuptools>=78.1.1"
COPY requirements.txt /tmp/requirements.txt
COPY deploy/driver/requirements-driver.txt /tmp/requirements-driver.txt
COPY deploy/dashboard/requirements-dashboard.txt /tmp/requirements-dashboard.txt
RUN pip install --no-cache-dir -r /tmp/requirements-dashboard.txt -c /tmp/requirements.txt

# Build in /src and delete it after installing, so the image ends up with EXACTLY ONE
# copy of the code (same rationale as the driver: the CWD is on sys.path, and a source
# tree left as WORKDIR would shadow the installed package). The dashboard's own
# `sys.path.insert(0, <multinode_demo.py's dir>)` is why the final WORKDIR (/app) must
# hold no agentsysperf/ or src/ tree — see the WORKDIR /app note below.
WORKDIR /src
COPY pyproject.toml README.md ./
COPY src/agentsysperf/ ./src/agentsysperf/

# --no-deps because requirements-dashboard.txt is the curated set; a plain install
# would re-resolve pyproject and add back the core packages it leaves out on purpose
# (see requirements-driver.txt's header). This is
# also what registers the dist-info the dashboard's entry-point lookups read.
RUN pip install --no-cache-dir --no-deps .

# Runtime assets the Launch page resolves relative to the installed package
# (site-packages): launcher.py wants scripts/asp_launch.sh, and the smoke preset's
# SyntheticCpuAdapter wants harness/scripts/synthetic_tasks.py — same layout as the driver.
ARG SITE_PACKAGES=/usr/local/lib/python3.12/site-packages
COPY harness/scripts/synthetic_tasks.py ${SITE_PACKAGES}/harness/scripts/synthetic_tasks.py
COPY --chmod=0755 scripts/asp_launch.sh ${SITE_PACKAGES}/scripts/asp_launch.sh

# The Launch page's cluster demos render the driver chart with `helm template` — the same
# chart and presets a user installs — and create only the Job, so a demo run cannot
# drift from a chart run. helm is pinned by version AND checksum.
ARG HELM_VERSION=v3.22.1
ARG HELM_SHA256=896cf63684a42a723d61c980369d6e588330927deb13676ca0d85006dd6da0ea
RUN python -c "\
import hashlib, io, tarfile, urllib.request; \
url = 'https://get.helm.sh/helm-${HELM_VERSION}-linux-amd64.tar.gz'; \
data = urllib.request.urlopen(url, timeout=120).read(); \
assert hashlib.sha256(data).hexdigest() == '${HELM_SHA256}', 'helm checksum mismatch'; \
member = tarfile.open(fileobj=io.BytesIO(data)).extractfile('linux-amd64/helm'); \
open('/usr/local/bin/helm', 'wb').write(member.read())" \
    && chmod 0755 /usr/local/bin/helm && helm version --short
COPY deploy/chart/ /opt/agentsysperf/chart/
ENV AGENTSYSPERF_CHART_DIR=/opt/agentsysperf/chart

# /app holds ONLY the script streamlit runs. It must NOT be the mounted data dir
# (/work) — a volume there would hide multinode_demo.py — and must NOT contain an
# agentsysperf/ or src/ tree, or the script's `sys.path.insert(0, <its dir>)` would shadow the
# installed package (the failure the driver's WORKDIR note describes).
WORKDIR /app
COPY multinode_demo.py ./
RUN rm -rf /src

# Fail the BUILD, not the first request, if the image cannot render. py_compile the
# entry script (importing it would boot Streamlit) and import every module the
# dashboard reaches, so a missing dep is caught here.
RUN python -c "\
import py_compile, pathlib; \
py_compile.compile('multinode_demo.py', doraise=True); \
assert pathlib.Path('multinode_demo.py').exists(); \
import streamlit, plotly.graph_objects, pandas; \
import agentsysperf, agentsysperf.platform, agentsysperf.preflight, agentsysperf.protocols; \
import agentsysperf.storage.postgres_store, agentsysperf.dashboard_data; \
import agentsysperf.dashboard.scaling_views, agentsysperf.dashboard.launch_views, agentsysperf.dashboard.inference_split_views; \
import agentsysperf.analyzers.phase_profiler, agentsysperf.analyzers.network, agentsysperf.analyzers.memory_bandwidth; \
import agentsysperf.analyzers.task_signature; \
import agentsysperf.multinode.remote_facts, agentsysperf.multinode.perfspect_summary; \
import agentsysperf.benchmarks.vllm_inference; \
import agentsysperf.launch.launcher as L; import agentsysperf.launch.k8s_jobs; \
assert pathlib.Path('/opt/agentsysperf/chart/presets/streams-replay.yaml').exists(), 'driver chart missing — see the chart COPY'; \
from agentsysperf.benchmarks.synthetic_cpu.adapter import _SYNTHETIC_SCRIPT as s; \
w = L.wrapper_path(); \
assert w.exists(), f'launch wrapper missing at {w} — see the scripts COPY'; \
assert s.exists(), f'synthetic workloads missing at {s} — see the harness/scripts COPY'; \
print('selfcheck OK: dashboard imports resolve, multinode_demo.py compiles'); \
print('selfcheck OK: launch wrapper at', w, '| synthetic workloads at', s)"

# The source the image was built from (`git describe` on the build host; .git is not in
# the context), as in the driver image, so `nerdctl image inspect` and a running pod's
# env say which commit a dashboard serves. Last, so a new commit rebuilds no layer above.
ARG AGENTSYSPERF_SOURCE_REF=unknown
LABEL org.opencontainers.image.revision="${AGENTSYSPERF_SOURCE_REF}"
ENV AGENTSYSPERF_IMAGE_SOURCE_REF="${AGENTSYSPERF_SOURCE_REF}"

# 7870 matches the port the toolkit chart advertises; 0.0.0.0 so the pod is reachable
# and headless so Streamlit does not try to open a browser or prompt for an email. Like
# the driver, there is no ENTRYPOINT wrapper: the chart supplies its own full command
# (its own --server.port / --server.baseUrlPath) and overrides this default wholesale.
# Runs as a non-root user, asp (10001:10001), which the charts' podSecurityContext names.
# Its HOME and work directories are its own, for the modes that mount no volume there;
# the rest of the image stays root-owned and read-only to it.
RUN groupadd --gid 10001 asp \
    && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /work/home \
        --shell /usr/sbin/nologin asp \
    && mkdir -p /work/home /work/agentsysperf && chown -R 10001:10001 /work
USER 10001:10001
EXPOSE 7870
CMD ["streamlit", "run", "multinode_demo.py", \
     "--server.port", "7870", \
     "--server.address", "0.0.0.0", \
     "--server.headless", "true"]
