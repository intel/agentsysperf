#!/usr/bin/env bash
#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

# Put a run-streams driver on a worker node, changing nothing outside the login
# user's home directory.
#
#   FIXTURE=my_fixture.jsonl scripts/run-streams/bootstrap_node.sh worker1
#
# FIXTURE is the replay fixture you recorded, as a path inside this checkout: it is
# synced to the node with the repo and named in the run hint printed at the end.
# None ships with the repo (fixtures/ is a format placeholder).
#
# WHY A DRIVER PER NODE AT ALL
# The Docker/nerdctl backend is single-host by construction: every operation is a
# local subprocess (`docker info`, `compose up/exec`), admission reads this
# process's own `sched_getaffinity` and this host's `/proc/meminfo`, and the
# workers are `multiprocessing.Process` on the driver box. nerdctl cannot address
# a remote node either — its `-H/--host` is an alias for the *containerd socket
# path*, not a remote endpoint like Docker's `DOCKER_HOST=ssh://`. So a multinode
# container run is N single-node runs plus a host-aware merge, not one run that
# reaches out.
#
# WHAT THIS DELIBERATELY DOES NOT DO
# No apt, no root, no systemd, no new runtime. Installing `docker-ce` here would
# pull `containerd.io`. On a kubespray node containerd is a BINARY install at
# /usr/local/bin/containerd owned by no dpkg package, and where NRI balloons pin
# the pods (kubelet CPU Manager `none`) its /etc/containerd/config.toml carries
# `[plugins.'io.containerd.nri.v1.nri'] disable = false`. A package that replaces
# that file silently unpins every balloon. Add dockerd's
# docker0/DOCKER-USER/MASQUERADE rules on a Calico node and a containerd restart
# cycling every sandbox pool pod on the worker, and the cost of
# `apt install docker-ce` is the cluster.
#
# Python 3.12 is a hard requirement (>=3.12,<3.15: harbor and numpy publish no
# wheels below it) and a node's system Python may be older, so the interpreter is
# fetched as a standalone build under ~/.local via uv. `python3` on the node keeps
# pointing at the system interpreter.
#
# The only privileged thing the driver ever does is `sudo nerdctl` for the root
# containerd socket, which the shim already needs: the node must allow it through
# passwordless sudo (checked below).
set -euo pipefail

NODE="${1:?usage: FIXTURE=<recorded fixture> bootstrap_node.sh <node>}"
FIXTURE="${FIXTURE:?set FIXTURE to a replay fixture you recorded, as a path inside this checkout}"
REMOTE_DIR="${REMOTE_DIR:-Projects/agentsysperf}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

say() { printf '\n== %s\n' "$*"; }
die() { printf '\nABORT: %s\n' "$*" >&2; exit 1; }

say "1/6 preflight on $NODE"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$NODE" 'true' \
  || die "no passwordless ssh to $NODE"
ssh -o BatchMode=yes "$NODE" 'sudo -n true' \
  || die "no passwordless sudo on $NODE (needed for the root containerd socket)"
ssh -o BatchMode=yes "$NODE" 'command -v nerdctl >/dev/null' \
  || die "nerdctl absent on $NODE — this route has no fallback runtime"
# Egress, checked before spending a sync on a node that cannot install anything.
ssh -o BatchMode=yes "$NODE" \
  'curl -sfo /dev/null -m 15 https://pypi.org/simple/' \
  || die "$NODE cannot reach PyPI"

say "2/6 syncing the repo to $NODE:~/$REMOTE_DIR"
# Tight filter on purpose: docs/ is 563 MB and runs/ 231 MB, neither of which a
# driver reads. `harness/results/` is a published baseline corpus and is never
# touched. $FIXTURE must be inside the checkout — it is the LLM for a replay run.
ssh -o BatchMode=yes "$NODE" "mkdir -p ~/$REMOTE_DIR"
rsync -az --delete \
  --exclude='.venv/' --exclude='.git/' --exclude='docs/' --exclude='runs/' \
  --exclude='harness/results/' --exclude='__pycache__/' --exclude='*.pyc' \
  --exclude='build/' --exclude='*.egg-info/' --exclude='.pytest_cache/' \
  --exclude='*.log' --exclude='decks.tar.gz' \
  ./ "$NODE:$REMOTE_DIR/"

say "3/6 uv (standalone, into ~/.local — no root, no apt)"
ssh -o BatchMode=yes "$NODE" '
  set -e
  if ! [ -x "$HOME/.local/bin/uv" ]; then
    curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
  fi
  "$HOME/.local/bin/uv" --version
'

say "4/6 CPython 3.12 + venv + editable install"
# Serialised per node rather than backgrounded: a half-built venv that a later
# step reads is worse than a slow bootstrap, and the failure would surface as an
# import error inside a measured run.
ssh -o BatchMode=yes "$NODE" "
  set -e
  cd ~/$REMOTE_DIR
  export PATH=\"\$HOME/.local/bin:\$PATH\"
  uv python install 3.12
  uv venv --python 3.12 .venv
  uv pip install --python .venv/bin/python -e . 2>&1 | tail -3
"

say "5/6 verifying the driver and the nerdctl shim"
ssh -o BatchMode=yes "$NODE" "
  set -e
  cd ~/$REMOTE_DIR
  echo -n 'python:    '; .venv/bin/python --version
  echo -n 'cli:       '; .venv/bin/agentsysperf --help >/dev/null && echo ok
  echo -n 'shim:      '; PATH=\"\$PWD/scripts/nerdctl_shim:\$PATH\" docker --version
  echo -n 'capacity:  '; PATH=\"\$PWD/scripts/nerdctl_shim:\$PATH\" .venv/bin/python -c \
    'from agentsysperf.streams.orchestrator import _docker_capacity as c; print(c())'
"

say "6/6 done"
cat <<EOF

$NODE is ready. Run a ladder on it with:

  ssh $NODE 'cd ~/$REMOTE_DIR && PATH=\$PWD/scripts/nerdctl_shim:\$PATH \\
    AWS_EC2_METADATA_DISABLED=true LITELLM_LOCAL_MODEL_COST_MAP=True \\
    .venv/bin/agentsysperf run-streams \\
    --slots 4 --tasks fix-git --stream-multiple 1.0 \\
    --replay $FIXTURE \\
    --run-id mn_${NODE}_n4'

Then bring its rows home:

  scripts/run-streams/merge_stores.py $NODE

Use a run-id prefix that names the node. Nothing enforces it, and it is what keeps
the merge free of UNIQUE(run_id, span_id, layer) collisions.
EOF
