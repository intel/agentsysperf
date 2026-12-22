#!/bin/bash
#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

# Start Langfuse for AgentSysPerf and create initial API keys.
#
# Usage:
#   cd <repo root>
#   export LANGFUSE_NEXTAUTH_SECRET=$(openssl rand -base64 32)   # once; keep both
#   export LANGFUSE_SALT=$(openssl rand -base64 32)              # stable (SALT hashes API keys)
#   export LANGFUSE_DB_PASSWORD=$(openssl rand -hex 32)          # once; goes into a URL, so hex
#   bash monitoring/langfuse/setup.sh
#
# Set LANGFUSE_PUBLIC_URL first if you reach Langfuse from another machine —
# docker-compose.yml passes it to NEXTAUTH_URL, which auth redirects depend on.
#
# After running, export the printed env vars to enable tracing:
#   export AGENTSYSPERF_LANGFUSE=1
#   export LANGFUSE_HOST=http://localhost:7862
#   export LANGFUSE_PUBLIC_KEY=pk-lf-...
#   export LANGFUSE_SECRET_KEY=sk-lf-...

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LANGFUSE_URL="${LANGFUSE_PUBLIC_URL:-http://localhost:7862}"

echo "=== Starting Langfuse on ${LANGFUSE_URL} ==="
docker compose -f "${SCRIPT_DIR}/docker-compose.yml" up -d

echo ""
echo "Waiting for Langfuse to be ready..."
for i in $(seq 1 30); do
    if curl -sf "${LANGFUSE_URL}/api/public/health" >/dev/null 2>&1; then
        echo "Langfuse is ready!"
        break
    fi
    if [ "$i" -eq 30 ]; then
        echo "WARNING: Langfuse did not become healthy in 30s. Check logs:"
        echo "  docker compose -f ${SCRIPT_DIR}/docker-compose.yml logs langfuse-web"
        exit 1
    fi
    sleep 1
done

echo ""
echo "=== Langfuse is running ==="
echo ""
echo "  UI:  ${LANGFUSE_URL}"
echo ""
echo "To connect AgentSysPerf, create a project + API keys in the Langfuse UI, then:"
echo ""
echo "  export AGENTSYSPERF_LANGFUSE=1"
echo "  export LANGFUSE_HOST=${LANGFUSE_URL}"
echo "  export LANGFUSE_PUBLIC_KEY=pk-lf-<from-langfuse-ui>"
echo "  export LANGFUSE_SECRET_KEY=sk-lf-<from-langfuse-ui>"
echo ""
echo "First-time setup: open ${LANGFUSE_URL} → create account → Settings → API Keys"
