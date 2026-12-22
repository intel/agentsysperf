#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""No shipped command sends a key through a port-forward on a fixed local port.

``kubectl port-forward svc/x 4000:4000`` with 127.0.0.1:4000 already taken does not fail:
kubectl binds only ``[::1]:4000`` and says so on stdout. A ``curl http://127.0.0.1:4000``
carrying the gateway's bearer key then hands the key to whatever listens there, and its
answer reads as the gateway's. The tb2-gateway preset's command did exactly that on a
host where a litellm proxy held port 4000. With ``--address 127.0.0.1`` kubectl fails
unless it binds that address, and with ``:4000`` it picks a free local port and prints it.

Run: python -m pytest src/agentsysperf/test_port_forward_docs.py -q
"""
from __future__ import annotations

import base64
import http.server
import json
import os
import re
import shutil
import subprocess
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PRESET = ROOT / "deploy" / "chart" / "presets" / "tb2-gateway.yaml"

#: Where a user copies commands from: the docs, the deploy tree (presets, manifests,
#: chart notes), the examples' and scripts' READMEs and shell scripts.
_GLOBS = ("README.md", "CHANGELOG.md", "docs/**/*.md", "deploy/**/*.md", "deploy/**/*.yaml",
          "deploy/**/*.txt", "deploy/**/*.tpl", "deploy/**/*.sh", "examples/**/*.md",
          "scripts/**/*.md", "scripts/**/*.sh", "config/**/*.yaml", "monitoring/**/*.md")
_KEY = re.compile(r"Bearer|API_KEY|api[_-]key|secret|token", re.I)
#: ``<local>:<remote>`` as a port-forward's port argument.
_FIXED_LOCAL = re.compile(r"(?<![\w.:/-])\d+:\d+(?![\w.:/-])")


def _shipped():
    seen = set()
    for pattern in _GLOBS:
        for path in sorted(ROOT.glob(pattern)):
            if path.is_file() and path not in seen:
                seen.add(path)
                yield path


def _port_forwards(lines):
    """``(line number, the command with its continuation lines, the lines around it)``."""
    for i, line in enumerate(lines):
        if "port-forward" not in line or "kubectl" not in line:
            continue
        j = i
        while j + 1 < len(lines) and lines[j].rstrip().endswith("\\"):
            j += 1
        yield i + 1, " ".join(lines[i:j + 1]), "\n".join(lines[max(0, i - 2):j + 6])


def test_no_shipped_command_port_forwards_a_fixed_local_port_next_to_a_key():
    offenders, checked = [], 0
    for path in _shipped():
        for lineno, command, around in _port_forwards(path.read_text(errors="replace").splitlines()):
            if not _KEY.search(around):
                continue
            checked += 1
            if _FIXED_LOCAL.search(command) or "--address 127.0.0.1" not in command:
                offenders.append(f"{path.relative_to(ROOT)}:{lineno}: {command.strip()}")
    assert not offenders, "\n".join(offenders)
    assert checked, "the tb2-gateway preset's models command is no longer found"


def _documented_command():
    """The preset's commented command, as the shell lines a reader copies: from the line
    naming the gateway's namespace and Service to the one that stops the port-forward."""
    text = PRESET.read_text().splitlines()
    start = next(i for i, line in enumerate(text) if line.startswith("#   gw_ns="))
    end = next(i for i in range(start, len(text)) if "kill $pf" in text[i])
    return "\n".join(line.lstrip("#")[3:] for line in text[start:end + 1])


class _Gateway(http.server.BaseHTTPRequestHandler):
    seen: list = []

    def do_GET(self):  # noqa: N802
        type(self).seen.append((self.path, self.headers.get("Authorization")))
        body = json.dumps({"data": [{"id": "test-model"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.mark.skipif(not (shutil.which("bash") and shutil.which("curl")),
                    reason="needs bash and curl")
@pytest.mark.parametrize("forwarded", [True, False])
def test_the_presets_models_command_sends_the_key_only_to_the_port_kubectl_printed(
        tmp_path, forwarded):
    """The documented command, run in bash with kubectl stubbed: the gateway stand-in on the
    port the stub prints gets the key, which never appears on curl's command line; when the
    port-forward prints no port, curl is not run at all."""
    _Gateway.seen = []
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Gateway)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    key = "sk-test-not-a-real-key"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    forwarding = (f'echo "Forwarding from 127.0.0.1:{server.server_port} -> 4000"; exec sleep 30'
                  if forwarded else 'echo "unable to listen on any of the requested ports" >&2; exit 1')
    kubectl_log = tmp_path / "kubectl-argv"
    (bin_dir / "kubectl").write_text(
        "#!/usr/bin/env bash\n"
        f'echo "$*" >> {kubectl_log}\n'
        f'case " $* " in\n  *" port-forward "*) {forwarding};;\n'
        f"  *\" get secret \"*) printf %s {base64.b64encode(key.encode()).decode()};;\nesac\n")
    argv_log = tmp_path / "curl-argv"
    (bin_dir / "curl").write_text(
        f'#!/usr/bin/env bash\nprintf "%s\\n" "$@" >> {argv_log}\nexec {shutil.which("curl")} "$@"\n')
    for stub in bin_dir.iterdir():
        stub.chmod(0o755)
    try:
        res = subprocess.run(["bash", "-c", _documented_command()], capture_output=True, text=True,
                             timeout=30, env={**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"})
    finally:
        server.shutdown()
        server.server_close()
    # The Intel Agent Toolkit's LiteLLM Service, named once on the recipe's first line.
    assert "-n litellm port-forward --address 127.0.0.1 svc/litellm :4000" in kubectl_log.read_text()
    if forwarded:
        assert "test-model" in res.stdout, res.stderr
        assert _Gateway.seen == [("/v1/models", f"Bearer {key}")]
        assert key not in argv_log.read_text()
    else:
        assert _Gateway.seen == [] and not argv_log.exists()
        assert "no port-forward" in res.stderr


def test_the_presets_recipe_names_both_gateways_services():
    """The Intel Agent Toolkit's LiteLLM and the classic GenAI gateway live under different
    names; the recipe sets one and says the other, so neither cluster's reader guesses."""
    first = next(line for line in PRESET.read_text().splitlines() if line.startswith("#   gw_ns="))
    assert "gw_ns=litellm gw_svc=litellm" in first
    assert "gw_ns=genai-gateway gw_svc=genai-gateway-service" in first
