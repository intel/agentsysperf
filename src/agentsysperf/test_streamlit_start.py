#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""How the dashboard image, the dashboard chart and the documented commands start Streamlit.

Headless on ``0.0.0.0``, Streamlit 1.66.1 sends a GET to ``checkip.amazonaws.com`` at
start-up for the "External URL" line of its welcome banner, usage statistics off or not.
The hidden ``logger.hideWelcomeMessage`` drops the banner and the lookup with it, so the
image and the chart set it beside ``browser.gatherUsageStats``. These parse each start
command with Streamlit's own CLI, load the options it would load, and print the banner
as the server would once it is up, with the lookup recorded instead of made.

Run: python -m pytest src/agentsysperf/test_streamlit_start.py -q
"""

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

import agentsysperf

REPO_ROOT = Path(agentsysperf.__file__).resolve().parents[2]
DOCKERFILE = REPO_ROOT / "deploy" / "dashboard" / "Dockerfile"
CHART = REPO_ROOT / "deploy" / "dashboard" / "chart"

pytestmark = pytest.mark.skipif(not DOCKERFILE.exists(),
                                reason="agentsysperf is imported from an installed package, not a checkout")

#: Run as ``python -c`` with the ``streamlit`` arguments after it, so the options start
#: from nothing and the environment is the one given.
_START = r"""
import json, sys
from click.testing import CliRunner
from streamlit import config, net_util
from streamlit.web import bootstrap, cli

lookups = []
net_util.get_external_ip = lambda: lookups.append("checkip")

def main_run(file, args=None, flag_options=None):
    bootstrap.load_config_options(flag_options=flag_options or {})
    bootstrap._print_url(False)        # what the server prints once it is up

cli._main_run = main_run
result = CliRunner().invoke(cli.main, sys.argv[1:], catch_exceptions=False)
print(json.dumps({"exit": result.exit_code, "output": result.output,
                  "hide_welcome": config.get_option("logger.hideWelcomeMessage"),
                  "usage_stats": config.get_option("browser.gatherUsageStats"),
                  "error_details": config.get_option("client.showErrorDetails"),
                  "lookups": lookups}))
"""


def _start(argv, env=None) -> dict:
    """``streamlit <argv>`` up to its banner, under the STREAMLIT_* variables in *env*."""
    pytest.importorskip("streamlit")
    base = {k: v for k, v in os.environ.items() if not k.startswith("STREAMLIT_")}
    out = subprocess.run([sys.executable, "-c", _START, *argv], cwd=REPO_ROOT,
                         env={**base, **(env or {})}, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    started = json.loads(out.stdout.strip().splitlines()[-1])
    assert started["exit"] == 0, started["output"]
    return started


def _dockerfile() -> tuple:
    """The dashboard image's STREAMLIT_* ENV and its CMD, as Docker reads them."""
    lines = [ln for ln in DOCKERFILE.read_text().splitlines() if not ln.lstrip().startswith("#")]
    env, cmd = {}, None
    for instruction in re.sub(r"\\\n", " ", "\n".join(lines)).splitlines():
        if instruction.startswith("ENV "):
            env.update(w.split("=", 1) for w in shlex.split(instruction[4:]))
        elif instruction.startswith("CMD "):
            cmd = json.loads(instruction[4:])
    return {k: v for k, v in env.items() if k.startswith("STREAMLIT_")}, cmd


def test_the_dashboard_image_starts_streamlit_with_no_external_ip_lookup():
    env, cmd = _dockerfile()
    assert env.get("STREAMLIT_LOGGER_HIDE_WELCOME_MESSAGE") == "true"
    assert cmd[:2] == ["streamlit", "run"]

    started = _start(cmd[1:], env)
    assert (started["hide_welcome"], started["usage_stats"], started["lookups"]) == (True, False, [])
    # The same start without the variable makes the lookup: the option is what stops it.
    env.pop("STREAMLIT_LOGGER_HIDE_WELCOME_MESSAGE")
    assert _start(cmd[1:], env)["lookups"] == ["checkip"]


@pytest.mark.skipif(shutil.which("helm") is None, reason="helm is not installed")
def test_the_dashboard_chart_starts_streamlit_with_no_usage_statistics_or_external_ip_lookup():
    out = subprocess.run(["helm", "template", "d", str(CHART), "-n", "agent-sysperf",
                          "--show-only", "templates/deployment.yaml",
                          "--set", "ingress.basicAuth.secretName=auth"],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    (deployment,) = [d for d in yaml.safe_load_all(out.stdout) if d]
    script = deployment["spec"]["template"]["spec"]["containers"][0]["args"][0]
    argv = shlex.split(script.split("exec streamlit ", 1)[1])
    assert argv[:2] == ["run", "multinode_demo.py"]

    started = _start(argv)          # the chart sets no STREAMLIT_* variable: flags only
    assert (started["hide_welcome"], started["usage_stats"], started["lookups"]) == (True, False, [])
    i = argv.index("--logger.hideWelcomeMessage")
    assert _start(argv[:i] + argv[i + 2:])["lookups"] == ["checkip"]


def test_the_dashboard_image_shows_only_the_exception_type_in_the_browser():
    # A remote user sees the exception type and a generic message, not its text
    # or the traceback; both still go to the container log. Streamlit's default is "full".
    env, cmd = _dockerfile()
    assert env.get("STREAMLIT_CLIENT_SHOW_ERROR_DETAILS") == "type"
    assert _start(cmd[1:], env)["error_details"] == "type"
    env.pop("STREAMLIT_CLIENT_SHOW_ERROR_DETAILS")
    assert _start(cmd[1:], env)["error_details"] == "full"


@pytest.mark.skipif(shutil.which("helm") is None, reason="helm is not installed")
def test_the_dashboard_chart_shows_only_the_exception_type_in_the_browser():
    out = subprocess.run(["helm", "template", "d", str(CHART), "-n", "agent-sysperf",
                          "--show-only", "templates/deployment.yaml",
                          "--set", "ingress.basicAuth.secretName=auth"],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    (deployment,) = [d for d in yaml.safe_load_all(out.stdout) if d]
    script = deployment["spec"]["template"]["spec"]["containers"][0]["args"][0]
    argv = shlex.split(script.split("exec streamlit ", 1)[1])
    assert _start(argv)["error_details"] == "type"


_DOCUMENTED = ("README.md", "docs/GETTING_STARTED.md", "docs/KUBERNETES.md",
               "demo_app.py", "live_dashboard.py", "multinode_demo.py")


def test_every_documented_streamlit_run_command_turns_usage_statistics_off():
    commands = [(name, line.strip()) for name in _DOCUMENTED
                for line in (REPO_ROOT / name).read_text().splitlines()
                if re.match(r"\s*(Run with: )?streamlit run \S+\.py", line)]
    assert len(commands) >= len(_DOCUMENTED)
    assert [c for c in commands if "--browser.gatherUsageStats false" not in c[1]] == []
    # And the flag is one Streamlit takes, as these commands spell it.
    name, line = commands[0]
    argv = shlex.split(line.split("streamlit ", 1)[1].split("#", 1)[0])
    assert _start(argv)["usage_stats"] is False, (name, line)


# ── the commands the CLI and the examples print ──────────────────────────────────
#
# `agentsysperf run` ended every run with "Dashboards: streamlit run demo_app.py
# --server.port 7860", usage statistics on; `sweep run` and an example script printed
# the same kind of line. Inside the driver image, where every Job's run prints it, the
# image has neither streamlit nor demo_app.py.


def test_every_printed_streamlit_run_command_turns_usage_statistics_off():
    printed = [(path.relative_to(REPO_ROOT), line.strip())
               for root in ("src/agentsysperf", "examples", "scripts")
               for path in sorted((REPO_ROOT / root).rglob("*.py"))
               if not path.name.startswith("test_")
               for line in path.read_text().splitlines()
               if re.search(r"streamlit run (\S+\.py|\{\w+\})", line)]
    assert len(printed) >= 2, printed
    assert [p for p in printed if "--browser.gatherUsageStats false" not in p[1]] == []


def test_the_runs_dashboard_hint_is_one_streamlit_takes(monkeypatch):
    from agentsysperf import cli

    monkeypatch.chdir(REPO_ROOT)
    hint = cli._dashboard_command()
    assert hint == "streamlit run demo_app.py --server.port 7860 --browser.gatherUsageStats false"
    assert _start(shlex.split(hint)[1:])["usage_stats"] is False


def test_where_there_is_no_app_to_run_no_dashboard_hint_is_printed(monkeypatch, tmp_path):
    """An installed package (the driver image's, a wheel's) has no demo_app.py beside it."""
    from typer.testing import CliRunner

    from agentsysperf import cli

    installed = tmp_path / "lib" / "python3.12" / "site-packages" / "agentsysperf" / "cli.py"
    monkeypatch.setattr(cli, "__file__", str(installed))
    assert cli._dashboard_command() is None
    monkeypatch.setenv("AGENTSYSPERF_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("AGENTSYSPERF_STORE_DSN", raising=False)
    monkeypatch.delenv("AGENTSYSPERF_STORE_URL", raising=False)
    res = CliRunner().invoke(cli.app, ["run", "-b", "synthetic_cpu", "--agent", "noop", "--tasks",
                                       "linalg", "--measurement-profile", "minimal"])
    assert res.exit_code == 0, res.output
    assert "Throughput" in res.output and "streamlit" not in res.output


def test_without_streamlit_the_hint_names_the_extra(monkeypatch):
    import importlib.util

    from agentsysperf import cli

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a: None if name == "streamlit" else real(name, *a))
    monkeypatch.chdir(REPO_ROOT)
    assert cli._dashboard_command().endswith(
        "--browser.gatherUsageStats false (needs the [dashboard] extra)")
