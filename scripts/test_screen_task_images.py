#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================
"""scripts/screen_task_images.sh: concurrent screens of one task keep to their own pods.

The probe pod used to be named imgscreen-<task> in `default`, and each screen
force-deleted that name before creating it, so two screens of the same task killed each
other's probe and reported FAIL. Run against a stand-in kubectl that records every call.

Run: python -m pytest scripts/test_screen_task_images.py -q
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent / "screen_task_images.sh"

# One line per call: the arguments, and for `apply` the manifest it was given.
FAKE_KUBECTL = r"""#!/usr/bin/env bash
{ printf '%s' "$*"; [[ " $* " == *" apply "* ]] && printf ' <<< %s' "$(tr '\n' ' ')"; echo; } >> "$KUBECTL_LOG"
case " $* " in
  *" logs "*) echo ASP_OK ;;
  *" get "*)  echo Succeeded ;;
esac
exit 0
"""

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def _screen(tmp_path, log, **env):
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    kubectl = bindir / "kubectl"
    kubectl.write_text(FAKE_KUBECTL)
    kubectl.chmod(0o755)
    run_env = {k: v for k, v in os.environ.items() if not k.startswith("SCREEN_")}
    run_env.update(PATH=f"{bindir}:{os.environ['PATH']}", KUBECTL_LOG=str(log), **env)
    out = subprocess.run(["bash", str(SCRIPT), "node-a", "fix-git"], capture_output=True,
                         text=True, timeout=60, env=run_env)
    assert out.returncode == 0, out.stderr
    return out.stdout.split()


def _calls(log):
    return [line for line in log.read_text().splitlines() if line]


def test_two_screens_of_one_task_use_different_pods_and_delete_only_their_own(tmp_path):
    names = []
    for n in (1, 2):
        log = tmp_path / f"kubectl-{n}.log"
        assert _screen(tmp_path, log) == ["fix-git", "OK"]
        calls = _calls(log)
        applies = [c for c in calls if c.startswith("apply ")]
        first_pod = next(i for i, c in enumerate(calls) if "kind: Pod" in c)
        assert not any(c.startswith("delete ") for c in calls[:first_pod]), \
            f"nothing may be deleted before the probe exists: {calls}"
        (name,) = set(re.findall(r"\bname: (imgscreen-fix-git-[0-9a-f]{8})\b", calls[first_pod]))
        deletes = [c for c in calls if c.startswith("delete pod")]
        assert deletes and all(f"pod {name} " in c + " " for c in deletes), deletes
        assert len(applies) == 2
        names.append(name)
    assert names[0] != names[1], "two invocations shared a probe pod name"


def test_the_probe_runs_in_screen_namespace_when_set(tmp_path):
    log = tmp_path / "kubectl.log"
    assert _screen(tmp_path, log, SCREEN_NAMESPACE="asp-screen") == ["fix-git", "OK"]
    calls = _calls(log)
    assert calls and all("-n asp-screen " in c + " " for c in calls), calls


def test_the_namespace_defaults_to_default(tmp_path):
    log = tmp_path / "kubectl.log"
    assert _screen(tmp_path, log) == ["fix-git", "OK"]
    calls = _calls(log)
    assert calls and all("-n default " in c + " " for c in calls), calls



def test_the_probes_get_no_network_before_any_probe_exists(tmp_path):
    """The probe runs the task image's own python3 (third-party code) and needs no
    network: the run's deny-all policy is applied before any pod, removed at the end."""
    log = tmp_path / "kubectl.log"
    assert _screen(tmp_path, log) == ["fix-git", "OK"]
    calls = _calls(log)
    policy = calls[0]
    assert policy.startswith("apply ") and "kind: NetworkPolicy" in policy
    (run,) = set(re.findall(r'asp-imgscreen-run: "([0-9a-f]{8})"', policy))
    assert f'podSelector: {{matchLabels: {{asp-imgscreen-run: "{run}"}}}}' in policy
    assert "policyTypes: [Ingress, Egress]" in policy and "ingress:" not in policy
    assert "egress:" not in policy
    assert calls[-1].startswith(f"delete networkpolicy imgscreen-deny-{run} ")


def test_the_probe_pod_gets_nothing_to_escalate_with(tmp_path):
    log = tmp_path / "kubectl.log"
    _screen(tmp_path, log)
    pod = next(c for c in _calls(log) if "kind: Pod" in c)
    for setting in ("automountServiceAccountToken: false", "enableServiceLinks: false",
                    "seccompProfile: {type: RuntimeDefault}", "allowPrivilegeEscalation: false",
                    "activeDeadlineSeconds:"):
        assert setting in pod, setting


def test_screening_stops_if_the_policy_cannot_be_applied(tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "kubectl").write_text("#!/usr/bin/env bash\necho \"$*\" >> \"$KUBECTL_LOG\"\nexit 1\n")
    (bindir / "kubectl").chmod(0o755)
    log = tmp_path / "kubectl.log"
    env = {**{k: v for k, v in os.environ.items() if not k.startswith("SCREEN_")},
           "PATH": f"{bindir}:{os.environ['PATH']}", "KUBECTL_LOG": str(log)}
    out = subprocess.run(["bash", str(SCRIPT), "node-a", "fix-git"], capture_output=True,
                         text=True, timeout=60, env=env)
    assert out.returncode == 1 and "screening nothing" in out.stderr
    assert not any("kind: Pod" in c or c.startswith("apply") and "Pod" in c
                   for c in log.read_text().splitlines()[1:])
