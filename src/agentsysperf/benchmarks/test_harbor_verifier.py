#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Delegated scoring: what Harbor's own Verifier does to a sandbox pod.

These tests drive the **real** ``harbor.verifier.Verifier`` against a fake pod,
so what is under test is the boundary, not a model of it: the tests upload, the
log-tree creation, the exec timeout, the ``/logs/verifier`` download, and the
reduction of what comes back. The pod is a ``SandboxPodEnvironment`` subclass
with three methods replaced, which keeps the real
``harbor_verifier_target`` seam and the real ``AgentSandboxEnvironment`` facade
in the path.

The failure modes asserted here are the ones this project has actually shipped:
a reward that never arrived read as a pass, and a verifier timeout read as a
task failure. Every one of them must come back UNSCORED.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from agentsysperf.benchmarks.environments.agent_sandbox import (
    AgentSandboxEnvironment,
)
from agentsysperf.benchmarks.environments.base import EnvironmentResult
from agentsysperf.benchmarks.environments.sandbox import (
    SandboxEnvironmentConfig,
    SandboxPodEnvironment,
)
from agentsysperf.benchmarks.harbor_verifier import verify_with_harbor
from agentsysperf.benchmarks.staging import StagingPlan

TASK_TOML = """\
version = "1.0"

[task]
name = "fake/hello"
description = "a task that exists only on disk"

[verifier]
timeout_sec = 900.0
{verifier_extra}
[environment]
docker_image = "alpine:3"
"""


def _task_dir(tmp_path: Path, *, verifier_extra: str = "") -> Path:
    """A minimal Harbor task directory: the four things ``Task`` requires."""
    task = tmp_path / "task"
    (task / "tests").mkdir(parents=True)
    (task / "task.toml").write_text(TASK_TOML.format(verifier_extra=verifier_extra))
    (task / "instruction.md").write_text("do the thing\n")
    (task / "tests" / "test.sh").write_text("echo graded\n")
    return task


def _verifier_payload(tmp_path: Path, files: Dict[str, str]) -> bytes:
    """Pack *files* the way the pod's ``fetch_dir`` returns ``/logs/verifier``."""
    from harbor.environments.tar_transfer import pack_dir_to_bytes

    src = tmp_path / "pod_logs_verifier"
    src.mkdir(exist_ok=True)
    for name, body in files.items():
        (src / name).write_text(body)
    return pack_dir_to_bytes(src, compress=True).getvalue()


class FakePod(SandboxPodEnvironment):
    """A started pod that records instead of talking to a cluster."""

    def __init__(self, *, payload: Any = b"", exec_delay: float = 0.0) -> None:
        super().__init__(
            SandboxEnvironmentConfig(
                router_url="http://router", provision="image", image="task:latest"
            )
        )
        self._sandbox_id = "asp-fake"  # normally set by _start_image
        self._payload = payload
        self._exec_delay = exec_delay
        self.execs: List[Dict[str, Any]] = []
        self.staged: List[StagingPlan] = []

    async def exec(  # type: ignore[override]
        self,
        command: str,
        timeout_sec: float = 120.0,
        cwd: Optional[str] = None,
        env: Any = None,
    ) -> EnvironmentResult:
        self.execs.append(
            {"command": command, "timeout_sec": timeout_sec, "cwd": cwd, "env": env}
        )
        if self._exec_delay:
            await asyncio.sleep(self._exec_delay)
        return EnvironmentResult(stdout="", return_code=0)

    async def stage(self, plan: StagingPlan) -> None:  # type: ignore[override]
        self.staged.append(plan)

    async def fetch_dir(self, remote_dir: str) -> bytes:  # type: ignore[override]
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload

    def commands(self) -> List[str]:
        return [call["command"] for call in self.execs]

    def index_of(self, needle: str) -> int:
        for i, command in enumerate(self.commands()):
            if needle in command:
                return i
        raise AssertionError(f"no exec contained {needle!r}: {self.commands()}")


def _verify(pod: FakePod, task: Path, tmp_path: Path, **kw: Any):
    return verify_with_harbor(
        pod,
        task_path=task,
        task_id="fake/hello",
        trial_dir=tmp_path / "trial",
        session_id="test-run",
        **kw,
    )


def test_a_reward_file_is_read_from_the_downloaded_verifier_dir(tmp_path):
    pod = FakePod(payload=_verifier_payload(tmp_path, {"reward.txt": "1"}))
    verdict = _verify(pod, _task_dir(tmp_path), tmp_path)

    assert verdict.reward == 1.0
    assert verdict.source == "harbor:reward.txt"
    # The download is the point of delegating: the whole tree lands on the host.
    assert (tmp_path / "trial" / "verifier" / "reward.txt").read_text() == "1"


def test_reward_json_wins_and_partial_credit_survives(tmp_path):
    pod = FakePod(
        payload=_verifier_payload(
            tmp_path, {"reward.json": '{"reward": 0.5}', "reward.txt": "1"}
        )
    )
    verdict = _verify(pod, _task_dir(tmp_path), tmp_path)

    assert verdict == (0.5, "harbor:reward.json")


def test_multi_metric_rewards_are_unscored_not_guessed(tmp_path):
    pod = FakePod(
        payload=_verifier_payload(tmp_path, {"reward.json": '{"a": 1, "b": 0}'})
    )
    verdict = _verify(pod, _task_dir(tmp_path), tmp_path)

    assert verdict == (None, "harbor:reward.json")


def test_tests_are_uploaded_at_verify_time_not_before(tmp_path):
    """``tests/`` is the answer key; it may only appear during scoring."""
    task = _task_dir(tmp_path)
    pod = FakePod(payload=_verifier_payload(tmp_path, {"reward.txt": "0"}))
    assert pod.staged == []

    _verify(pod, task, tmp_path)

    assert [plan.uploads for plan in pod.staged] == [((task / "tests", "/tests"),)]


def test_the_log_tree_exists_before_the_test_script_runs(tmp_path):
    """A TB2 test.sh redirects into /logs/verifier and dies on the redirect."""
    pod = FakePod(payload=_verifier_payload(tmp_path, {"reward.txt": "1"}))
    _verify(pod, _task_dir(tmp_path), tmp_path)

    assert pod.index_of("mkdir -p /logs/verifier") < pod.index_of("/tests/test.sh")


def test_the_tasks_verifier_timeout_reaches_the_pod(tmp_path):
    """Harbor's verify() passes no timeout; the pod's own default is 120 s.

    SWE-bench asks for 3000 s, so inheriting the pod default would truncate
    verification and record a harness timeout as a benchmark result.
    """
    pod = FakePod(payload=_verifier_payload(tmp_path, {"reward.txt": "1"}))
    _verify(pod, _task_dir(tmp_path), tmp_path)

    assert pod.execs[pod.index_of("/tests/test.sh")]["timeout_sec"] == 900.0


def test_a_verifier_that_never_finishes_is_unscored(tmp_path):
    pod = FakePod(
        payload=_verifier_payload(tmp_path, {"reward.txt": "1"}), exec_delay=0.2
    )
    verdict = _verify(pod, _task_dir(tmp_path), tmp_path, timeout_sec=0.05)

    assert verdict == (None, "harbor_verifier_timeout")


def test_a_missing_reward_file_is_unscored_even_when_the_script_exits_zero(tmp_path):
    """The exit code is not the verdict — that bug shipped once already."""
    pod = FakePod(payload=_verifier_payload(tmp_path, {"test-stdout.txt": "2 failed"}))
    verdict = _verify(pod, _task_dir(tmp_path), tmp_path)

    assert verdict == (None, "harbor_no_reward_file")


def _ctrf(*, tests: int, failed: int) -> str:
    """A CTRF report the way pytest-json-ctrf writes it."""
    import json
    return json.dumps({"results": {"summary": {"tests": tests, "failed": failed}}})


@pytest.mark.parametrize("failed, reward", [(0, 1.0), (1, 0.0)])
def test_with_no_reward_file_the_downloaded_ctrf_report_is_the_verdict(
    tmp_path, failed, reward
):
    """Same fallback order as ``run_harbor_oracle``: reward file, then CTRF."""
    pod = FakePod(payload=_verifier_payload(
        tmp_path, {"ctrf.json": _ctrf(tests=4, failed=failed)}))
    verdict = _verify(pod, _task_dir(tmp_path), tmp_path)

    assert verdict == (reward, "harbor:ctrf.json")


def test_a_reward_file_wins_over_the_ctrf_report(tmp_path):
    pod = FakePod(payload=_verifier_payload(
        tmp_path, {"reward.txt": "0", "ctrf.json": _ctrf(tests=4, failed=0)}))
    verdict = _verify(pod, _task_dir(tmp_path), tmp_path)

    assert verdict == (0.0, "harbor:reward.txt")


def test_a_ctrf_report_with_no_tests_is_unscored_not_a_pass(tmp_path):
    """0 tests and 0 failures is a collection error."""
    pod = FakePod(payload=_verifier_payload(
        tmp_path, {"ctrf.json": _ctrf(tests=0, failed=0)}))
    verdict = _verify(pod, _task_dir(tmp_path), tmp_path)

    assert verdict == (None, "harbor:ctrf.json")


def test_a_reward_stuck_in_the_pod_is_unscored(tmp_path):
    pod = FakePod(payload=RuntimeError("fetch_dir: tar exited 2"))
    verdict = _verify(pod, _task_dir(tmp_path), tmp_path)

    assert verdict == (None, "harbor_verifier_download_failed")


@pytest.mark.parametrize("cancelled", [False, True])
def test_a_download_cut_by_the_tasks_cancel_is_one_warning_not_an_error(
        tmp_path, caplog, cancelled):
    """The task's cap or cancel_task let the pod go under the download: the task's
    status already says so, and an ERROR with the teardown's traceback is noise."""
    from agentsysperf.benchmarks.environments.base import cancel_environment

    pod = FakePod(payload=RuntimeError("SandboxPodEnvironment not started"))
    if cancelled:
        cancel_environment(pod)
    with caplog.at_level("INFO", logger="agentsysperf.benchmarks.harbor_verifier"):
        verdict = _verify(pod, _task_dir(tmp_path), tmp_path)
    assert verdict == (None, "harbor_verifier_download_failed")
    records = [r for r in caplog.records if "downloaded" in r.getMessage()]
    assert len(records) == 1
    (record,) = records
    if cancelled:
        assert record.levelname == "WARNING" and record.exc_info is None
        assert "cut by the task's cancel" in record.getMessage()
    else:
        assert record.levelname == "ERROR" and record.exc_info is not None


def test_a_pod_that_cannot_take_the_tests_is_unscored(tmp_path):
    """Pool-mode pods cannot write ``/tests`` at all (uid 1000, read-only /)."""
    pod = FakePod(payload=_verifier_payload(tmp_path, {"reward.txt": "1"}))

    async def refuse(plan: StagingPlan) -> None:
        raise RuntimeError("staging extract failed: / is not writable")

    pod.stage = refuse  # type: ignore[method-assign]
    verdict = _verify(pod, _task_dir(tmp_path), tmp_path)

    assert verdict == (None, "harbor_tests_upload_failed")


def test_an_unparseable_reward_is_unscored(tmp_path):
    pod = FakePod(payload=_verifier_payload(tmp_path, {"reward.txt": "passed!"}))
    verdict = _verify(pod, _task_dir(tmp_path), tmp_path)

    assert verdict == (None, "harbor_reward_unparseable")


def test_a_non_root_verifier_user_aborts_instead_of_scoring_as_root(tmp_path):
    task = _task_dir(tmp_path, verifier_extra='user = "tester"\n')
    pod = FakePod(payload=_verifier_payload(tmp_path, {"reward.txt": "1"}))

    with pytest.raises(RuntimeError, match="verifier..user"):
        _verify(pod, task, tmp_path)


def test_a_separate_verifier_environment_aborts(tmp_path):
    task = _task_dir(
        tmp_path, verifier_extra='environment_mode = "separate"\n'
    )
    pod = FakePod(payload=_verifier_payload(tmp_path, {"reward.txt": "1"}))

    with pytest.raises(RuntimeError, match="separate verifier environment"):
        _verify(pod, task, tmp_path)


def test_the_facade_refuses_a_user_it_cannot_switch_to(tmp_path):
    """Harbor's hf_sandbox provider logs and runs as root anyway. This aborts."""
    from harbor.models.trial.paths import TrialPaths
    from harbor.models.task.task import Task

    pod = FakePod()
    task = Task(_task_dir(tmp_path))
    env = AgentSandboxEnvironment.attach(
        pod,
        task=task,
        trial_paths=TrialPaths(tmp_path / "trial"),
        session_id="test-run",
    )

    assert asyncio.run(env.exec("id", user="root")).return_code == 0
    with pytest.raises(RuntimeError, match="cannot run a command as"):
        asyncio.run(env.exec("id", user="tester"))
