#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Tests for `agentsysperf sweep run`.

The command is the only supported entry point for a scaling sweep, so these
tests pin the option -> SweepSpec mapping and the guards that stand between a
typo and hours of container work. HarborSweep itself is faked: constructing the
real one probes the platform and opens the canonical results DB, and running it
drives Harbor. What is under test here is the CLI's translation and its
refusals, not the sweep engine (covered by test_sweep_run_rows.py).
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from agentsysperf import cli
from agentsysperf.cli import app
from agentsysperf.sweep import DEFAULT_TB2_TASKS

_ENV = {"COLUMNS": "200"}


class _FakeSweep:
    """Stand-in for HarborSweep that records what the CLI handed it."""

    instances: list = []

    # Set by a test to make run() blow up the way a real prerequisite failure would.
    raises: BaseException | None = None

    def __init__(self, spec, **_kwargs):
        self.spec = spec
        # The real __init__ resolves vcpu_basis from the platform; the CLI relies
        # on that having happened before it quotes concurrency numbers.
        if spec.vcpu_basis is None:
            spec.vcpu_basis = 8
        # The CLI prints store.describe(), the one store seam both backends share.
        self.store = SimpleNamespace(describe=lambda: "sqlite:///tmp/fake_results.db")
        self.run_calls: list = []
        _FakeSweep.instances.append(self)

    def run(self, *, sweep_id=None, dry_run=False):
        self.run_calls.append({"sweep_id": sweep_id, "dry_run": dry_run})
        if _FakeSweep.raises is not None:
            raise _FakeSweep.raises
        return sweep_id or "sweep_fake"


@pytest.fixture()
def fake_sweep(monkeypatch):
    _FakeSweep.instances = []
    _FakeSweep.raises = None
    # The CLI does `from agentsysperf.sweep import HarborSweep` inside the
    # command body, so patching the package attribute is what takes effect.
    monkeypatch.setattr("agentsysperf.sweep.HarborSweep", _FakeSweep)
    return _FakeSweep


@pytest.fixture()
def emon_plugin(monkeypatch):
    """Make the 'emon' measurement look installed, or not, for the --emon hook."""
    def _set(installed: bool):
        monkeypatch.setattr(cli, "discover_measurements",
                            lambda: {"emon": object()} if installed else {})
    return _set


@pytest.fixture()
def fixture_file(tmp_path) -> Path:
    p = tmp_path / "fixture.jsonl"
    p.write_text("{}\n")
    return p


def _invoke(args, **kwargs):
    return CliRunner().invoke(app, ["sweep", "run", *args], env=_ENV, **kwargs)


# ── registration ─────────────────────────────────────────────────────


def test_sweep_run_is_a_registered_subcommand():
    result = CliRunner().invoke(app, ["sweep", "--help"], env=_ENV)
    assert result.exit_code == 0, result.output
    assert "run" in result.output


def test_help_documents_that_dry_run_is_not_a_measurement():
    result = _invoke(["--help"])
    assert result.exit_code == 0, result.output
    assert "SYNTHETIC" in result.output
    assert "data_source=synthetic" in result.output


# ── refusals that happen before any work ─────────────────────────────


def test_replay_without_fixture_exits_2_and_names_the_remedy(fake_sweep):
    result = _invoke(["--llm-mode", "replay"])
    assert result.exit_code == 2, result.output
    assert "requires --fixture" in result.output
    assert "--llm-mode off" in result.output
    assert fake_sweep.instances == [], "must refuse before constructing a sweep"


def test_missing_fixture_file_is_caught_before_the_confirmation_prompt(fake_sweep):
    result = _invoke(["--llm-mode", "replay", "--fixture", "/tmp/nope_does_not_exist.jsonl"])
    assert result.exit_code == 2, result.output
    assert "does not exist" in result.output
    # The prompt is the thing we are protecting the user from seeing first.
    assert "Proceed?" not in result.output
    assert fake_sweep.instances == []


@pytest.mark.parametrize(
    ("flag", "allowed"),
    [
        ("--llm-mode", "replay, off, record"),
        ("--basis", "physical_cores, logical_cpus"),
        ("--numa", "unpinned, socket_pinned, interleaved"),
    ],
)
def test_bad_enum_value_exits_2_and_lists_the_allowed_set(fake_sweep, flag, allowed):
    # --llm-mode off keeps the replay-needs-a-fixture guard from firing first,
    # except when --llm-mode is itself the flag under test (last value wins).
    args = [flag, "bogus"] + ([] if flag == "--llm-mode" else ["--llm-mode", "off"])
    result = _invoke(args)
    assert result.exit_code == 2, result.output
    assert allowed in result.output
    assert fake_sweep.instances == []


# ── option -> SweepSpec mapping ──────────────────────────────────────


def test_densities_and_replicates_reach_the_spec(fake_sweep):
    result = _invoke(["--dry-run", "-d", "0.5", "-d", "2.0", "--replicates", "3"])
    assert result.exit_code == 0, result.output
    spec = fake_sweep.instances[0].spec
    assert list(spec.densities) == [0.5, 2.0]
    assert spec.replicates == 3
    # densities x replicates, so the plan is 2 points run 3 times each.
    assert len(spec.cells()) == 6


def test_plan_table_shows_concurrency_resolved_against_the_basis(fake_sweep):
    result = _invoke(["--dry-run", "-d", "0.5", "-d", "2.0"])
    assert result.exit_code == 0, result.output
    spec = fake_sweep.instances[0].spec
    # _FakeSweep resolves basis=8, so 0.5 -> 4 and 2.0 -> 16.
    assert spec.concurrency_for(0.5) == 4
    assert spec.concurrency_for(2.0) == 16
    assert "basis=8 physical_cores" in result.output
    for expected in ("4", "16"):
        assert expected in result.output


def test_default_tasks_are_the_fixture_coupled_set(fake_sweep):
    result = _invoke(["--dry-run"])
    assert result.exit_code == 0, result.output
    assert list(fake_sweep.instances[0].spec.tasks) == list(DEFAULT_TB2_TASKS)


def test_explicit_tasks_replace_the_defaults(fake_sweep):
    result = _invoke(["--dry-run", "--task", "terminal-bench/path-tracing"])
    assert result.exit_code == 0, result.output
    assert list(fake_sweep.instances[0].spec.tasks) == ["terminal-bench/path-tracing"]


def test_remaining_options_reach_the_spec(fake_sweep, emon_plugin, tmp_path):
    emon_plugin(False)  # --dry-run never collects, so the plugin is not required
    out = tmp_path / "artifacts"
    result = _invoke([
        "--dry-run",
        "--basis", "logical_cpus",
        "--numa", "interleaved",
        "--attempts", "4",
        "--agent-timeout-multiplier", "0.1",
        "--dataset-path", str(tmp_path),
        "--output-dir", str(out),
        "--emon",
    ])
    assert result.exit_code == 0, result.output
    spec = fake_sweep.instances[0].spec
    assert spec.vcpu_basis_kind == "logical_cpus"
    assert spec.numa_policy == "interleaved"
    assert spec.attempts == 4
    assert spec.agent_timeout_multiplier == 0.1
    assert spec.dataset_path == tmp_path
    assert spec.output_dir == out
    assert spec.emon is True


def test_attempts_are_sized_per_cell_unless_given(fake_sweep):
    result = _invoke(["--dry-run"])
    assert result.exit_code == 0, result.output
    spec = fake_sweep.instances[0].spec
    assert spec.attempts is None and spec.waves == 2.0
    assert "attempts=per cell (waves=2)" in result.output


def test_waves_reach_the_spec(fake_sweep):
    result = _invoke(["--dry-run", "--waves", "1.5"])
    assert result.exit_code == 0, result.output
    assert fake_sweep.instances[0].spec.waves == 1.5


def _plan_row(output: str, density: str) -> list:
    """The cells of the plan-table row for *density*, as strings."""
    for line in output.splitlines():
        cells = [c.strip() for c in line.replace("│", "|").split("|") if c.strip()]
        if cells and cells[0] == density:
            return cells
    raise AssertionError(f"no plan row for density {density}:\n{output}")


def test_plan_table_shows_each_cells_attempts_and_trials(fake_sweep):
    result = _invoke(["--dry-run", "-d", "0.5", "-d", "2.0"])
    assert result.exit_code == 0, result.output
    # basis 8: concurrency 4 -> ceil(2 x 4 / 10) = 1 attempt; 16 -> 4 attempts.
    assert _plan_row(result.output, "0.5") == ["0.5", "4", "1", "10", "1"]
    assert _plan_row(result.output, "2") == ["2", "16", "4", "40", "1"]


def test_real_run_quotes_the_trials_of_every_cell(fake_sweep):
    result = _invoke(["--llm-mode", "off", "-d", "0.5", "-d", "2.0"], input="n\n")
    assert result.exit_code == 1, result.output
    assert "2 cell(s), 50 agent trials" in result.output        # 10 + 40


def test_explicit_attempts_that_cannot_fill_a_cell_exit_2_before_the_prompt(fake_sweep):
    result = _invoke(["--llm-mode", "off", "-d", "0.5", "-d", "2.0", "--attempts", "1"],
                     input="y\n")
    assert result.exit_code == 2, result.output
    flat = " ".join(result.output.split())       # the console wraps long lines
    assert "density 2 (concurrency 16, 10 trials)" in flat
    assert "--attempts 2 or more" in flat
    assert "Proceed?" not in result.output
    assert fake_sweep.instances[0].run_calls == []


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--waves", "0"], "--waves must be a finite number > 0, not 0"),
        (["--waves", "-1"], "--waves must be a finite number > 0, not -1"),
        # inf passes a plain `> 0` and then overflows ceil() when a cell is sized.
        (["--waves", "inf"], "--waves must be a finite number > 0, not inf"),
        (["--waves", "nan"], "--waves must be a finite number > 0, not nan"),
        (["--attempts", "0"], "Invalid value for '--attempts'"),
    ],
    ids=["waves-0", "waves-negative", "waves-inf", "waves-nan", "attempts-0"],
)
def test_values_that_size_no_trials_exit_2(fake_sweep, args, message):
    result = _invoke(["--dry-run", *args])
    assert result.exit_code == 2, result.output
    # The message too: click also exits 2 for an option it does not know.
    assert message in " ".join(result.output.replace("│", " ").split()), result.output
    assert fake_sweep.instances == []


def test_a_refusal_from_the_engine_exits_2(fake_sweep):
    from agentsysperf.sweep import SweepRefused

    fake_sweep.raises = SweepRefused("terminal-bench/fix-git: no prebuilt image")
    result = _invoke(["--yes", "--llm-mode", "off", "-d", "0.5"])
    assert result.exit_code == 2, result.output
    assert "terminal-bench/fix-git: no prebuilt image" in result.output


def test_prebuilt_images_are_the_default_and_the_prompt_says_so(fake_sweep):
    result = _invoke(["--llm-mode", "off", "-d", "0.5"], input="n\n")
    assert result.exit_code == 1, result.output
    assert fake_sweep.instances[0].spec.force_build is False
    assert "Images: each task's prebuilt image, pulled first where it is not local." \
        in result.output


def test_force_build_is_opt_in_and_the_prompt_says_what_it_builds(fake_sweep):
    result = _invoke(["--llm-mode", "off", "-d", "0.5", "--force-build"], input="n\n")
    assert result.exit_code == 1, result.output
    assert fake_sweep.instances[0].spec.force_build is True
    assert "built from each task's Dockerfile in every trial (--force-build)" in result.output


def test_help_says_prebuilt_images_are_the_default():
    result = _invoke(["--help"])
    assert result.exit_code == 0, result.output
    assert "--force-build" in result.output
    flat = " ".join(result.output.replace("│", " ").split())   # unwrap the help panel
    assert "Default: prebuilt images, pulled before the first cell when missing." in flat


def test_a_refusal_quoting_build_output_prints_its_brackets(fake_sweep):
    from agentsysperf.sweep import SweepRefused

    fake_sweep.raises = SweepRefused("#1 [internal] load build definition\n"
                                     "#5 [stage-0 2/3] RUN ./setup.sh")
    result = _invoke(["--yes", "--llm-mode", "off", "-d", "0.5"])
    assert result.exit_code == 2, result.output
    assert "#1 [internal] load build definition" in result.output
    assert "#5 [stage-0 2/3] RUN ./setup.sh" in result.output


def test_without_output_dir_the_cells_go_under_the_temp_dir_of_the_run(fake_sweep, monkeypatch, tmp_path):
    """The default is resolved when the sweep runs, not when the CLI is imported, so the
    help and docs/CLI.md can name it as $TMPDIR/agentsysperf_sweep."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    result = _invoke(["--dry-run"])
    assert result.exit_code == 0, result.output
    assert fake_sweep.instances[0].spec.output_dir == tmp_path / "agentsysperf_sweep"


def test_sweep_id_passes_through_to_the_engine(fake_sweep):
    result = _invoke(["--dry-run", "--sweep-id", "my_sweep"])
    assert result.exit_code == 0, result.output
    assert fake_sweep.instances[0].run_calls == [{"sweep_id": "my_sweep", "dry_run": True}]
    assert "my_sweep" in result.output


# ── dry-run provenance ───────────────────────────────────────────────


def test_dry_run_forces_llm_mode_off_and_drops_the_fixture(fake_sweep, fixture_file):
    """A dry run never contacts an LLM, so carrying a replay fixture into the
    spec would misrepresent how the (synthetic) points were produced."""
    result = _invoke(["--dry-run", "--llm-mode", "replay", "--fixture", str(fixture_file)])
    assert result.exit_code == 0, result.output
    spec = fake_sweep.instances[0].spec
    assert spec.llm_mode == "off"
    assert spec.fixture is None
    assert "llm_mode=off" in result.output


def test_dry_run_labels_its_output_synthetic_and_never_prompts(fake_sweep):
    result = _invoke(["--dry-run"])
    assert result.exit_code == 0, result.output
    assert "SYNTHETIC" in result.output
    assert "data_source=synthetic" in result.output
    assert "(synthetic)" in result.output
    assert "Proceed?" not in result.output
    assert fake_sweep.instances[0].run_calls == [{"sweep_id": None, "dry_run": True}]


def test_emon_under_dry_run_says_it_will_collect_nothing(fake_sweep):
    """EMON is only started by the cell runner, which a dry run never enters."""
    result = _invoke(["--dry-run", "--emon"])
    assert result.exit_code == 0, result.output
    assert "--emon is ignored under --dry-run" in result.output


# ── --emon is a plugin hook ──────────────────────────────────────────


def test_emon_without_the_plugin_is_refused_before_any_work(fake_sweep, emon_plugin):
    """EMON left the core for the Intel-only agentsysperf-emon plugin. A real
    sweep asked to collect it without the plugin would run for hours and store
    cells with no EDP; refuse up front and name the plugin."""
    emon_plugin(False)
    result = _invoke(["--yes", "--llm-mode", "off", "--emon"])
    assert result.exit_code == 2, result.output
    assert "agentsysperf-emon" in result.output
    assert "not installed" in result.output
    assert fake_sweep.instances == [], "must refuse before constructing a sweep"


def test_emon_with_the_plugin_installed_reaches_the_spec(fake_sweep, emon_plugin):
    emon_plugin(True)
    result = _invoke(["--yes", "--llm-mode", "off", "--emon"])
    assert result.exit_code == 0, result.output
    assert fake_sweep.instances[0].spec.emon is True
    assert fake_sweep.instances[0].run_calls == [{"sweep_id": None, "dry_run": False}]


def test_emon_help_names_the_plugin():
    result = _invoke(["--help"])
    assert result.exit_code == 0, result.output
    assert "agentsysperf-emon" in result.output


def test_real_run_is_not_labelled_synthetic(fake_sweep):
    result = _invoke(["--yes", "--llm-mode", "off"])
    assert result.exit_code == 0, result.output
    assert "synthetic" not in result.output
    assert fake_sweep.instances[0].run_calls == [{"sweep_id": None, "dry_run": False}]


# ── the confirmation gate on real runs ───────────────────────────────


def test_real_run_quotes_the_trial_count_and_aborts_when_declined(fake_sweep):
    result = _invoke(["--llm-mode", "off", "-d", "0.5", "--attempts", "2"], input="n\n")
    assert result.exit_code == 1, result.output
    # 1 cell x 10 default tasks x 2 attempts.
    assert "20 agent trials" in result.output
    assert "Aborted." in result.output
    assert fake_sweep.instances[0].run_calls == [], "declining must not start the sweep"


def test_confirming_starts_the_sweep(fake_sweep):
    result = _invoke(["--llm-mode", "off", "-d", "0.5"], input="y\n")
    assert result.exit_code == 0, result.output
    assert fake_sweep.instances[0].run_calls == [{"sweep_id": None, "dry_run": False}]


def test_yes_skips_the_prompt(fake_sweep):
    result = _invoke(["--yes", "--llm-mode", "off", "-d", "0.5"])
    assert result.exit_code == 0, result.output
    assert "Proceed?" not in result.output
    assert fake_sweep.instances[0].run_calls == [{"sweep_id": None, "dry_run": False}]


# ── engine failures surface as messages, not tracebacks ──────────────


@pytest.mark.parametrize(
    "exc",
    [
        ValueError("fixture failed validation: ['bad']"),
        FileNotFoundError("harbor binary not found"),
    ],
)
def test_prerequisite_failures_are_reported_without_a_traceback(fake_sweep, exc):
    fake_sweep.raises = exc
    result = _invoke(["--dry-run"])
    assert result.exit_code == 1, result.output
    assert str(exc) in result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)
