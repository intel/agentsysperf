#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

from agentsysperf.default_tasks import load_default_task_text

ROOT = Path(__file__).resolve().parents[2]   # repo root (src/agentsysperf/..)
REPLAY_README = ROOT / "examples/terminal_bench_task_sized_replay/README.md"
SWEEP_SCRIPT = ROOT / "examples/terminal_bench_task_sized_replay/sweep_total_cores.py"


def test_root_readme_advertises_task_sized_replay_workflow():
    text = (ROOT / "README.md").read_text()
    assert "`run-streams` (task-sized Terminal-Bench streams)" in text
    assert "agentsysperf run-streams" in text
    assert "the default 19-task selection" in text
    assert "--slots 48" in text
    assert "examples/terminal_bench_task_sized_replay/README.md" in text


def test_replay_readme_covers_supported_workflow_contract():
    text = REPLAY_README.read_text()
    for phrase in (
        "runc",
        "Harbor",
        "replay",
        "--record",
        "--replay",
        "run-streams",
        "clean_tasks_23.txt",
        "When `--tasks` is omitted",
        "comma-separated list",
    ):
        assert phrase in text, f"Missing phrase in replay README: {phrase!r}"


def _default_tasks_and_screen():
    from importlib.resources import files

    tasks = load_default_task_text().strip().split(",")
    screen = json.loads(files("agentsysperf").joinpath("data/tb2_screen.json")
                        .read_text(encoding="utf-8"))
    return tasks, {t["task"]: t["screen"] for t in screen["tasks"]}


def test_the_default_task_set_has_no_task_whose_image_lacks_pip():
    # Each of these cost a full timeout per image-mode run (screen_task_images.sh).
    tasks, screen = _default_tasks_and_screen()
    assert len(tasks) == len(set(tasks)) == 19
    assert set(tasks) <= set(screen), "a default task the shipped screen does not know"
    assert [t for t in tasks if screen[t] == "NOPIP"] == []


def test_streams_doc_names_every_default_task_the_screen_did_not_pass():
    """An image-mode rung drops these from the default set, so the doc says which."""
    tasks, screen = _default_tasks_and_screen()
    failing = [t for t in tasks if screen[t] != "OK"]
    text = " ".join((ROOT / "docs/STREAMS.md").read_text().split())
    assert "Default task set: the 19 tasks of" in text
    assert len(failing) == 7 and "seven of the 19 fail it" in text
    assert f"the default set drops them, says so in one line and runs the other {len(tasks) - len(failing)}" in text
    assert [t for t in failing if t not in text] == []
    assert "A `--tasks` entry the screen failed is refused" in text
    assert "AGENTSYSPERF_SANDBOX_SCREEN_OK" in text



def test_streams_doc_says_summarize_counts_errored_task_runs_in_its_tasks_per_hour():
    """The dashboards' tasks/h leaves execution errors out; the shell summarizer's does not
    (compare_backends.py charts both), so the doc that sends readers to it says so."""
    script = (ROOT / "scripts/run-streams/summarize.py").read_text()
    assert '"thru": (ntasks / wall * 3600)' in script
    text = " ".join((ROOT / "docs/STREAMS.md").read_text().split())
    assert ("summarize.py's `tasks/h` (`thru` in the script) counts every task run of the "
            "rung, execution errors included, so read it with the `fail` column") in text


#: Where a ladder's storage is described: the guides, the CLI reference generated from
#: the --rungs help, and the chart's values, presets and NOTES.
_LADDER_DOCS = sorted({ROOT / "README.md", ROOT / "CHANGELOG.md", *(ROOT / "docs").glob("*.md"),
                       ROOT / "deploy/chart/values.yaml", ROOT / "deploy/chart/templates/NOTES.txt",
                       *(ROOT / "deploy/chart/presets").glob("*.yaml")})
#: A placeholder, then _n<N>, then the end of the id: a row named after the rung.
_RUNG_ROW_CLAIM = re.compile(r"<[\w-]+>_n<N>(?![_\w…])")


def test_no_document_says_a_rung_is_stored_under_its_own_id():
    """There is no <run-id>_n<N> row: a rung is its task runs,
    <run-id>_n<N>_s<slot>_<task>[_r<k>], and a <run-id>_n<N>__nodewindow row. Six documents
    said otherwise, and `db show <prefix>_n2` from them found no run."""
    claims = [f"{p.relative_to(ROOT)}:{i}: {line.strip()}"
              for p in _LADDER_DOCS for i, line in enumerate(p.read_text().splitlines(), 1)
              if _RUNG_ROW_CLAIM.search(line)]
    assert claims == []
    assert "<run-id>_n<N>_s<slot>_<task>" in (ROOT / "docs/STREAMS.md").read_text()


def test_the_documented_row_ids_parse_back_into_their_ladder_rung_and_task():
    from agentsysperf.streams import summary

    for row, ladder, rung, task in (("w0_n8_s3_fix-git", "w0", 8, "fix-git"),
                                    ("w0_n8_s0_fix-git_r1", "w0", 8, "fix-git")):
        assert summary._ladder_key(row) == ladder
        assert summary._rung_of({"run_id": row, "metadata": {}}) == rung
        assert summary._task_of({"run_id": row}) == task

def _load_sweep_module():
    spec = importlib.util.spec_from_file_location("task_sized_sweep", SWEEP_SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _seed_task_results(store, run_ids: tuple[str, ...] = ()) -> None:
    """Seed task_results rows in the Postgres store the sweep script reads.

    The script queries ``task_results WHERE run_id LIKE '{prefix}_s{slots}_%'``;
    each seeded run row is ``{run_id}_example`` so it matches that pattern. A
    ``runs`` row must exist first (task_results has an FK to runs).
    """
    for run_id in run_ids:
        rid = f"{run_id}_example"
        store.store_run_metadata(run_id=rid, metadata={"start_time": 0})
        store.store_task_result(
            run_id=rid,
            task_id=f"{rid}/task",
            result={"duration_s": 2.0, "elapsed_s": 1.0, "passed": False},
        )


def test_sweep_uses_packaged_default_task_file(store, tmp_path, monkeypatch):
    module = _load_sweep_module()
    output_dir = tmp_path / "output"
    commands = []

    def fake_run(command, **_kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    monkeypatch.setattr(module.time, "monotonic", iter((0.0, 1.0)).__next__)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sweep_total_cores.py",
            "--replay",
            str(tmp_path / "fixture.jsonl"),
            "--slots-values",
            "32",
            "--store-dsn",
            store.dsn,
            "--output-dir",
            str(output_dir),
        ],
    )

    assert module.main() == 1
    assert commands[0][3] == load_default_task_text().strip()


def test_sweep_forwards_documented_options_and_stops_on_failure(store, tmp_path, monkeypatch):
    module = _load_sweep_module()
    tasks_file = tmp_path / "tasks.txt"
    replay_file = tmp_path / "fixture.jsonl"
    tasks_file.write_text("example")
    replay_file.write_text("{}\n")
    output_dir = tmp_path / "output"
    commands = []
    return_codes = iter((0, 1))

    def fake_run(command, **_kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=next(return_codes))

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    monkeypatch.setattr(module.time, "monotonic", iter((0.0, 1.0, 1.0, 2.0)).__next__)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sweep_total_cores.py",
            "--tasks-file",
            str(tasks_file),
            "--replay",
            str(replay_file),
            "--slots-values",
            "32,48,64",
            "--max-slots",
            "4096",
            "--stream-multiple",
            "2.0",
            "--model",
            "model",
            "--dataset",
            "dataset",
            "--ref",
            "1",
            "--timeout",
            "3600",
            "--max-turns",
            "1000000",
            "--launch-stagger",
            "0.5",
            "--verbose",
            "--run-id-prefix",
            "sweep",
            "--store-dsn",
            store.dsn,
            "--output-dir",
            str(output_dir),
        ],
    )

    assert module.main() == 1
    assert len(commands) == 2
    assert commands[0][0:8] == [
        "agentsysperf",
        "run-streams",
        "--tasks",
        "example",
        "--slots",
        "32",
        "--max-slots",
        "4096",
    ]
    assert "--stream-multiple" in commands[0]
    assert "--model" in commands[0]
    assert "--replay" in commands[0]
    assert str(replay_file) in commands[0]
    assert "--dataset" in commands[0]
    assert "--ref" in commands[0]
    assert "--timeout" in commands[0]
    assert "--max-turns" in commands[0]
    assert "--run-id" in commands[0]
    assert "--launch-stagger" in commands[0]
    assert "--verbose" in commands[0]
    assert (output_dir / "results.json").exists()
    assert json.loads((output_dir / "results.json").read_text())[1]["exit_code"] == 1


def test_sweep_continues_after_completed_oracle_failures(store, tmp_path, monkeypatch):
    module = _load_sweep_module()
    tasks_file = tmp_path / "tasks.txt"
    replay_file = tmp_path / "fixture.jsonl"
    run_id_prefix = "sweep"
    tasks_file.write_text("example")
    replay_file.write_text("{}\n")
    _seed_task_results(
        store,
        tuple(f"{run_id_prefix}_s{slots}" for slots in (32, 48, 64)),
    )
    output_dir = tmp_path / "output"
    commands = []

    def fake_run(command, **_kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    monkeypatch.setattr(
        module.time,
        "monotonic",
        iter((0.0, 1.0, 1.0, 2.0, 2.0, 3.0)).__next__,
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sweep_total_cores.py",
            "--tasks-file",
            str(tasks_file),
            "--replay",
            str(replay_file),
            "--slots-values",
            "32,48,64",
            "--run-id-prefix",
            run_id_prefix,
            "--store-dsn",
            store.dsn,
            "--output-dir",
            str(output_dir),
        ],
    )

    assert module.main() == 0
    assert len(commands) == 3
    rows = json.loads((output_dir / "results.json").read_text())
    assert [row["slots"] for row in rows] == [32, 48, 64]
    assert [row["task_runs"] for row in rows] == [1, 1, 1]
    assert [row["passed"] for row in rows] == [0, 0, 0]
    assert [row["exit_code"] for row in rows] == [0, 0, 0]


def test_the_node_window_row_is_named_as_a_rung_names_it():
    """A rung's node-window row is <run-id>_n<N>__nodewindow; only a --slots run, which has
    no _n<N>, writes <run-id>__nodewindow. Two documents gave the latter as every rung's."""
    bare = re.compile(r"(?<!_n)<[\w-]+>__nodewindow")
    claims = [f"{p.relative_to(ROOT)}:{i}: {line.strip()}"
              for p in _LADDER_DOCS for i, line in enumerate(p.read_text().splitlines(), 1)
              if bare.search(line) and "--slots" not in line]
    assert claims == []
