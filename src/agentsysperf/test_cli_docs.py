#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The command-line documentation describes the CLI that ships.

Two checks against the Typer app itself rather than a hand-kept list, and one against the
dataset:

- ``docs/CLI.md`` is exactly what ``scripts/gen_cli_docs.py`` renders, so the reference
  cannot lag a new option or a changed default;
- every ``agentsysperf <command> --flag`` written in the top-level README and the shipped
  guides names a command and flags the app accepts. A README that documents a flag the
  CLI refuses is the first thing a new user hits;
- every Terminal-Bench task a documented ``--tasks`` names is in terminal-bench-2. A flag
  check passes ``--tasks hello-world``; the run then refuses it at load.

All are checkout invariants (they read repository files), so they skip when the package
is imported from site-packages.
"""
from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import agentsysperf

REPO_ROOT = Path(agentsysperf.__file__).resolve().parents[2]
GEN = REPO_ROOT / "scripts" / "gen_cli_docs.py"
CLI_MD = REPO_ROOT / "docs" / "CLI.md"

checkout_only = pytest.mark.skipif(
    not (REPO_ROOT / "pyproject.toml").exists() or not GEN.exists(),
    reason="agentsysperf is imported from an installed package, not a checkout",
)

#: Documents whose `agentsysperf ...` invocations must parse against the app.
DOCS = (
    "README.md",
    "CONTRIBUTING.md",
    "CHANGELOG.md",
    "docs/GETTING_STARTED.md",
    "docs/ANALYZER_GUIDE.md",
    "docs/PLUGIN_DEVELOPMENT.md",
    "docs/CONFIGURATION.md",
    "docs/KUBERNETES.md",
    "docs/STREAMS.md",
    "docs/ENGINES.md",
    "docs/TOOLKIT_ONBOARDING.md",
    "docs/README.md",
    "docs/measurement_layers.md",
    "docs/STORAGE_LAYER.md",
    "docs/BREAKDOWN_ANALYSIS.md",
    "docs/benchmark/methodology.md",
    "examples/README.md",
    "scripts/README.md",
    "fixtures/README.md",
    "experiments/README.md",
    "deploy/chart/README.md",
    "deploy/cluster/README.md",
    "deploy/dashboard/README.md",
    "examples/terminal_bench_task_sized_replay/README.md",
    "scripts/run-streams/README.md",
)

# `agentsysperf` followed by words that are not a command in prose ("agentsysperf is...").
_INVOCATION = re.compile(r"(?<![\w./-])agentsysperf((?:\s+[a-z][a-z0-9-]*)+)((?:\s+[^|#;&`\n)]*)?)")
_FLAG = re.compile(r"(?<![\w-])(--?[a-zA-Z][\w-]*)")


def _load_generator():
    spec = importlib.util.spec_from_file_location("gen_cli_docs", GEN)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tree():
    """{'agentsysperf run': {flags...}, ...} from the click command tree."""
    gen = _load_generator()
    out = {}
    for path, cmd in gen._walk(gen._command_tree(), ["agentsysperf"]):
        flags = set()
        for p in cmd.params:
            flags.update(getattr(p, "opts", ()) or ())
            flags.update(getattr(p, "secondary_opts", ()) or ())
        flags.add("--help")
        out[" ".join(path)] = flags
    return out


@checkout_only
def test_cli_md_matches_the_app():
    gen = _load_generator()
    assert CLI_MD.exists(), "docs/CLI.md is missing: run python scripts/gen_cli_docs.py"
    assert CLI_MD.read_text() == gen.render(), (
        "docs/CLI.md is stale: run python scripts/gen_cli_docs.py"
    )


@checkout_only
def test_cli_md_does_not_depend_on_the_hosts_temp_dir(tmp_path):
    """`sweep run --output-dir` defaulted to gettempdir() computed at import, so docs/CLI.md
    held the generating host's temp dir: with TMPDIR set, this gate failed, and
    regenerating as the message says wrote a home path into the docs. A fresh process,
    because gettempdir() reads TMPDIR once."""
    temp = tmp_path / "host-specific-tmp"
    temp.mkdir()
    check = subprocess.run([sys.executable, str(GEN), "--check"], capture_output=True,
                           text=True, timeout=300, env={**os.environ, "TMPDIR": str(temp)})
    assert check.returncode == 0, check.stderr
    assert str(temp) not in CLI_MD.read_text()


def _invocations(text: str):
    """Yield (line_no, command_path, flags) for every agentsysperf invocation in text."""
    for i, line in enumerate(text.splitlines(), 1):
        for m in _INVOCATION.finditer(line):
            words = m.group(1).split()
            rest = m.group(2) or ""
            yield i, words, rest


@checkout_only
@pytest.mark.parametrize("doc", DOCS)
def test_documented_commands_and_flags_exist(doc):
    path = REPO_ROOT / doc
    if not path.exists():
        pytest.skip(f"{doc} is not in this checkout")
    tree = _tree()
    problems = []
    for line_no, words, rest in _invocations(path.read_text()):
        cmd = ["agentsysperf"]
        for w in words:
            if " ".join(cmd + [w]) in tree:
                cmd.append(w)
            else:
                break
        key = " ".join(cmd)
        if key == "agentsysperf":
            continue  # prose ("agentsysperf is", "agentsysperf reads ...")
        flags = set(_FLAG.findall(rest))
        bad = sorted(f for f in flags if f not in tree[key])
        if bad:
            problems.append(f"{doc}:{line_no}: `{key}` has no {', '.join(bad)}")
    assert not problems, "\n".join(problems)


#: terminal-bench/terminal-bench-2 task names (89 tasks, as ``scripts/list_tb2_tasks.py``
#: lists them). Static so the docs check runs offline.
TB2_TASKS = frozenset({
    "adaptive-rejection-sampler", "bn-fit-modify", "break-filter-js-from-html",
    "build-cython-ext", "build-pmars", "build-pov-ray", "caffe-cifar-10",
    "cancel-async-tasks", "chess-best-move", "circuit-fibsqrt", "cobol-modernization",
    "code-from-image", "compile-compcert", "configure-git-webserver",
    "constraints-scheduling", "count-dataset-tokens", "crack-7z-hash",
    "custom-memory-heap-crash", "db-wal-recovery", "distribution-search", "dna-assembly",
    "dna-insert", "extract-elf", "extract-moves-from-video",
    "feal-differential-cryptanalysis", "feal-linear-cryptanalysis", "filter-js-from-html",
    "financial-document-processor", "fix-code-vulnerability", "fix-git", "fix-ocaml-gc",
    "gcode-to-text", "git-leak-recovery", "git-multibranch", "gpt2-codegolf",
    "headless-terminal", "hf-model-inference", "install-windows-3-11", "kv-store-grpc",
    "large-scale-text-editing", "largest-eigenval", "llm-inference-batching-scheduler",
    "log-summary-date-ranges", "mailman", "make-doom-for-mips", "make-mips-interpreter",
    "mcmc-sampling-stan", "merge-diff-arc-agi-task", "model-extraction-relu-logits",
    "modernize-scientific-stack", "mteb-leaderboard", "mteb-retrieve",
    "multi-source-data-merger", "nginx-request-logging", "openssl-selfsigned-cert",
    "overfull-hbox", "password-recovery", "path-tracing", "path-tracing-reverse",
    "polyglot-c-py", "polyglot-rust-c", "portfolio-optimization", "protein-assembly",
    "prove-plus-comm", "pypi-server", "pytorch-model-cli", "pytorch-model-recovery",
    "qemu-alpine-ssh", "qemu-startup", "query-optimize", "raman-fitting", "regex-chess",
    "regex-log", "reshard-c4-data", "rstan-to-pystan", "sam-cell-seg", "sanitize-git-repo",
    "schemelike-metacircular-eval", "sparql-university", "sqlite-db-truncate",
    "sqlite-with-gcov", "torch-pipeline-parallelism", "torch-tensor-parallelism",
    "train-fasttext", "tune-mjcf", "video-processing", "vulnerable-secret",
    "winning-avg-corewars", "write-compressor",
})

#: Invocations whose ``--tasks`` are Terminal-Bench task names: ``run`` with
#: ``-b/--benchmark terminal-bench`` and ``run-streams`` (Terminal-Bench only).
_TB2_INVOCATION = re.compile(
    r"(?<![\w./-])agentsysperf\s+(?:run-streams\b|run\b(?=[^\n]*?(?:-b|--benchmark)[ =]terminal-bench\b))"
    r"[^\n]*"
)
_TASKS_VALUE = re.compile(r"--tasks[ =](\S+)")
#: What the guides write where the reader supplies their own tasks.
_PLACEHOLDER = re.compile(r'^(?:<[^>]*>|"?\$\w+"?|task-[a-z])$')


def test_the_static_tb2_list_holds_the_default_selection():
    from agentsysperf.default_tasks import load_default_task_text

    default = {t.strip() for t in load_default_task_text().replace(",", "\n").split() if t.strip()}
    assert default and default <= TB2_TASKS, sorted(default - TB2_TASKS)


@checkout_only
@pytest.mark.parametrize("doc", DOCS + ("docs/CLI.md",))
def test_documented_tb2_tasks_exist(doc):
    path = REPO_ROOT / doc
    if not path.exists():
        pytest.skip(f"{doc} is not in this checkout")
    problems = []
    lines = path.read_text().splitlines()
    i = 0
    while i < len(lines):
        start = i + 1
        line = lines[i]
        while line.rstrip().endswith("\\") and i + 1 < len(lines):  # shell continuation
            i += 1
            line = line.rstrip()[:-1] + " " + lines[i]
        i += 1
        for m in _TB2_INVOCATION.finditer(line):
            for value in _TASKS_VALUE.findall(m.group(0)):
                for task in value.strip("`").split(","):
                    if task and not _PLACEHOLDER.match(task) and task not in TB2_TASKS:
                        problems.append(f"{doc}:{start}: --tasks {task} is not a terminal-bench-2 task")
    assert not problems, "\n".join(problems)
