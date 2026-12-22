#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================
"""The two release gates refuse what they say they refuse, and the tree passes both.

    python -m pytest scripts/

Probe strings are assembled at run time, so this file carries none of the shapes it
tests and stays clean under the gate it exercises.
"""
from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"release_{name}", HERE / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


leak_check = _load("leak_check")
doc_refcheck = _load("doc_refcheck")

HOME = "/ho" + "me/"
CORP = "intel" + ".com"


@pytest.mark.parametrize("line, cls", [
    ("addr = '10.20." + "30.40'", "private_ip"),
    ("addr = '192.168." + "7.20'", "private_ip"),
    (f"path = '{HOME}jdoe/data'", "home_path"),
    (f"host = 'build.lab.{CORP}'", "int_host"),
    ("mail = 'someone@" + CORP + "'", "int_host"),
    ("url = 'https://github.com/acme-" + "sandbox/tool'", "int_org"),
    ("url = 'https://github." + "acme.com/team/tool'", "int_org"),
    ("# " + "INTER" + "NAL - draft", "marker"),
    ("# Intel " + "Confidential", "marker"),
    ("# do not " + "publish", "marker"),
    ("token = 'gh" + "p_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8'", "secret"),
    ("dsn = 'postgresql://asp:" + "Zq7wR2kLp9vX" + "@db:5432/x'", "secret"),
])
def test_each_class_is_found(line, cls):
    assert cls in {c for c, _ in leak_check.scan_line("pkg/module.py", line)}


@pytest.mark.parametrize("line", [
    f"path = '{HOME}<user>/.agentsysperf'",
    f"label = 'agentsysperf.{CORP}/images=2.0'",
    f"url = 'https://www.{CORP}/content/security.html'",
    "cidr = '10.0.0.0/8'",
    "gateway = '172.17.0.1'",
    "an internal helper, kept private to the module",
    "values: [saas, employment, nda, vendor]",
    "dsn = 'postgresql://user:<password>@host:5432/db'",
    "key = 'sk-" + "x" * 24 + "'",
])
def test_placeholders_defaults_and_label_domains_pass(line):
    assert leak_check.scan_line("pkg/module.py", line) == []


def test_addresses_in_test_code_are_fixtures_not_hosts():
    assert leak_check.scan_line("pkg/test_module.py", "ip = '10.20." + "30.40'") == []


def test_attribution_trailers_in_a_commit_range_are_found(tmp_path, monkeypatch):
    git = ["git", "-C", str(tmp_path), "-c", "user.name=A", "-c", "user.email=a@example.org"]
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "f").write_text("x\n")
    subprocess.run([*git, "add", "f"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "base"], check=True)
    (tmp_path / "f").write_text("y\n")
    trailer = "Co-" + "Authored-By: Someone <s@example.org>"
    subprocess.run([*git, "commit", "-q", "-am", f"change\n\n{trailer}"], check=True)
    monkeypatch.setattr(leak_check, "ROOT", tmp_path)
    found = leak_check.scan_commits("HEAD~1..HEAD")
    assert len(found) == 1 and "trailer" in found[0]


TRAILER = "Co-" + "Authored-By: Someone <s@example.org>"


class _Repo:
    """A throwaway repository, made the one leak_check reads, with chosen messages."""

    def __init__(self, path: Path, monkeypatch):
        self.path = path
        subprocess.run(["git", "init", "-q", "-b", "main", str(path)], check=True)
        monkeypatch.setattr(leak_check, "ROOT", path)
        self.commit("base")

    def git(self, *args: str) -> str:
        return subprocess.run(["git", "-C", str(self.path), "-c", "user.name=A",
                               "-c", "user.email=a@example.org", *args],
                              capture_output=True, text=True, check=True).stdout.strip()

    def commit(self, message: str) -> str:
        self.git("commit", "-q", "--allow-empty", "-m", message)
        return self.git("rev-parse", "HEAD")


def test_a_merge_does_not_bring_another_lines_messages_into_this_scan(tmp_path, monkeypatch):
    """The trunk once merged main only to record its history, and the push of that merge
    failed on main's trailers. The merged commits are their own line's authorship, read
    on that line's own push; the merge's message is this branch's and is still read."""
    repo = _Repo(tmp_path, monkeypatch)
    repo.git("checkout", "-q", "-b", "side")
    repo.commit(f"side change\n\n{TRAILER}")
    repo.git("checkout", "-q", "main")
    repo.commit("main change")
    repo.git("merge", "-q", "--no-ff", "-m", "record side's history", "side")
    assert leak_check.scan_commits("HEAD~1..HEAD") == []
    assert len(leak_check.scan_commits("main~1..side")) == 1     # where the side line is pushed
    repo.git("commit", "-q", "--amend", "-m", f"record side's history\n\n{TRAILER}")
    found = leak_check.scan_commits("HEAD~1..HEAD")
    assert len(found) == 1 and "trailer" in found[0]


def test_history_up_to_the_baseline_is_not_read_and_every_commit_after_it_is(tmp_path, monkeypatch):
    repo = _Repo(tmp_path, monkeypatch)
    old = repo.commit(f"earlier history\n\n{TRAILER}")
    repo.commit("clean")
    assert leak_check.scan_commits("HEAD", old) == []
    assert leak_check.scan_commits("HEAD~2..HEAD", old) == []    # a range reaching behind it too
    repo.commit(f"after the baseline\n\n{TRAILER}")
    assert len(leak_check.scan_commits("HEAD", old)) == 1
    assert len(leak_check.scan_commits("HEAD")) == 2             # --no-baseline


def test_a_baseline_this_repository_lacks_leaves_the_whole_range_read(tmp_path, monkeypatch, capsys):
    """The squashed export does not hold the trunk's baseline commit. The gate then reads
    every commit it was asked to, never fewer."""
    repo = _Repo(tmp_path, monkeypatch)
    repo.commit(f"change\n\n{TRAILER}")
    assert len(leak_check.scan_commits("HEAD", "f" * 40)) == 1
    assert "not in this repository" in capsys.readouterr().err


@pytest.mark.parametrize("body", ["main\n", "abc1234\n", "# a comment only\n",
                                  "a" * 40 + "\n" + "b" * 40 + "\n"])
def test_a_baseline_names_exactly_one_full_commit_id(tmp_path, body):
    """Not a ref: a branch or tag moves on its own, and every move takes commits out of
    the scan without anyone deciding to."""
    (tmp_path / "baseline.txt").write_text(body)
    with pytest.raises(SystemExit, match="one full 40-character commit id"):
        leak_check.read_baseline(tmp_path / "baseline.txt")
    (tmp_path / "baseline.txt").write_text("# why\n" + "a" * 40 + "\n")
    assert leak_check.read_baseline(tmp_path / "baseline.txt") == "a" * 40
    assert leak_check.read_baseline(tmp_path / "absent.txt") is None


def test_ci_reads_a_pull_requests_commits_from_its_head_not_from_the_merge_ref():
    """A first-parent walk from the merge ref a pull_request job checks out follows the
    base and reads none of the pull request's commits: a gate that passes because it
    looked at nothing. A new branch (no "before") still has its commits read."""
    ci = yaml.safe_load((REPO / ".github" / "workflows" / "ci.yml").read_text())
    (step,) = [s for s in ci["jobs"]["docs"]["steps"] if "leak_check.py" in s.get("run", "")]
    assert "github.event.pull_request.head.sha" in step["run"]
    pushed, new_branch = step["run"].split("else")
    assert "--commits" in pushed and "--commits" in new_branch


def test_a_broken_reference_is_found_in_links_inline_code_and_fences(tmp_path, monkeypatch):
    (tmp_path / "docs").mkdir()
    (tmp_path / "deploy" / "chart").mkdir(parents=True)
    (tmp_path / "docs" / "OK.md").write_text("# ok\n")
    (tmp_path / "docs" / "guide.md").write_text(
        "See [ok](OK.md) and [gone](GONE.md), `docs/ALSO_GONE.md` and `<your>/x.md`.\n"
        "```bash\n"
        "helm install x deploy/chart -f deploy/chart/presets/missing.yaml\n"
        "```\n"
    )
    monkeypatch.setattr(doc_refcheck, "ROOT", tmp_path)
    problems = doc_refcheck.check("docs/guide.md")
    assert sorted(p.split(": ", 1)[1] for p in problems) == [
        "GONE.md", "deploy/chart/presets/missing.yaml", "docs/ALSO_GONE.md"]


def test_only_the_newest_changelog_entry_is_held_to_this_tree(tmp_path, monkeypatch):
    (tmp_path / "CHANGELOG.md").write_text(
        "# Changelog\n\n## 2.0.0\n\n- `docs/NEW.md` is added.\n\n"
        "## 1.0.0\n\n- `docs/OLD.md` is fixed.\n")
    monkeypatch.setattr(doc_refcheck, "ROOT", tmp_path)
    assert [p.split(": ", 1)[1] for p in doc_refcheck.check("CHANGELOG.md")] == ["docs/NEW.md"]
    (tmp_path / "NOTES.md").write_text((tmp_path / "CHANGELOG.md").read_text())
    assert len(doc_refcheck.check("NOTES.md")) == 2  # the rule is the changelog's alone


checkout_only = pytest.mark.skipif(not (REPO / ".git").exists(), reason="not a git checkout")


@checkout_only
def test_the_tracked_tree_passes_the_leak_check(capsys):
    assert leak_check.main([]) == 0, capsys.readouterr().out


@checkout_only
def test_every_commit_message_after_the_history_baseline_passes_the_leak_check():
    """What CI reads on a new branch. In a clone without the baseline commit (shallow, or
    the export) every reachable commit is read instead."""
    baseline = leak_check.read_baseline(leak_check.DEFAULT_BASELINE)
    assert baseline is not None, "scripts/release/history_baseline.txt is missing"
    assert leak_check.scan_commits("HEAD", baseline) == []


@checkout_only
def test_every_path_a_shipped_document_names_exists(capsys):
    assert doc_refcheck.main([]) == 0, capsys.readouterr().out
