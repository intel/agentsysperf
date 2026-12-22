#!/usr/bin/env python3
#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================
"""Public-safety scan of the tracked tree, and optionally of a commit range.

    python scripts/release/leak_check.py                      # every tracked file
    python scripts/release/leak_check.py --commits origin/main..HEAD
    python scripts/release/leak_check.py --commits HEAD       # every commit after the baseline
    python scripts/release/leak_check.py path/a.md path/b.py

What it looks for, by class (every pattern is generic; nothing here names a site,
a host, a person or a product under embargo):

  private_ip   RFC 1918 host addresses (10/8, 172.16/12, 192.168/16) outside test code
               and fixtures. Network ranges written with a mask (``10.0.0.0/8``) and a
               handful of well-known defaults (a Docker bridge gateway, the service VIPs
               Kubernetes distributions mint) are not addresses of anyone's machine.
  home_path    ``/home/<name>`` for a real-looking name (placeholders such as
               ``/home/<user>`` or ``$HOME`` are fine).
  int_host     a host under a corporate domain, except the public web host and
               Kubernetes label keys (``example.intel.com/role=...`` is a label domain,
               not a machine); corporate e-mail addresses.
  int_org      source hosted outside public GitHub: enterprise GitHub hosts
               (``github.<company>.com``), organisations named ``*-sandbox``,
               ``*-innersource``, ``*-internal`` or ``*-restricted``, and ``innersource``.
  marker       confidentiality markers: ``Intel Confidential``, ``NDA``/``CNDA``,
               ``do not publish``, ``internal use only``, ``INTERNAL ONLY``,
               ``not for distribution``, and a stand-alone upper-case ``INTERNAL`` or
               ``CONFIDENTIAL`` (the badge form, as in ``INTERNAL - draft``).
  secret       secret-shaped strings: provider API keys, cloud access keys, GitHub
               tokens, private-key headers, a URL with a password that is not a
               placeholder.
  trailer      ``Co-Authored-By:`` trailers in the commit range (``--commits``).

An allowlist (``scripts/release/leak_check_allow.txt`` by default) exempts a path from
a class with a reason, one per line: ``<path-regex>  <class>  <reason>``. Findings
print as ``path:line: class: snippet`` (secrets redacted) and the exit status is 1
when anything remains.

Which commits ``--commits`` reads. Only this branch's own line: ``git log
--first-parent``, so the commits a merge brings in from another branch are not scanned
here (they are scanned on that branch's own push or pull request), while the merge's
own message is. And only commits after the history baseline
(``scripts/release/history_baseline.txt``): the public release is a squashed export,
and the messages up to the baseline are internal history that never ships. A
repository without the baseline commit (the export, a shallow clone) is scanned over
the whole range; ``--no-baseline`` does the same on purpose.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ALLOWLIST = ROOT / "scripts" / "release" / "leak_check_allow.txt"
DEFAULT_BASELINE = ROOT / "scripts" / "release" / "history_baseline.txt"
_COMMIT_ID = re.compile(r"^[0-9a-f]{40}$")

_TEXT_SUFFIXES = {".py", ".md", ".sh", ".yaml", ".yml", ".toml", ".txt", ".json", ".jsonl",
                  ".tpl", ".sql", ".cfg", ".ini", ".service", ".csv", ".html", ".Dockerfile", ""}
_TEST_PATH = re.compile(r"(^|/)(test_[^/]*\.py|[^/]*_test\.py|conftest\.py|testdata/|fixtures?/)")

_RFC1918 = re.compile(r"(?<![\w.])((?:10|127)\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3})(/\d{1,2})?(?![\w.])")
# Defaults every installation of the respective software shares; not a site's address.
_WELL_KNOWN_IPS = {"172.17.0.1", "10.0.0.0", "10.0.0.1", "10.0.0.2", "10.96.0.1", "10.96.0.10",
                   "10.233.0.1", "10.43.0.1", "10.43.0.10", "192.168.49.2", "192.168.0.1", "192.168.1.1"}
_HOME = re.compile(r"/home/(?!<|\$|\{|user\b|runner\b|you\b|me\b|USER\b|\*)([A-Za-z][A-Za-z0-9_.-]+)")
_INT_HOST = re.compile(r"\b([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.intel\.com)\b(?!/)", re.I)
_INT_MAIL = re.compile(r"\b[\w.+-]+@intel\.com\b", re.I)
_INT_ORG = re.compile(r"github\.[a-z0-9-]+\.com|github\.com/[A-Za-z0-9-]*-(?:sandbox|innersource|internal|restricted)\b|innersource", re.I)
_MARKER = re.compile(r"Intel Confidential|do not publish|internal use only|INTERNAL[ -]ONLY|not for (?:external )?distribution", re.I)
# Upper-case only: a lower-case "nda" is a word in a workload spec, and "internal" is
# ordinary prose ("an internal helper"); the badge forms are written in capitals.
_MARKER_CS = re.compile(r"\bC?NDA\b|\bINTERNAL\b|\bCONFIDENTIAL\b")
_SECRETS = [
    re.compile(r"\bsk-(?!lf-)(?:ant-|proj-)?[A-Za-z0-9_-]{20,}"),
    re.compile(r"\b(?:ghp|gho|ghs|ghu|ghr)_[A-Za-z0-9]{30,}|\bgithub_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{35}"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{4,}"),
]
_DSN_PASSWORD = re.compile(r"\b(?:postgres(?:ql)?|mysql|redis|amqp|https?)://([^:/\s@'\"]+):([^@\s'\"/]+)@", re.I)
_PLACEHOLDER = re.compile(r"^(?:<.*>|\$.*|\{.*|\*+|\.\.\.|x+|pass(?:word)?|secret|token|changeme|example|dummy|placeholder|redacted|user|pass)$", re.I)
# A secret-shaped token that says it is not one: repeated filler, or words such as
# "not-needed", "dummy", "example" inside it.
_FAKE_SECRET = re.compile(r"(.)\1{9,}|not[-_]?needed|local[-_]?only|dummy|example|placeholder|fake|xxxx|test|sample|redacted", re.I)


def _placeholder_password(user: str, pw: str) -> bool:
    return bool(_PLACEHOLDER.match(pw)) or pw == user or len(pw) < 8 or bool(_FAKE_SECRET.search(pw))


def tracked_files() -> list[str]:
    out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], capture_output=True, text=True, check=True).stdout
    return [p for p in out.split("\0") if p]


def load_allowlist(path: Path) -> list[tuple[re.Pattern[str], str, str]]:
    rules = []
    if not path.exists():
        return rules
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 2)
        if len(parts) < 3:
            raise SystemExit(f"{path}: every rule is '<path-regex> <class> <reason>': {raw!r}")
        rules.append((re.compile(parts[0]), parts[1], parts[2]))
    return rules


def allowed(rules, path: str, cls: str) -> bool:
    return any(rx.search(path) and (c == cls or c == "*") for rx, c, _ in rules)


def scan_line(path: str, line: str) -> list[tuple[str, str]]:
    hits: list[tuple[str, str]] = []
    if not _TEST_PATH.search(path):
        for m in _RFC1918.finditer(line):
            ip, mask = m.group(1), m.group(2)
            if mask or ip in _WELL_KNOWN_IPS or ip.startswith("127."):
                continue
            hits.append(("private_ip", ip))
    for m in _HOME.finditer(line):
        hits.append(("home_path", m.group(0)))
    for m in _INT_HOST.finditer(line):
        if m.group(1).lower() != "www.intel.com":
            hits.append(("int_host", m.group(1)))
    for m in _INT_MAIL.finditer(line):
        hits.append(("int_host", m.group(0)))
    for m in _INT_ORG.finditer(line):
        hits.append(("int_org", m.group(0)))
    for m in _MARKER.finditer(line):
        hits.append(("marker", m.group(0)))
    for m in _MARKER_CS.finditer(line):
        hits.append(("marker", m.group(0)))
    for rx in _SECRETS:
        for m in rx.finditer(line):
            if _FAKE_SECRET.search(m.group(0)):
                continue
            hits.append(("secret", m.group(0)[:6] + "<redacted>"))
    for m in _DSN_PASSWORD.finditer(line):
        if not _placeholder_password(m.group(1), m.group(2)) and not _TEST_PATH.search(path):
            hits.append(("secret", "url-with-password <redacted>"))
    return hits


def scan_files(paths: list[str], rules) -> list[str]:
    findings = []
    for rel in paths:
        p = ROOT / rel
        if not p.is_file() or p.suffix not in _TEXT_SUFFIXES and p.name not in ("Dockerfile", "docker"):
            continue
        try:
            text = p.read_text(errors="replace")
        except OSError:
            continue
        if "\0" in text[:4096]:
            continue
        for i, line in enumerate(text.splitlines(), 1):
            for cls, what in scan_line(rel, line):
                if allowed(rules, rel, cls):
                    continue
                snippet = line.strip()
                if cls == "secret":
                    snippet = what
                findings.append(f"{rel}:{i}: {cls}: {what} | {snippet[:120]}")
    return findings


def read_baseline(path: Path) -> str | None:
    """The commit id ``path`` names (its one non-comment line), or None without the file.

    A full id, not a ref: a branch or tag would move, and a baseline that moves on its own
    takes commits out of the scan without anyone deciding to."""
    if not path.exists():
        return None
    lines = [s for s in (raw.strip() for raw in path.read_text().splitlines())
             if s and not s.startswith("#")]
    if len(lines) != 1 or not _COMMIT_ID.match(lines[0]):
        raise SystemExit(f"{path}: must name exactly one full 40-character commit id; got {lines!r}")
    return lines[0]


def _has_commit(rev: str) -> bool:
    return subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", f"{rev}^{{commit}}"],
                          capture_output=True).returncode == 0


def scan_commits(rng: str, baseline: str | None = None) -> list[str]:
    """Findings in the messages of ``rng``'s first-parent commits after ``baseline``."""
    cmd = ["git", "-C", str(ROOT), "log", "--first-parent", "--format=%H%n%B%n==END==", rng]
    if baseline:
        if _has_commit(baseline):
            cmd.append(f"^{baseline}")
        else:
            print(f"history baseline {baseline[:12]} is not in this repository; "
                  f"every commit in {rng} is scanned", file=sys.stderr)
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    findings = []
    for block in out.split("==END==\n"):
        if not block.strip():
            continue
        sha, _, body = block.partition("\n")
        for line in body.splitlines():
            if re.match(r"^\s*Co-Authored-By:", line, re.I):
                findings.append(f"commit {sha[:12]}: trailer: {line.strip()}")
            for cls, what in scan_line("<commit>", line):
                if cls in ("int_host", "int_org", "marker", "secret", "private_ip", "home_path"):
                    if cls == "int_host" and re.match(r"^\s*Signed-off-by:", line, re.I):
                        continue  # the DCO sign-off names the author
                    findings.append(f"commit {sha[:12]}: {cls}: {what} | {line.strip()[:120]}")
    return findings


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("paths", nargs="*", help="files to scan (default: every tracked file)")
    ap.add_argument("--commits", help="a git revision range whose messages are scanned too "
                    "(first-parent commits after the history baseline)")
    ap.add_argument("--allowlist", type=Path, default=DEFAULT_ALLOWLIST)
    ap.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE,
                    help="file naming the last commit whose message is not scanned")
    ap.add_argument("--no-baseline", action="store_true",
                    help="with --commits, scan the history before the baseline too")
    ns = ap.parse_args(argv)
    rules = load_allowlist(ns.allowlist)
    paths = ns.paths or tracked_files()
    findings = scan_files(paths, rules)
    if ns.commits:
        baseline = None if ns.no_baseline else read_baseline(ns.baseline)
        findings.extend(scan_commits(ns.commits, baseline))
    for f in findings:
        print(f)
    print(f"{len(paths)} files scanned, {len(findings)} findings", file=sys.stderr)
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
