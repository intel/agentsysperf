#!/usr/bin/env python3
#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Render every dashboard page headless and fail on any exception.

A Streamlit page is only exercised when someone clicks it, so a broken branch can
sit undetected behind a nav item. Worse, the failure mode that motivated this
script is not an exception at all: a chart fed a wrong dict key renders a flat
zero series that reads as a *result*. So this checks two things per page —
no exception, and (for pages that guard themselves) no "all values are zero"
warning box.

    python scripts/check_dashboard_pages.py multinode_demo.py
    python scripts/check_dashboard_pages.py multinode_demo.py --page Dashboard

Exits non-zero if any page raises.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Pages worth checking by default: the Dashboard (whose scaling chart is the
# silent-zero risk) and the multinode Cluster pages, which shell out to ssh and
# read sweep metadata that older sweeps do not carry.
DEFAULT_PAGES = (
    "Dashboard",
    "Cluster::Node Inventory",
    "Cluster::Pre-flight (All Nodes)",
    "Cluster::Hardware Baselines (All Nodes)",
    "Cluster::Node Attribution",
    "Architecture",
    "Terminal-Bench::Scaling",
)


def all_pages(app: Path) -> list[str]:
    """Every ``section::page`` key the app's own nav declares.

    Read from the source with ``ast``, not by importing the app — importing it
    executes the whole Streamlit script. The curated DEFAULT_PAGES list missed a
    page that failed for a real user, which is the argument for sweeping all of
    them.
    """
    import ast

    tree = ast.parse(app.read_text())
    for node in ast.walk(tree):
        if (isinstance(node, ast.Assign)
                and any(getattr(t, "id", None) == "_NAV_PAGES" for t in node.targets)):
            nav = ast.literal_eval(node.value)
            break
    else:
        raise SystemExit(f"no _NAV_PAGES literal found in {app}")

    keys: list[str] = []
    for section, leaves in nav.items():
        keys.extend(f"{section}::{leaf}" for leaf in leaves) if leaves else keys.append(section)
    return keys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("app", help="path to the Streamlit script")
    ap.add_argument("--page", action="append", default=[],
                    help="page key to check (repeatable); defaults to the built-in list")
    ap.add_argument("--all", action="store_true",
                    help="check every page declared in the app's _NAV_PAGES")
    ap.add_argument("--timeout", type=float, default=180.0)
    args = ap.parse_args(argv)

    from streamlit.testing.v1 import AppTest

    app = Path(args.app).resolve()
    pages = args.page or (all_pages(app) if args.all else list(DEFAULT_PAGES))

    def widget_count(at) -> int:
        return (len(at.markdown) + len(at.metric) + len(at.dataframe)
                + len(at.info) + len(at.warning) + len(at.error))

    # Calibrate what "nothing rendered" looks like. The sidebar renders on every
    # page, so a fixed threshold cannot tell a stale page key from a real page —
    # measure the chrome once, with a key no branch can match.
    _cal = AppTest.from_file(str(app), default_timeout=args.timeout)
    _cal.session_state["nav_page"] = "__no_such_page__"
    _cal.run()
    chrome = widget_count(_cal)
    print(f"(sidebar chrome alone renders {chrome} widgets; "
          f"a page must exceed that)\n")

    failed = []
    for page in pages:
        # A fresh AppTest per page: session_state carries the nav selection, and
        # reusing one instance would also reuse cached probe results.
        at = AppTest.from_file(str(app), default_timeout=args.timeout)
        at.session_state["nav_page"] = page
        t0 = time.time()
        at.run()
        dt = time.time() - t0
        if at.exception:
            failed.append(page)
            print(f"FAIL  {page}  ({dt:.1f}s)")
            for exc in at.exception:
                print("      " + (exc.value or "").strip()[:600].replace("\n", "\n      "))
            continue
        # A page key with no matching dispatch branch renders nothing and raises
        # nothing, so it would otherwise pass.
        widgets = widget_count(at)
        if widgets <= chrome:
            failed.append(page)
            print(f"FAIL  {page}  ({dt:.1f}s)  rendered {widgets} widgets vs "
                  f"{chrome} of chrome — no dispatch branch matches this key?")
            continue
        zeros = [w.value for w in at.warning if "zero" in (w.value or "").lower()]
        print(f"ok    {page}  ({dt:.1f}s)  markdown={len(at.markdown)} "
              f"metric={len(at.metric)} error={len(at.error)} warn={len(at.warning)}"
              + ("  [ALL-ZERO SERIES]" if zeros else ""))
        for z in zeros:
            print(f"      ^ {z.strip()[:200]}")

    print(f"\n{len(pages) - len(failed)}/{len(pages)} pages rendered")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
