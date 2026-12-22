#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""Pins the L3 ``target`` grammar to flags perf will actually accept.

``cgroup:<PATH>`` is documented in the README and in the probe's own docstring, and
it emitted a bare ``--cgroup PATH``. perf only supports cgroup monitoring in
system-wide mode, so without ``-a`` it exits with a usage dump and counts nothing —
this documented target could never have produced a row (verified on perf 6.8.12).

Cgroup scoping matters more than any other target here: it is the one that makes
the counters describe the task instead of the node, which is what
``_attribution_guard`` and ``counters_are_span_scoped`` are built around.
"""

from __future__ import annotations

import pytest

from agentsysperf.measurements.l3_perf._perf_subprocess import (
    parse_perf_csv_interval,
    parse_perf_csv_summary,
    target_to_perf_args,
)


def test_cgroup_target_requests_system_wide_mode():
    """Without -a, perf prints usage instead of counting."""
    assert target_to_perf_args("cgroup:/kubepods/podabc") == [
        "-a", "--cgroup", "/kubepods/podabc",
    ]


@pytest.mark.parametrize("target,expected", [
    (None, ["-a"]),
    ("system", ["-a"]),
    ("pid:123", ["-p", "123"]),
    ("bogus", ["-a"]),  # documented soft fallback
])
def test_the_other_targets_are_unchanged(target, expected):
    assert target_to_perf_args(target) == expected


def test_cgroup_output_does_not_shift_the_event_column():
    """`--cgroup` adds a column, so check the parsers still find the event.

    Enabling a target whose output the parser misreads would be worse than
    leaving it broken: a loud failure becomes a wrong number. Both lines below
    are verbatim perf 6.8.12 output — the cgroup name lands *after* the event.
    """
    summary = "5619692480,,cycles,/,176910893330,100.00,,"
    assert parse_perf_csv_summary(summary) == ({"cycles": 5619692480.0}, [])

    interval = "0.100155267,551510474,,cycles,/,61715863817,100.00,,"
    assert parse_perf_csv_interval(interval) == [(0.100155267, "cycles", 551510474.0)]


def test_non_cgroup_output_parses_identically():
    """The same two parsers, same events, one fewer column."""
    assert parse_perf_csv_summary("2424942546,,cycles,176797511173,100.00,,") == (
        {"cycles": 2424942546.0}, []
    )
    assert parse_perf_csv_interval(
        "0.100184134,605472198,,cycles,61110539779,100.00,,"
    ) == [(0.100184134, "cycles", 605472198.0)]


# ── counter-enabled fractions ───────────────────────────────────────────────
#
# Real `perf stat -a -I 500 -e cycles,instructions,cache-misses -x,` output from
# this node. Column layout: ts, value, unit, event, run_time, enabled%, metric.
_INTERVAL_WITH_ENABLED = """\
0.500538732,1462277623,,cycles,214223673448,100.00,,
0.500538732,861900024,,instructions,214222937477,100.00,0.59,insn per cycle
0.500538732,20418050,,cache-misses,214222719990,100.00,,
1.001348427,1258162042,,cycles,192297341688,41.00,,
1.001348427,721844327,,instructions,192297325607,62.00,0.57,insn per cycle
1.001348427,17485739,,cache-misses,192297320982,56.00,,
"""


def test_the_enabled_percentage_is_read_per_row():
    """Column 5 of the interval log, which the value parser drops on the floor."""
    from agentsysperf.measurements.l3_perf._perf_subprocess import (
        parse_perf_csv_enabled,
    )
    got = parse_perf_csv_enabled(_INTERVAL_WITH_ENABLED)
    assert got[(0.500538732, "cycles")] == 100.0
    assert got[(1.001348427, "cycles")] == 41.0
    assert got[(1.001348427, "instructions")] == 62.0
    assert len(got) == 6


def test_the_value_parser_is_unchanged_by_the_companion():
    """Its tuple arity is unpacked at two call sites and faked by a monkeypatch."""
    from agentsysperf.measurements.l3_perf._perf_subprocess import (
        parse_perf_csv_interval,
    )
    rows = parse_perf_csv_interval(_INTERVAL_WITH_ENABLED)
    assert all(len(r) == 3 for r in rows)
    assert (1.001348427, "cycles", 1258162042.0) in rows


def test_an_unparseable_fraction_is_omitted_not_assumed_healthy():
    """Defaulting absent to 100% would clear exactly the corrupt captures."""
    from agentsysperf.measurements.l3_perf._perf_subprocess import (
        parse_perf_csv_enabled,
    )
    assert parse_perf_csv_enabled("0.5,123,,cycles,999,,\n") == {}
    assert parse_perf_csv_enabled("0.5,123,,cycles,999\n") == {}      # short row
    assert parse_perf_csv_enabled("# comment\n") == {}


def test_a_not_counted_row_carries_no_fraction():
    from agentsysperf.measurements.l3_perf._perf_subprocess import (
        parse_perf_csv_enabled,
    )
    text = "0.5,<not counted>,,cycles,999,100.00,,\n"
    assert parse_perf_csv_enabled(text) == {}
