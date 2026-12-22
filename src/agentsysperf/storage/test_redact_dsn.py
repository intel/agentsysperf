#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""The PostgreSQL store never shows its password: ``redact_dsn`` masks every way
libpq can read one, and a DSN libpq cannot parse does not surface its text.

Run: pytest src/agentsysperf/storage/test_redact_dsn.py -q
"""
from __future__ import annotations

import pytest

from agentsysperf.storage.errors import StoreError
from agentsysperf.storage.postgres_store import PostgresResultStore, redact_dsn


@pytest.mark.parametrize("dsn, shown", [
    ("postgresql://u:plain@h:5432/db?sslmode=require",
     "postgresql://u:***@h:5432/db?sslmode=require"),
    # libpq takes '#' and '?' as part of the password; urlsplit does not.
    ("postgresql://u:pa#ss@h/db", "postgresql://u:***@h/db"),
    ("postgresql://u:pa?ss@h/db", "postgresql://u:***@h/db"),
    # Malformed (libpq splits at the first '@'), but the whole password stays hidden.
    ("postgresql://u:p@ss@h/db", "postgresql://u:***@h/db"),
    ("postgresql://u:pa/ss@h/db", "postgresql://u:***@h/db"),
    ("postgresql://u:pw@h1:5432,h2:5433/db", "postgresql://u:***@h1:5432,h2:5433/db"),
    ("postgresql:///db?host=/tmp&password=a#b&port=5", "postgresql:///db?host=/tmp&password=***&port=5"),
    # Nothing to mask.
    ("postgresql://u@h:5432/db", "postgresql://u@h:5432/db"),
    ("postgresql://h:5432/db", "postgresql://h:5432/db"),
    ("postgresql:///db?host=/tmp", "postgresql:///db?host=/tmp"),
])
def test_redact_dsn_masks_every_reading_of_the_password(dsn, shown):
    assert redact_dsn(dsn) == shown


def test_an_unparseable_dsn_does_not_quote_its_password():
    pytest.importorskip("psycopg")
    # libpq's own error would read: invalid percent-encoded token: "pa%zzSEKRIT"
    with pytest.raises(StoreError) as exc:
        PostgresResultStore(dsn="postgresql://u:pa%zzSEKRIT@127.0.0.1:1/db")
    assert "SEKRIT" not in str(exc.value)
    assert exc.value.__cause__ is None and exc.value.__suppress_context__
