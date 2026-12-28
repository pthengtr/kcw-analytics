"""Snapshot refresh against a fake PARTS9: late, corrected, deleted and future bills."""

import sqlite3
from contextlib import contextmanager
from datetime import date

import pytest

import src.kcw.product_insight_snapshot as snapmod
from src.kcw.product_insight_generate import snap_max_billdate
from src.kcw.product_insight_store import snap_path
from src.kcw.product_insight_worker import _snap_bill_index, _snap_line_changes


def line(bcode, billno, day, qty=1, amount=10.0):
    return (bcode, billno, date.fromisoformat(day), qty, "PC", amount, amount, "1")


class FakeEngine:
    """Answers the two line queries; header and stock pulls are patched out."""

    def __init__(self, sidet=(), pidet=()):
        self.sidet, self.pidet = list(sidet), list(pidet)

    @contextmanager
    def connect(self):
        yield self

    def execute(self, sql, params=None):
        return iter(self.sidet if "SIDET" in str(sql) else self.pidet)


@pytest.fixture
def parts9(tmp_path, monkeypatch):
    monkeypatch.setenv("PRODUCT_INSIGHTS_SNAP_DIR", str(tmp_path))
    path = snap_path("s1")
    path.parent.mkdir(parents=True)
    conn = sqlite3.connect(path)
    snapmod._init_snap_schema(conn)
    conn.executemany(
        "INSERT INTO meta VALUES (?,?)",
        [("site", "hq"), ("sites", "hq,syp"), ("cutoff", "2021-10-04")],
    )
    conn.commit()
    conn.close()
    engines = {"hq": FakeEngine(), "syp": FakeEngine()}

    def engine(site):
        if engines[site] is None:
            raise ConnectionError(f"{site} offline")
        return engines[site]

    clock = iter(f"2026-12-{d:02d}T19:00:00+07:00" for d in range(1, 29))
    monkeypatch.setattr(snapmod, "mssql_engine", engine)
    monkeypatch.setattr(snapmod, "utc_now_iso", lambda: next(clock))
    monkeypatch.setattr(snapmod, "_extract_account_headers", lambda *a, **k: 0)
    monkeypatch.setattr(snapmod, "_extract_icmas_for_bcodes", lambda *a, **k: 0)
    return engines


def lines(table="pidet"):
    conn = sqlite3.connect(snap_path("s1"))
    try:
        return sorted(
            conn.execute(f"SELECT src_site, bcode, billno, billdate, qty FROM {table}").fetchall()
        )
    finally:
        conn.close()


def refresh():
    snapmod.refresh_snapshot_incremental(snap="s1")


def test_late_corrected_and_deleted_bills_are_reconciled(parts9):
    hq = parts9["hq"]
    keep = [line(f"K{i}", f"B{i}", "2026-11-20") for i in range(40)]
    hq.pidet = keep + [line("P1", "DC1", "2050-11-20"), line("P2", "GONE", "2025-05-01")]
    refresh()
    first = _snap_line_changes("s1")
    assert set(first.values()) == {"2026-12-01T19:00:00+07:00"}

    # DC1 corrected, GONE deleted, LATE entered weeks after its bill date.
    hq.pidet = keep + [line("P1", "DC1", "2026-11-20"), line("P3", "LATE", "2026-10-02")]
    refresh()
    got = [r for r in lines() if r[1].startswith("P")]
    assert got == [
        ("hq", "P1", "DC1", "2026-11-20", 1.0),
        ("hq", "P3", "LATE", "2026-10-02", 1.0),
    ]
    changes = _snap_line_changes("s1")
    assert {b for b, at in changes.items() if at.startswith("2026-12-02")} == {"P1", "P2", "P3"}


def test_unchanged_and_duplicate_lines_are_left_alone(parts9):
    parts9["hq"].sidet = [line("A", "S1", "2026-11-01")] * 2 + [line("B", "S2", "2026-11-02")]
    refresh()
    refresh()
    assert len(lines("sidet")) == 3
    assert set(_snap_line_changes("s1").values()) == {"2026-12-01T19:00:00+07:00"}


def test_syp_offline_does_not_stop_hq_and_catches_up(parts9):
    syp = parts9["syp"]
    parts9["hq"].sidet = [line("A", "S1", "2026-12-14")]
    syp.sidet = [line("A", "T1", "2026-12-14")]
    parts9["syp"] = None
    refresh()
    assert [r[0] for r in lines("sidet")] == ["hq"]
    parts9["syp"] = syp
    refresh()
    assert [r[0] for r in lines("sidet")] == ["hq", "syp"]
    assert _snap_line_changes("s1", src_site="syp") == {"A": "2026-12-02T19:00:00+07:00"}


def test_hq_offline_fails_the_refresh(parts9):
    parts9["hq"] = None
    with pytest.raises(ConnectionError):
        refresh()


def test_short_parts9_read_deletes_nothing(parts9):
    parts9["hq"].pidet = [line(f"K{i}", f"B{i}", "2026-11-20") for i in range(20)]
    refresh()
    parts9["hq"].pidet = parts9["hq"].pidet[:5]
    with pytest.raises(RuntimeError, match="refusing to delete"):
        refresh()
    assert len(lines()) == 20


def test_future_bill_dates_do_not_set_the_mark(parts9):
    parts9["hq"].pidet = [line("P1", "DC1", "2050-11-20"), line("P1", "OK", "2026-11-19")]
    refresh()
    conn = sqlite3.connect(snap_path("s1"))
    assert snap_max_billdate(conn, today=date(2026, 12, 28)) == "2026-11-19"
    conn.close()
    _facts, index = _snap_bill_index("s1")
    assert index == [("P1", "2026-11-19", 2)]
