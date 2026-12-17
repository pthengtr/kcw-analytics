from src.kcw.vat_sync import (
    HQ_VAT_TABLES,
    SYP_VAT_TABLES,
    _align_fact_frame,
    daily_pipeline_busy,
    run_sync_vat,
)
import pandas as pd
import pytest


def test_vat_tables_cover_purchase_and_sales():
    assert HQ_VAT_TABLES == ("PIMAS", "PIDET", "SIDET", "SIMAS")
    assert SYP_VAT_TABLES == ("SIDET", "SIMAS")


def test_align_fact_frame_drops_unknown_columns():
    df = pd.DataFrame(
        {
            "BILLDATE": ["2026-12-17"],
            "BILLNO": ["T-1"],
            "EXTRA": ["x"],
        }
    )
    aligned = _align_fact_frame(df, {"BILLDATE", "BILLNO"}, "fact_sales_bills_all.csv")
    assert list(aligned.columns) == ["BILLDATE", "BILLNO"]


def test_align_fact_frame_requires_billdate():
    df = pd.DataFrame({"BILLNO": ["T-1"]})
    with pytest.raises(ValueError, match="BILLDATE"):
        _align_fact_frame(df, {"BILLNO"}, "fact_sales_bills_all.csv")


def test_run_sync_vat_refuses_when_daily_pipeline_busy(monkeypatch):
    monkeypatch.setattr("src.kcw.vat_sync.daily_pipeline_busy", lambda: True)
    with pytest.raises(RuntimeError, match="daily pipeline"):
        run_sync_vat()


def test_run_sync_vat_extracts_hq_and_syp(monkeypatch):
    calls: list[tuple] = []

    monkeypatch.setattr("src.kcw.vat_sync.daily_pipeline_busy", lambda: False)
    monkeypatch.setattr("src.kcw.vat_sync.skip_syp_live", lambda: False)
    monkeypatch.setattr(
        "src.kcw.vat_sync.extract_tables",
        lambda site, tables=None: calls.append(("extract", site, tables)),
    )
    monkeypatch.setattr(
        "src.kcw.vat_sync.upload_raw_specs",
        lambda specs, label=None: calls.append(("upload", label)),
    )
    monkeypatch.setattr(
        "src.kcw.vat_sync.upload_simas_sidet",
        lambda: calls.append(("simas",)),
    )
    monkeypatch.setattr(
        "src.kcw.vat_sync.rebuild_curated_sales",
        lambda: calls.append(("rebuild",)),
    )
    monkeypatch.setattr(
        "src.kcw.vat_sync.run_catchup",
        lambda: {"days": 1},
    )
    monkeypatch.setattr(
        "src.kcw.vat_sync.upload_vat_sales_facts",
        lambda: [{"main_table": "curated_kcw.fact_sales_all", "main_rows": 2}],
    )

    summary = run_sync_vat()
    assert calls[0] == ("extract", "hq", HQ_VAT_TABLES)
    assert calls[1] == ("extract", "syp", SYP_VAT_TABLES)
    assert ("rebuild",) in calls
    assert summary["skipped_syp"] is False


def test_run_sync_vat_skips_live_syp(monkeypatch):
    sites: list[str] = []
    monkeypatch.setattr("src.kcw.vat_sync.daily_pipeline_busy", lambda: False)
    monkeypatch.setattr("src.kcw.vat_sync.skip_syp_live", lambda: True)
    monkeypatch.setattr(
        "src.kcw.vat_sync.extract_tables",
        lambda site, tables=None: sites.append(site),
    )
    monkeypatch.setattr("src.kcw.vat_sync.upload_raw_specs", lambda *a, **k: None)
    monkeypatch.setattr("src.kcw.vat_sync.upload_simas_sidet", lambda: None)
    monkeypatch.setattr("src.kcw.vat_sync.rebuild_curated_sales", lambda: None)
    monkeypatch.setattr("src.kcw.vat_sync.run_catchup", lambda: {})
    monkeypatch.setattr("src.kcw.vat_sync.upload_vat_sales_facts", lambda: [])

    summary = run_sync_vat()
    assert sites == ["hq"]
    assert summary["skipped_syp"] is True


def test_daily_pipeline_busy_reads_process_list(monkeypatch):
    class Result:
        def __init__(self, returncode=1, stdout=""):
            self.returncode = returncode
            self.stdout = stdout

    def fake_run(cmd, **kwargs):
        if cmd[:3] == ["systemctl", "--user", "is-active"]:
            return Result(1)
        return Result(0, "bash /home/hqadmin/projects/kcw-analytic/worker_tasks/linux/hq_raw.sh\n")

    monkeypatch.setattr("src.kcw.vat_sync.subprocess.run", fake_run)
    assert daily_pipeline_busy() is True
