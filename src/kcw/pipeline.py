"""CLI entrypoints for BAT / Claude Cowork: extract, tar catch-up, gap-check."""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path


def _setup_path() -> None:
    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def cmd_gap_check(_args: argparse.Namespace) -> int:
    from src.kcw import paths
    from src.kcw.tar import eligible_max_billdate, load_raw_csvs, max_fin_billdate, prepare_eligible_frames

    raw = paths.raw_dir()
    print(f"raw_dir={raw}")
    data = load_raw_csvs(raw)
    hq, syp = prepare_eligible_frames(data)
    eligible_end = eligible_max_billdate(hq, syp)
    max_fin = max_fin_billdate()
    today = date.today()
    print(f"today={today}")
    print(f"eligible_max_raw_billdate={eligible_end}")
    print(f"max_fin_billdate={max_fin}")
    if max_fin and eligible_end and max_fin < eligible_end:
        lag = (eligible_end - max_fin).days
        print(f"GAP: billgen lags raw by {lag} day(s) — run: python -m src.kcw.pipeline tar --catch-up")
        return 2
    if max_fin and eligible_end and max_fin == eligible_end:
        print("OK: billgen caught up to latest eligible raw billdate")
        return 0
    print("OK: no lag detected (or empty fin / raw)")
    return 0


def cmd_extract(args: argparse.Namespace) -> int:
    from src.kcw.extract_parts9 import extract_tables

    tables = None
    if getattr(args, "tables", None):
        tables = tuple(t.strip().upper() for t in args.tables.split(",") if t.strip())
    extract_tables(args.site, tables=tables)
    return 0


def cmd_upload_armas_apmas(_args: argparse.Namespace) -> int:
    """HQ A follow-up: copy Drive ARMAS/APMAS raw CSVs into raw_kcw.*."""
    from src.kcw.upload_raw import upload_armas_apmas

    upload_armas_apmas()
    return 0


def cmd_upload_daily_raw(_args: argparse.Namespace) -> int:
    """After SYP+HQ extracts: masters + POs + invoices + ICMAS + RVMAS + PVMAS + BRDET/BPDET."""
    from src.kcw.upload_raw import upload_daily_raw

    upload_daily_raw()
    return 0


def cmd_upload_pomas_podet(args: argparse.Namespace) -> int:
    """Drive raw_{site}_pomas/podet CSVs -> raw_kcw (one site or both)."""
    from src.kcw.upload_raw import upload_pomas_podet

    upload_pomas_podet(args.site)
    return 0


def cmd_sync_pomas_podet(args: argparse.Namespace) -> int:
    """Extract POMAS/PODET for a site, then upload that site to Supabase."""
    from src.kcw.extract_parts9 import PO_TABLES, extract_tables
    from src.kcw.upload_raw import upload_pomas_podet

    extract_tables(args.site, tables=PO_TABLES)
    upload_pomas_podet(args.site)
    return 0


def cmd_upload_iclow(args: argparse.Namespace) -> int:
    """Drive raw_{site}_iclow_stock_orders.csv -> raw_kcw (one site or both)."""
    from src.kcw.upload_raw import upload_iclow

    upload_iclow(args.site)
    return 0


def cmd_sync_iclow(args: argparse.Namespace) -> int:
    """Extract ICLOW for a site, then upload that site to Supabase."""
    from src.kcw.extract_parts9 import ICLOW_TABLES, extract_tables
    from src.kcw.upload_raw import upload_iclow

    extract_tables(args.site, tables=ICLOW_TABLES)
    upload_iclow(args.site)
    return 0


def cmd_upload_icmas(args: argparse.Namespace) -> int:
    """Drive raw_{site}_icmas_products.csv -> raw_kcw (one site or both)."""
    from src.kcw.upload_raw import upload_icmas

    upload_icmas(args.site)
    return 0


def cmd_sync_icmas(args: argparse.Namespace) -> int:
    """Extract ICMAS for a site, then upload that site to Supabase."""
    from src.kcw.extract_parts9 import ICMAS_TABLES, extract_tables
    from src.kcw.upload_raw import upload_icmas

    extract_tables(args.site, tables=ICMAS_TABLES)
    upload_icmas(args.site)
    return 0


def cmd_sync_icmas_master(args: argparse.Namespace) -> int:
    """HQ → SYP product-master sync (dry-run by default; --apply writes SYP)."""
    from src.kcw.sync_icmas_master import run_sync

    bcodes = None
    if getattr(args, "bcode", None):
        bcodes = [b.strip() for b in args.bcode.split(",") if b.strip()]
    result = run_sync(
        apply=bool(args.apply),
        bcode_filter=bcodes,
        limit=args.limit,
        mirror_drive=not bool(args.no_drive_mirror),
    )
    s = result.summary
    print(
        f"[sync-icmas-master] mode={s['mode']} added={s['added']} "
        f"updated={s['updated']} unchanged={s['unchanged']} "
        f"syp_only={s['syp_only']} col_diffs={s['column_changes']} "
        f"errors={s['errors']} report={result.report_dir}"
    )
    return 1 if result.errors else 0


def cmd_sync_icmas_master_queue(args: argparse.Namespace) -> int:
    """Drain HQ ICMAS_MASTER_SYNC_QUEUE and push claimed BCODEs to SYP."""
    from src.kcw.sync_icmas_master import drain_queue

    result = drain_queue(
        limit=int(args.limit or 500),
        mirror_drive=bool(args.drive_mirror),
    )
    print(
        f"[sync-icmas-master-queue] claimed={result.pending_claimed} "
        f"bcodes={len(result.bcodes)} applied_added={result.applied_added} "
        f"applied_updated={result.applied_updated} "
        f"marked_done={result.marked_done} marked_error={result.marked_error} "
        f"errors={len(result.errors)}"
    )
    return 1 if result.errors else 0


def cmd_upload_po_related(args: argparse.Namespace) -> int:
    """Drive PO/ICLOW CSVs -> raw_kcw (one site or both)."""
    from src.kcw.upload_raw import upload_po_related

    upload_po_related(args.site)
    return 0


def cmd_sync_po_related(args: argparse.Namespace) -> int:
    """
    Extract POMAS/PODET + ICLOW for one site, then upload to Supabase.

    HQ also extracts SIDET/SIMAS and uploads latest 6 months to raw_kcw (HQ-only).
    SYP runs separately (different PARTS9 servers / machines).
    Inventory on-hand qty is separate (run_inventory_sync.bat / notebook 50).
    """
    from src.kcw.extract_parts9 import PO_RELATED_TABLES, SI_TABLES, extract_tables
    from src.kcw.upload_raw import upload_po_related, upload_simas_sidet

    site = args.site
    print(f"[sync-po-related] site={site} tables={','.join(PO_RELATED_TABLES)}")
    extract_tables(site, tables=PO_RELATED_TABLES)
    upload_po_related(site)

    if site == "hq":
        print(f"[sync-po-related] site=hq sales tables={','.join(SI_TABLES)} (6 months)")
        extract_tables("hq", tables=SI_TABLES)
        upload_simas_sidet()

    print(f"[sync-po-related] DONE site={site}")
    return 0


def cmd_upload_simas_sidet(_args: argparse.Namespace) -> int:
    """Drive raw_hq_simas/sidet CSVs -> raw_kcw (HQ only, latest 6 months)."""
    from src.kcw.upload_raw import upload_simas_sidet

    upload_simas_sidet()
    return 0


def cmd_sync_simas_sidet(_args: argparse.Namespace) -> int:
    """Extract HQ SIDET/SIMAS, then upload latest 6 months to raw_kcw."""
    from src.kcw.extract_parts9 import SI_TABLES, extract_tables
    from src.kcw.upload_raw import upload_simas_sidet

    print(f"[sync-simas-sidet] site=hq tables={','.join(SI_TABLES)}")
    extract_tables("hq", tables=SI_TABLES)
    upload_simas_sidet()
    print("[sync-simas-sidet] DONE site=hq")
    return 0


def cmd_sync_vat(_args: argparse.Namespace) -> int:
    """Refresh VAT purchase/sales warehouse tables from live PARTS9."""
    from src.kcw.vat_sync import run_sync_vat

    run_sync_vat()
    return 0


def cmd_upload_brdet_bpdet(_args: argparse.Namespace) -> int:
    """Drive raw_hq_brdet/bpdet CSVs -> raw_kcw (HQ only)."""
    from src.kcw.upload_raw import upload_brdet_bpdet

    upload_brdet_bpdet()
    return 0


def cmd_sync_brdet_bpdet(_args: argparse.Namespace) -> int:
    """Extract HQ BRDET/BPDET (cheque/transfer registers), then upload to raw_kcw."""
    from src.kcw.extract_parts9 import CHEQUE_TABLES, extract_tables
    from src.kcw.upload_raw import upload_brdet_bpdet

    print(f"[sync-brdet-bpdet] site=hq tables={','.join(CHEQUE_TABLES)}")
    extract_tables("hq", tables=CHEQUE_TABLES)
    upload_brdet_bpdet()
    print("[sync-brdet-bpdet] DONE site=hq")
    return 0


def cmd_tar(args: argparse.Namespace) -> int:
    from src.kcw.tar import delete_fin_for_day, run_bill_generation_for_day, run_catchup
    from src.kcw.tar import load_raw_csvs, prepare_eligible_frames, supabase_db_url

    if args.reprocess:
        delete_fin_for_day(args.reprocess)
        data = load_raw_csvs()
        hq, syp = prepare_eligible_frames(data)
        run_bill_generation_for_day(
            args.reprocess,
            data=data,
            hq_eligible=hq,
            syp_eligible=syp,
            skip_if_done=False,
        )
        return 0

    if args.catch_up or args.date is None:
        run_catchup(
            start_date=args.start,
            end_date=args.end or args.date,
            skip_if_done=not args.force,
        )
        return 0

    data = load_raw_csvs()
    hq, syp = prepare_eligible_frames(data)
    run_bill_generation_for_day(
        args.date,
        data=data,
        hq_eligible=hq,
        syp_eligible=syp,
        db_url=supabase_db_url(),
        skip_if_done=not args.force,
    )
    return 0


def cmd_rv(args: argparse.Namespace) -> int:
    from src.kcw.rv import (
        delete_fin_for_day,
        load_raw_csvs,
        prepare_eligible_frames,
        run_bill_generation_for_day,
        run_catchup,
        supabase_db_url,
    )

    if args.reprocess:
        delete_fin_for_day(args.reprocess)
        data = load_raw_csvs()
        hq, syp = prepare_eligible_frames(data)
        run_bill_generation_for_day(
            args.reprocess,
            hq_eligible=hq,
            syp_eligible=syp,
            skip_if_done=False,
        )
        return 0

    if args.catch_up or args.date is None:
        run_catchup(
            start_date=args.start,
            end_date=args.end or args.date,
            skip_if_done=not args.force,
        )
        return 0

    from src.kcw.rv import adopt_issued_month

    adopt_issued_month(args.date)
    data = load_raw_csvs()
    hq, syp = prepare_eligible_frames(data)
    run_bill_generation_for_day(
        args.date,
        hq_eligible=hq,
        syp_eligible=syp,
        db_url=supabase_db_url(),
        skip_if_done=not args.force,
    )
    return 0


def cmd_rv_report(args: argparse.Namespace) -> int:
    from src.kcw.rv_report import run_rv_reports

    summary = run_rv_reports(
        args.start or args.date,
        args.end or args.date,
        prune_stale=not args.keep_stale,
    )
    print(f"[rv-report] done days={len(summary['days'])} pruned={len(summary['pruned'])}")
    for row in summary["days"]:
        print(
            f"  {row['date']} hq_rv={row['hq_rv']} syp_rv={row['syp_rv']} "
            f"pdf_written={row['hq_pdf_written'] + row['syp_pdf_written']}"
        )
    for path in summary["pruned"]:
        print(f"  pruned {path}")
    return 0


def cmd_tar_report(args: argparse.Namespace) -> int:
    from src.kcw.tar_report import run_tar_reports

    start = args.start or args.date
    end = args.end or args.date
    if not start:
        start = date.today().isoformat()
        end = start
    summary = run_tar_reports(
        start,
        end,
        prune_stale=not args.keep_stale,
    )
    print(f"[tar-report] done days={len(summary['days'])} pruned={len(summary['pruned'])}")
    for row in summary["days"]:
        print(
            f"  {row['date']} hq_tar={row['hq_tar']} hq_cntar={row['hq_cntar']} "
            f"syp_tar={row['syp_tar']} syp_cntar={row['syp_cntar']}"
        )
    for path in summary["pruned"]:
        print(f"  pruned {path}")
    return 0



def cmd_apply_online_statement_uploads(_args: argparse.Namespace) -> int:
    """Copy pending เงินเข้าออนไลน์ uploads from storage into statement/online."""
    from src.kcw.online_statement_link import apply_pending_uploads

    summary = apply_pending_uploads()
    for key, value in summary.items():
        print(f"{key}={value}")
    return 0


def cmd_link_online_statements(args: argparse.Namespace) -> int:
    """Parse marketplace statements and link payouts to TAD bills."""
    from src.kcw.online_statement_link import run_link

    summary = run_link(upload=not args.no_upload)
    for key, value in summary.items():
        print(f"{key}={value}")
    return 0


def cmd_bank_statement_report(args: argparse.Namespace) -> int:
    """Monthly multi-account bank statement Excel (VAT-style layout)."""
    from src.kcw.bank_statement_report import (
        run_bank_statement_report,
        write_fixture_sample,
    )

    if getattr(args, "fixture_sample", False):
        out = write_fixture_sample(
            Path(args.output) if getattr(args, "output", None) else None
        )
        print(f"fixture_sample={out}")
        return 0

    out = run_bank_statement_report(
        year=args.year,
        month=args.month,
        out_path=Path(args.output) if getattr(args, "output", None) else None,
    )
    print(f"output={out}")
    return 0


def cmd_backfill_statement_accounts(args: argparse.Namespace) -> int:
    from src.kcw.backfill_statement_accounts import backfill

    return backfill(apply=bool(args.apply))


def cmd_insight_snapshot(args: argparse.Namespace) -> int:
    from src.kcw.product_insight_snapshot import (
        enrich_snapshot,
        refresh_snapshot_incremental,
        run_snapshot,
    )

    enrich_flags = (
        bool(getattr(args, "enrich_latest", False)),
        bool(getattr(args, "enrich_pimas", False)),
        bool(getattr(args, "enrich_simas", False)),
        bool(getattr(args, "enrich_stock", False)),
    )
    if any(enrich_flags):
        # --enrich-latest alone → all three; any specific flag → only those.
        specific = enrich_flags[1:]
        if any(specific):
            pimas, simas, stock = specific
        else:
            pimas = simas = stock = True
        enrich_snapshot(
            snap="latest",
            pimas=pimas,
            simas=simas,
            stock=stock,
            billno_scoped=not bool(getattr(args, "enrich_full_accounts", False)),
        )
        return 0

    if getattr(args, "refresh_latest", False):
        refresh_snapshot_incremental(
            snap="latest",
            lookback_days=int(getattr(args, "lookback_days", 1) or 1),
        )
        return 0

    include_sites = None
    if getattr(args, "hq_only", False):
        include_sites = [args.site]
    elif getattr(args, "sites", None):
        include_sites = [s.strip() for s in str(args.sites).split(",") if s.strip()]
    run_snapshot(
        site=args.site,
        years=int(args.years),
        snap_id=args.snap_id or None,
        include_sites=include_sites,
    )
    return 0


def cmd_insight_generate(args: argparse.Namespace) -> int:
    from src.kcw.product_insight_generate import run_generate

    resume = not bool(getattr(args, "no_resume", False))
    return run_generate(
        site=args.site,
        snap=args.snap,
        window=args.window,
        limit=args.limit,
        concurrency=int(args.concurrency),
        resume=resume,
        model=getattr(args, "model", None),
    )


def cmd_fifo_proof(args: argparse.Namespace) -> int:
    from src.kcw.fifo_job import run_proof

    return run_proof(args.site)


def cmd_vat_inventory(args: argparse.Namespace) -> int:
    from src.kcw.vat_inventory_job import run

    return run(year=args.year)


def cmd_fifo_backfill(args: argparse.Namespace) -> int:
    from src.kcw.fifo_job import run_backfill

    return run_backfill(args.site)


def cmd_fifo_movers(args: argparse.Namespace) -> int:
    from src.kcw.fifo_job import run_movers

    day = date.fromisoformat(args.day) if args.day else None
    return run_movers(args.site, day)


def cmd_insight_worker(args: argparse.Namespace) -> int:
    from src.kcw.product_insight_worker import run_worker

    return run_worker(
        site=args.site,
        mover_window=args.mover_window,
        fresh_days=int(args.fresh_days),
        soft_min_days=int(args.soft_min_days),
        enable_soft_refresh=bool(args.soft_refresh),
        auto_steady=not bool(args.no_auto_steady),
        snap_every_days=int(args.snap_every_days),
        idle_seconds=int(args.idle_seconds),
        lease_minutes=int(args.lease_minutes),
        max_retries=int(args.max_retries),
        years=int(args.years),
        max_jobs=args.max_jobs,
        model=getattr(args, "model", None),
        delta=bool(getattr(args, "delta", False)),
        no_delta=bool(getattr(args, "no_delta", False)),
        delta_every_hours=(
            None
            if getattr(args, "delta_every_hours", None) is None
            else int(args.delta_every_hours)
        ),
        delta_refresh_hour=int(getattr(args, "delta_refresh_hour", 19)),
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m src.kcw.pipeline",
        description="KCW analytics pipeline steps (Windows Task Scheduler / Claude Cowork)",
    )
    sub = p.add_subparsers(dest="command", required=True)

    g = sub.add_parser("gap-check", help="Compare raw eligible max date vs billgen max fin date")
    g.set_defaults(func=cmd_gap_check)

    e = sub.add_parser("extract", help="PARTS9 -> Drive 01_raw")
    e.add_argument("--site", choices=("hq", "syp"), required=True)
    e.add_argument(
        "--tables",
        help="Optional comma-separated PARTS9 tables (default: site full/minimal set)",
    )
    e.set_defaults(func=cmd_extract)

    u = sub.add_parser(
        "upload-armas-apmas",
        help="Drive raw_hq_armas/apmas CSVs -> raw_kcw (staging replace)",
    )
    u.set_defaults(func=cmd_upload_armas_apmas)

    ud = sub.add_parser(
        "upload-daily-raw",
        help=(
            "Drive daily raw CSVs -> raw_kcw: armas/apmas, "
            "pomas/podet (hq+syp), pimas/pidet (hq), icmas (hq+syp), "
            "rvmas/pvmas (hq), brdet/bpdet (hq), iclow (hq+syp), "
            "simas/sidet (hq, 6 months)"
        ),
    )
    ud.set_defaults(func=cmd_upload_daily_raw)

    upo = sub.add_parser(
        "upload-pomas-podet",
        help="Drive raw_{site}_pomas/podet CSVs -> raw_kcw (staging replace)",
    )
    upo.add_argument(
        "--site",
        choices=("hq", "syp"),
        default=None,
        help="Upload one site only (default: both)",
    )
    upo.set_defaults(func=cmd_upload_pomas_podet)

    spo = sub.add_parser(
        "sync-pomas-podet",
        help="Extract POMAS/PODET for a site then upload that site to raw_kcw",
    )
    spo.add_argument("--site", choices=("hq", "syp"), required=True)
    spo.set_defaults(func=cmd_sync_pomas_podet)

    ui = sub.add_parser(
        "upload-iclow",
        help="Drive raw_{site}_iclow_stock_orders.csv -> raw_kcw (staging replace)",
    )
    ui.add_argument(
        "--site",
        choices=("hq", "syp"),
        default=None,
        help="Upload one site only (default: both)",
    )
    ui.set_defaults(func=cmd_upload_iclow)

    si = sub.add_parser(
        "sync-iclow",
        help="Extract ICLOW for a site then upload that site to raw_kcw (pending-receive tracker)",
    )
    si.add_argument("--site", choices=("hq", "syp"), required=True)
    si.set_defaults(func=cmd_sync_iclow)

    uic = sub.add_parser(
        "upload-icmas",
        help="Drive raw_{site}_icmas_products.csv -> raw_kcw (staging replace)",
    )
    uic.add_argument(
        "--site",
        choices=("hq", "syp"),
        default=None,
        help="Upload one site only (default: both)",
    )
    uic.set_defaults(func=cmd_upload_icmas)

    sic = sub.add_parser(
        "sync-icmas",
        help="Extract ICMAS for a site then upload that site to raw_kcw (product masters)",
    )
    sic.add_argument("--site", choices=("hq", "syp"), required=True)
    sic.set_defaults(func=cmd_sync_icmas)

    sim = sub.add_parser(
        "sync-icmas-master",
        help=(
            "HQ→SYP ICMAS product-master sync (DESCR/prices/new SKUs). "
            "Dry-run by default; never overwrites QTY*/LOCATION*. "
            "Reports under logs/icmas_master_sync/."
        ),
    )
    sim.add_argument(
        "--apply",
        action="store_true",
        help="Write INSERT/UPDATE to SYP PARTS9 (default: dry-run report only)",
    )
    sim.add_argument(
        "--bcode",
        help="Optional comma-separated BCODE filter (sample / targeted sync)",
    )
    sim.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max HQ BCODEs to consider (after filter); useful for smoke tests",
    )
    sim.add_argument(
        "--no-drive-mirror",
        action="store_true",
        help="Skip copying the report folder to Drive KCW-Data/ops/icmas_master_sync/",
    )
    sim.set_defaults(func=cmd_sync_icmas_master)

    simq = sub.add_parser(
        "sync-icmas-master-queue",
        help=(
            "Drain HQ ICMAS_MASTER_SYNC_QUEUE (trigger-fed) and push those "
            "BCODEs to SYP. Requires scripts/sql/icmas_master_sync_queue.sql on KSS."
        ),
    )
    simq.add_argument(
        "--limit",
        type=int,
        default=500,
        help="Max pending queue rows to claim per run (default 500)",
    )
    simq.add_argument(
        "--drive-mirror",
        action="store_true",
        help="Also mirror the per-run report to Drive (off by default for frequent polls)",
    )
    simq.set_defaults(func=cmd_sync_icmas_master_queue)

    upr = sub.add_parser(
        "upload-po-related",
        help="Drive POMAS/PODET + ICLOW CSVs -> raw_kcw (staging replace)",
    )
    upr.add_argument(
        "--site",
        choices=("hq", "syp"),
        default=None,
        help="Upload one site only (default: both)",
    )
    upr.set_defaults(func=cmd_upload_po_related)

    spr = sub.add_parser(
        "sync-po-related",
        help=(
            "Extract POMAS/PODET + ICLOW for one site then upload to raw_kcw. "
            "HQ also syncs SIDET/SIMAS (latest 6 months). "
            "HQ and SYP must run separately. "
            "Does not update inventory_qty_latest — use run_inventory_sync.bat for that."
        ),
    )
    spr.add_argument("--site", choices=("hq", "syp"), required=True)
    spr.set_defaults(func=cmd_sync_po_related)

    usi = sub.add_parser(
        "upload-simas-sidet",
        help="Drive raw_hq_simas/sidet CSVs -> raw_kcw (HQ only, latest 6 months)",
    )
    usi.set_defaults(func=cmd_upload_simas_sidet)

    ssi = sub.add_parser(
        "sync-simas-sidet",
        help="Extract HQ SIDET/SIMAS then upload latest 6 months to raw_kcw",
    )
    ssi.set_defaults(func=cmd_sync_simas_sidet)

    svat = sub.add_parser(
        "sync-vat",
        help=(
            "On-demand VAT refresh: extract HQ PIMAS/PIDET and HQ+SYP SIMAS/SIDET, "
            "upload purchases, rebuild curated sales facts, TAR catch-up"
        ),
    )
    svat.set_defaults(func=cmd_sync_vat)

    ubc = sub.add_parser(
        "upload-brdet-bpdet",
        help="Drive raw_hq_brdet/bpdet CSVs -> raw_kcw (HQ cheque/transfer registers)",
    )
    ubc.set_defaults(func=cmd_upload_brdet_bpdet)

    sbc = sub.add_parser(
        "sync-brdet-bpdet",
        help=(
            "Extract HQ BRDET/BPDET (ทะเบียนเช็ครับ/จ่าย) then upload to raw_kcw. "
            "CHKNO is either a cheque number or a method label (โอน, KSHOP, …)."
        ),
    )
    sbc.set_defaults(func=cmd_sync_brdet_bpdet)

    t = sub.add_parser("tar", help="TAR/3TAR/CNTAR catch-up or single day")
    t.add_argument("--catch-up", action="store_true", help="Process all missing days (default if no --date)")
    t.add_argument("--date", help="Single day YYYY-MM-DD")
    t.add_argument("--start", help="Catch-up start override YYYY-MM-DD")
    t.add_argument("--end", help="Catch-up end override YYYY-MM-DD")
    t.add_argument("--force", action="store_true", help="Do not skip-if-done")
    t.add_argument(
        "--reprocess",
        metavar="YYYY-MM-DD",
        help="Delete fin_* for day then regenerate (explicit; does not rewind seq)",
    )
    t.set_defaults(func=cmd_tar)

    tr = sub.add_parser(
        "tar-report",
        help="Regenerate TAR/3TAR/CNTAR PDFs+CSVs from billgen.fin_* (does not re-number bills)",
    )
    tr.add_argument("--date", help="Single day YYYY-MM-DD (default: start/end or today)")
    tr.add_argument("--start", help="Range start YYYY-MM-DD")
    tr.add_argument("--end", help="Range end YYYY-MM-DD")
    tr.add_argument(
        "--prune-stale",
        action="store_true",
        default=True,
        help="Delete month-folder PDFs whose billno is no longer in fin_* (default)",
    )
    tr.add_argument(
        "--keep-stale",
        action="store_true",
        help="Leave leftover PDFs in the month folder",
    )
    tr.set_defaults(func=cmd_tar_report)

    rv = sub.add_parser("rv", help="RV/3RV catch-up or single day (separate from TAR)")
    rv.add_argument("--catch-up", action="store_true", help="Process missing days (default if no --date)")
    rv.add_argument("--date", help="Single day YYYY-MM-DD")
    rv.add_argument("--start", help="Catch-up start override YYYY-MM-DD")
    rv.add_argument("--end", help="Catch-up end override YYYY-MM-DD")
    rv.add_argument("--force", action="store_true", help="Do not skip-if-done")
    rv.add_argument(
        "--reprocess",
        metavar="YYYY-MM-DD",
        help="Delete fin_rv_* for day then regenerate (does not rewind seq)",
    )
    rv.set_defaults(func=cmd_rv)

    rvr = sub.add_parser(
        "rv-report",
        help="Write RV/3RV PDFs+CSV from billgen.fin_rv_* (does not renumber)",
    )
    rvr.add_argument("--date", help="Single day YYYY-MM-DD (default: persisted days this month)")
    rvr.add_argument("--start", help="Range start YYYY-MM-DD")
    rvr.add_argument("--end", help="Range end YYYY-MM-DD")
    rvr.add_argument(
        "--keep-stale",
        action="store_true",
        help="Leave month-folder PDFs whose bill number is no longer in fin_rv_*",
    )
    rvr.set_defaults(func=cmd_rv_report)

    bsr = sub.add_parser(
        "bank-statement-report",
        help=(
            "Monthly bank statement Excel (one sheet per account) "
            "under 04_outputs/04_Bank_Statement_Report"
        ),
    )
    bsr.add_argument("--year", type=int, help="Override reporting year (default: Bangkok today-10d)")
    bsr.add_argument("--month", type=int, help="Override reporting month 1-12")
    bsr.add_argument(
        "--output",
        help="Optional output .xlsx path (default: Drive 04_outputs/04_Bank_Statement_Report/...)",
    )
    bsr.add_argument(
        "--fixture-sample",
        action="store_true",
        help="Write a synthetic layout sample (no DB/Drive); default under logs/",
    )
    bsr.set_defaults(func=cmd_bank_statement_report)

    bsa = sub.add_parser(
        "backfill-statement-accounts",
        help=(
            "Re-read statement Excel on Drive; update account_no + fingerprints "
            "(HQ PC with Drive mounted; dry-run by default)"
        ),
    )
    bsa.add_argument(
        "--apply",
        action="store_true",
        help="Write updates to Supabase (default: dry-run only)",
    )
    bsa.set_defaults(func=cmd_backfill_statement_accounts)

    apply_uploads = sub.add_parser(
        "apply-online-statement-uploads",
        help="Copy pending เงินเข้าออนไลน์ uploads into statement/online on Drive",
    )
    apply_uploads.set_defaults(func=cmd_apply_online_statement_uploads)

    ols = sub.add_parser(
        "link-online-statements",
        help=(
            "Parse statement/online (Lazada, Shopee, TikTok) into payouts, "
            "order refs, and expenses, then link order ids to HQ SIMAS TAD bills"
        ),
    )
    ols.add_argument(
        "--no-upload",
        action="store_true",
        help="Parse and match only; do not write curated_kcw",
    )
    ols.set_defaults(func=cmd_link_online_statements)


    isp = sub.add_parser(
        "insight-snapshot",
        help="Snapshot ICMAS+SI/PI from PARTS9 into local snap for product insights",
    )
    isp.add_argument("--site", choices=("hq", "syp"), default="hq")
    isp.add_argument("--years", type=int, default=5, help="SI/PI lookback years (default 5)")
    isp.add_argument("--snap-id", default=None, help="Optional snap id (default: timestamp)")
    isp.add_argument(
        "--sites",
        default=None,
        help="Comma list of PARTS9 sources to extract (default for --site hq: hq,syp)",
    )
    isp.add_argument(
        "--hq-only",
        action="store_true",
        help="Extract only the primary --site (skip SYP/kss-pc when primary is hq)",
    )
    isp.add_argument(
        "--enrich-latest",
        action="store_true",
        help="Patch latest snap: PIMAS+SIMAS (billno-scoped) + ICMAS stock (no full SI/PI)",
    )
    isp.add_argument(
        "--enrich-pimas",
        action="store_true",
        help="With enrich: only refresh PIMAS (billno-scoped unless --enrich-full-accounts)",
    )
    isp.add_argument(
        "--enrich-simas",
        action="store_true",
        help="With enrich: only refresh SIMAS (billno-scoped unless --enrich-full-accounts)",
    )
    isp.add_argument(
        "--enrich-stock",
        action="store_true",
        help="With enrich: only refresh ICMAS stock (HQ+SYP QTYOH/QTYMIN)",
    )
    isp.add_argument(
        "--enrich-full-accounts",
        action="store_true",
        help="With enrich: pull full cutoff PIMAS/SIMAS instead of snap billnos only",
    )
    isp.add_argument(
        "--refresh-latest",
        action="store_true",
        help="Incremental in-place refresh of latest snap (recent SI/PI + accounts + stock)",
    )
    isp.add_argument(
        "--lookback-days",
        type=int,
        default=1,
        help="With --refresh-latest: re-pull from max(billdate)-N days (default 1)",
    )
    isp.set_defaults(func=cmd_insight_snapshot)
    igen = sub.add_parser(
        "insight-generate",
        help="Generate product insights from a snapshot via Spark vLLM → local SQLite",
    )
    igen.add_argument("--site", choices=("hq", "syp"), default="hq")
    igen.add_argument("--snap", default="latest", help="Snapshot id or 'latest'")
    igen.add_argument(
        "--window",
        default="5y",
        help="Queue lookback from snap time (e.g. 5y, 14d, 2w)",
    )
    igen.add_argument("--limit", type=int, default=None, help="Top-N by movement (bench)")
    igen.add_argument("--concurrency", type=int, default=1, help="Parallel Spark calls (1-8)")
    igen.add_argument(
        "--model",
        default=None,
        help="Spark model id (default: SPARK_MODEL env or first loaded; e.g. nemotron-3-super)",
    )
    igen.add_argument(
        "--no-resume",
        action="store_true",
        help="Rebuild queue pending rows (default: resume skips done)",
    )
    igen.set_defaults(func=cmd_insight_generate)

    iwork = sub.add_parser(
        "insight-worker",
        help="24/7 product-insight worker. --delta refreshes the snap, then drains never-analyzed, errors, and products that moved since their insight",
    )
    iwork.add_argument("--site", choices=("hq", "syp"), default="hq")
    iwork.add_argument(
        "--mover-window",
        default="5y",
        help="Eligible movers lookback (default 5y; auto-steady flips to 7d)",
    )
    iwork.add_argument(
        "--fresh-days",
        type=int,
        default=14,
        help="Skip / mark done if insight younger than this many days (default 14)",
    )
    iwork.add_argument(
        "--soft-min-days",
        type=int,
        default=7,
        help="Soft-refresh min age when --soft-refresh is on (default 7)",
    )
    iwork.add_argument(
        "--soft-refresh",
        action="store_true",
        help="Also claim age in [soft-min, fresh) when higher tiers empty",
    )
    iwork.add_argument(
        "--no-auto-steady",
        action="store_true",
        help="Do not switch 5y→7d when never-analyzed backlog is clear",
    )
    iwork.add_argument(
        "--snap-every-days",
        type=int,
        default=7,
        help="Refresh PARTS9 snapshot every N days (default 7)",
    )
    iwork.add_argument("--years", type=int, default=5, help="SI/PI years when taking a new snap")
    iwork.add_argument("--idle-seconds", type=int, default=120, help="Sleep when no due work")
    iwork.add_argument("--lease-minutes", type=int, default=90, help="Reclaim stale running leases")
    iwork.add_argument("--max-retries", type=int, default=5, help="Errors before status=error")
    iwork.add_argument(
        "--max-jobs",
        type=int,
        default=None,
        help="Exit after N successful jobs (smoke/test); default: run forever",
    )
    iwork.add_argument(
        "--model",
        default=None,
        help="Spark model id (default: SPARK_MODEL env or first loaded; e.g. nemotron-3-super)",
    )
    iwork.add_argument(
        "--delta",
        action="store_true",
        help="Finite queue: never-analyzed, errors, then products with bills after the stored insight. Rebuild after each drain",
    )
    iwork.add_argument(
        "--no-delta",
        action="store_true",
        help="Force the 14-day age refresh even if the saved worker state is delta",
    )
    iwork.add_argument(
        "--delta-refresh-hour",
        type=int,
        default=19,
        help="Daily snap refresh hour in Asia/Bangkok once the delta queue is empty (default 19)",
    )
    iwork.add_argument(
        "--delta-every-hours",
        type=int,
        default=None,
        help="Override the daily refresh with a fixed hour interval after the queue drains",
    )
    iwork.set_defaults(func=cmd_insight_worker)

    fifo = sub.add_parser(
        "fifo-proof",
        help="Print FIFO cost for a few live SKUs. Does not write.",
    )
    fifo.add_argument("--site", choices=("hq", "syp"), default="hq")
    fifo.set_defaults(func=cmd_fifo_proof)

    vat_inv = sub.add_parser(
        "vat-inventory",
        help="Rebuild the open VAT inventory year. A closed year is left frozen.",
    )
    vat_inv.add_argument(
        "--year",
        type=int,
        default=None,
        help="Book year (default: this year in Asia/Bangkok). A past year that is already stored is not rebuilt.",
    )
    vat_inv.set_defaults(func=cmd_vat_inventory)

    fifob = sub.add_parser(
        "fifo-backfill",
        help="Rebuild FIFO cost for every HQ/SYP product and store it in schema fifo",
    )
    fifob.add_argument("--site", choices=("hq", "syp"), default="hq")
    fifob.set_defaults(func=cmd_fifo_backfill)

    fifom = sub.add_parser(
        "fifo-movers",
        help="Rebuild FIFO cost for products that moved on one day",
    )
    fifom.add_argument("--site", choices=("hq", "syp"), default="hq")
    fifom.add_argument(
        "--day",
        default=None,
        help="Movement day YYYY-MM-DD (default: today, Asia/Bangkok when TZ is set)",
    )
    fifom.set_defaults(func=cmd_fifo_movers)

    return p


def main(argv: list[str] | None = None) -> int:
    _setup_path()
    try:
        from dotenv import load_dotenv

        # Load repo .env even if cwd differs.
        from pathlib import Path as _Path

        load_dotenv(_Path(__file__).resolve().parents[2] / ".env")
        load_dotenv()  # also cwd .env if present
    except ImportError:
        print(
            "WARN: python-dotenv not installed; relying on process env only. "
            "pip install python-dotenv"
        )

    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
