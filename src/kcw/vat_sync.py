"""On-demand PARTS9 refresh for the VAT register.

Purchase VAT reads raw HQ PIMAS/PIDET. Sales VAT reads curated fact_sales
tables built from HQ+SYP SIMAS/SIDET. TAR sheets come from billgen after
those sales extracts. This job refreshes those sources without running the
full evening pipeline.
"""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import psycopg

from src.kcw import paths
from src.kcw.extract_parts9 import SI_TABLES, extract_tables
from src.kcw.supabase_utils import filter_last_year_from_latest
from src.kcw.tar import run_catchup, supabase_db_url
from src.kcw.upload_raw import (
    PIMAS_PIDET_UPLOADS,
    _table_data_columns,
    refresh_table_via_staging_df,
    upload_raw_specs,
    upload_simas_sidet,
)

HQ_VAT_TABLES = ("PIMAS", "PIDET", *SI_TABLES)
SYP_VAT_TABLES = SI_TABLES
FACT_YEARS = 3

FACT_SALES_UPLOADS = (
    {
        "csv_name": "fact_sales_all.csv",
        "main_table": "curated_kcw.fact_sales_all",
        "staging_table": "curated_kcw.fact_sales_all_stg",
    },
    {
        "csv_name": "fact_sales_bills_all.csv",
        "main_table": "curated_kcw.fact_sales_bills_all",
        "staging_table": "curated_kcw.fact_sales_bills_all_stg",
    },
)

_BUSY_MARKERS = (
    "hq_full.sh",
    "hq_raw.sh",
    "kcw-hq-full",
)


def _env_truthy(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in ("1", "true", "yes", "y", "on")


def skip_syp_live(*, now: datetime | None = None) -> bool:
    """Match hq_raw.sh: skip live kss-pc on Sunday or KCW_SKIP_SYP."""
    if _env_truthy("KCW_FORCE_SYP"):
        return False
    if _env_truthy("KCW_SKIP_SYP"):
        return True
    when = now or datetime.now(ZoneInfo("Asia/Bangkok"))
    return when.isoweekday() == 7


def daily_pipeline_busy() -> bool:
    """True when the evening HQ pipeline or HQ raw extract is already running."""
    try:
        active = subprocess.run(
            ["systemctl", "--user", "is-active", "--quiet", "kcw-hq-full.service"],
            check=False,
        )
        if active.returncode == 0:
            return True
    except OSError:
        pass

    try:
        listed = subprocess.run(
            ["ps", "-eo", "args="],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return False

    for line in (listed.stdout or "").splitlines():
        if "sync_vat" in line or "vat_sync" in line:
            continue
        if any(marker in line for marker in _BUSY_MARKERS):
            return True
    return False


def _python() -> str:
    return sys.executable


def rebuild_curated_sales() -> None:
    """Rebuild curated sales facts with the same notebook as the daily pipeline."""
    repo = paths.repo_root()
    notebook = repo / "notebooks" / "51_parts9_to_drive.ipynb"
    if not notebook.is_file():
        raise FileNotFoundError(f"Missing notebook: {notebook}")

    log_dir = Path(os.getenv("KCW_LINUX_JOB_LOG_DIR") or (repo / "logs"))
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"[sync-vat] rebuilding curated sales via {notebook.name}")
    result = subprocess.run(
        [
            _python(),
            "-m",
            "jupyter",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            "--ExecutePreprocessor.kernel_name=python3",
            "--output-dir",
            str(log_dir),
            "--output",
            "51_parts9_to_drive.vat-sync.executed",
            str(notebook),
        ],
        cwd=str(repo),
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        tail = (result.stderr or result.stdout or "").strip().splitlines()[-40:]
        raise RuntimeError(
            "Curated sales rebuild failed:\n" + "\n".join(tail)
        )
    print("[sync-vat] curated sales rebuild done")


def _align_fact_frame(df: pd.DataFrame, table_cols: set[str], csv_name: str) -> pd.DataFrame:
    keep = [col for col in df.columns if str(col) in table_cols]
    dropped = [str(col) for col in df.columns if str(col) not in table_cols]
    if dropped:
        print(f"[sync-vat] {csv_name} drop columns not in table: {dropped}")
    if "BILLDATE" not in keep:
        raise ValueError(f"{csv_name} is missing BILLDATE")
    if not keep:
        raise ValueError(f"{csv_name} has no columns matching the warehouse table")
    return df.loc[:, keep].copy()


def upload_vat_sales_facts(
    *,
    curated_folder: Path | None = None,
    db_url: str | None = None,
) -> list[dict]:
    """Replace curated sales facts from the rebuilt Drive CSVs (last 3 years)."""
    curated = Path(curated_folder) if curated_folder else paths.curated_dir()
    url = db_url or supabase_db_url()
    results: list[dict] = []

    with psycopg.connect(url) as conn:
        for spec in FACT_SALES_UPLOADS:
            csv_path = curated / spec["csv_name"]
            print(f"[sync-vat] reading {csv_path} ...")
            df = pd.read_csv(csv_path, dtype="string")
            table_cols = _table_data_columns(conn, spec["main_table"])
            df = _align_fact_frame(df, table_cols, spec["csv_name"])
            before = len(df)
            df = filter_last_year_from_latest(df, "BILLDATE", years=FACT_YEARS)
            print(
                f"[sync-vat] {spec['csv_name']} last {FACT_YEARS}y: "
                f"{before:,} -> {len(df):,} rows"
            )
            if spec["csv_name"] == "fact_sales_bills_all.csv":
                branches = set(df["BRANCH"].dropna().astype(str).str.upper())
                if "SYP" not in branches:
                    raise RuntimeError(
                        "fact_sales_bills_all has no SYP rows after rebuild"
                    )
            result = refresh_table_via_staging_df(
                conn=conn,
                df=df,
                main_table=spec["main_table"],
                staging_table=spec["staging_table"],
                source_file=spec["csv_name"],
            )
            print(
                f"[sync-vat] loaded {spec['csv_name']} -> {spec['main_table']} "
                f"rows={result['main_rows']:,}"
            )
            results.append(result)
    return results


def run_sync_vat() -> dict[str, object]:
    if daily_pipeline_busy():
        raise RuntimeError(
            "HQ daily pipeline is running; VAT sync refused so extracts do not overlap"
        )

    print(f"[sync-vat] HQ extract tables={','.join(HQ_VAT_TABLES)}")
    extract_tables("hq", tables=HQ_VAT_TABLES)

    skipped_syp = skip_syp_live()
    if skipped_syp:
        print("[sync-vat] SKIP SYP extract — reusing existing raw_syp SIMAS/SIDET")
    else:
        print(f"[sync-vat] SYP extract tables={','.join(SYP_VAT_TABLES)}")
        extract_tables("syp", tables=SYP_VAT_TABLES)

    print("[sync-vat] upload PIMAS/PIDET")
    upload_raw_specs(PIMAS_PIDET_UPLOADS, label="vat-pimas-pidet")
    print("[sync-vat] upload HQ SIMAS/SIDET")
    upload_simas_sidet()

    rebuild_curated_sales()

    print("[sync-vat] TAR catch-up")
    tar_result = run_catchup()
    print(f"[sync-vat] TAR catch-up {tar_result}")

    print("[sync-vat] upload curated sales facts")
    fact_results = upload_vat_sales_facts()

    summary = {
        "skipped_syp": skipped_syp,
        "tar": tar_result,
        "fact_rows": {
            item.get("main_table", spec["main_table"]): item.get("main_rows")
            for spec, item in zip(FACT_SALES_UPLOADS, fact_results)
        },
    }
    print(f"[sync-vat] DONE {summary}")
    return summary
