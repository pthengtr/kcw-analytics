#!/usr/bin/env bash
# On-demand VAT warehouse refresh: HQ purchases + HQ/SYP sales + TAR catch-up.
source "$(dirname "$0")/common.sh"

LOCK="${KCW_SYNC_VAT_LOCK:-/tmp/kcw-sync-vat.lock}"
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "sync_vat already running" >&2
  exit 1
fi

echo "VAT sync: PARTS9 purchases/sales -> raw_kcw + curated sales facts"
"$PY" -m src.kcw.pipeline sync-vat
echo "DONE: sync_vat"
