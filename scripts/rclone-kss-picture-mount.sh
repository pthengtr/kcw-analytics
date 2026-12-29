#!/usr/bin/env bash
# Mount KAcc9/PARTS9/Picture for sync_product_images.
#
# HQ (SMB): rclone remote `kss` type=smb → kss:KAcc9/PARTS9/Picture
#   Host list matches PARTS9 SQL; rclone gets the resolved IP because its DNS
#   cannot look up .local / NetBIOS the way ODBC can.
# SYP (SFTP): rclone remote `kss` type=sftp → kss:/D:/KAcc9/PARTS9/Picture
#   Shop KSS-PC over LAN/Tailscale with SSH key (no SMB share login needed).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
RCLONE="${HOME}/.local/bin/rclone"
CONF="${HOME}/.config/rclone/rclone.conf"
MOUNT="${HOME}/mnt/kss/PARTS9/Picture"
mkdir -p "$MOUNT"

REMOTE_TYPE="$("$RCLONE" config dump --config "$CONF" 2>/dev/null | python3 -c '
import json,sys
cfg=json.load(sys.stdin)
print((cfg.get("kss") or {}).get("type") or "")
')"

if [[ "$REMOTE_TYPE" == "sftp" ]]; then
  SRC="kss:/D:/KAcc9/PARTS9/Picture"
  echo "KSS Picture mount via SFTP: $SRC -> $MOUNT"
  # known_hosts_file=none on the remote: OpenSSH HashKnownHosts breaks rclone's checker
  exec "$RCLONE" mount "$SRC" "$MOUNT" \
    --config "$CONF" \
    --vfs-cache-mode writes \
    --dir-cache-time 10s \
    --umask 022
fi

HOST_IP="$("$REPO/.venv/bin/python" "$REPO/scripts/pick_kss_host.py" --port 445)"
echo "KSS SMB rclone host: $HOST_IP (probed TCP 445)"
exec "$RCLONE" mount "kss:KAcc9/PARTS9/Picture" "$MOUNT" \
  --config "$CONF" \
  --smb-host "$HOST_IP" \
  --vfs-cache-mode writes \
  --dir-cache-time 10s \
  --umask 022
