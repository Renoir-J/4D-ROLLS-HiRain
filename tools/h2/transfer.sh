#!/bin/bash -l
set -euo pipefail
umask 077
cd "$HOME/h2-private/mf1218-delivery"
exec 9>delivery.lock
flock -n 9
module load rclone/1.65.1
export PYTHONDONTWRITEBYTECODE=1
python3 -u tools/h2_transfer.py "${1:?probe, send or verify}"
