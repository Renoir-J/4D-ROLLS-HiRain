#!/bin/bash -l
#SBATCH --job-name=batch
#SBATCH --account=pi_zkang
#SBATCH --time=01:30:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1
#SBATCH --output=retire-%j.log
set -euo pipefail
umask 077
cd "$HOME/h2-private/mf1218-delivery"
exec 9>delivery.lock
flock -n 9
module load python/3.12.13
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
python3 tools/h2_retire.py
