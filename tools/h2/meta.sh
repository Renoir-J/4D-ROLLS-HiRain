#!/bin/bash -l
#SBATCH --job-name=batch
#SBATCH --account=pi_zkang
#SBATCH --time=01:00:00
#SBATCH --mem=12G
#SBATCH --cpus-per-task=2
#SBATCH --output=logs/meta-%j.log
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
module load python/3.12.13
source ../../env/cpu/bin/activate
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
base=$PWD
cd meta-code
python -m tools.cmt_shards "$base/../../data/nuscenes/v1.0-trainval" "$base/meta"
