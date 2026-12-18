#!/bin/bash -l
#SBATCH --job-name=batch
#SBATCH --account=pi_zkang
#SBATCH --time=04:00:00
#SBATCH --mem=20G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/pack-%j.log
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
base=$PWD
exec 9>pack.lock
flock -n 9
module load python/3.12.13
source ../../env/cpu/bin/activate
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd release
export PYTHONPATH="$PWD"
python "$base/delivery-code/tools/h2_bundle.py" "$base"
