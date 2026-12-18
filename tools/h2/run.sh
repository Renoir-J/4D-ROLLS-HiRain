#!/bin/bash -l
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
base=$PWD
module load python/3.12.13
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export ROLLS_RAY_LIB="$base/../traverse.so"
test -s gate.json
test -f ../../data/download.done
test -s meta/ready.json
if [[ "$1" == detect ]]; then
  module load cuda/12.4
  source cuda-env/bin/activate
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
else
  source ../../env/cpu/bin/activate
fi
cd release
if [[ "$1" == verify ]]; then
  python -m tools.cmt_production verify "$base"
else
  python -m tools.cmt_production "$1" "$base" --shard "$SLURM_ARRAY_TASK_ID"
fi
