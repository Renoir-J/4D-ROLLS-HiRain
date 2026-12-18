#!/bin/bash -l
#SBATCH --job-name=batch
#SBATCH --account=pi_zkang
#SBATCH --time=00:15:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2
#SBATCH --output=logs/delivery-test-%j.log
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
base=$PWD
module load python/3.12.13
source ../../env/cpu/bin/activate
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd release
export PYTHONPATH="$PWD"
python - "$base" <<'PY'
from pathlib import Path
import sys
base = Path(sys.argv[1])
sys.path.insert(0,str(base/'delivery-code/tools'))
from h2_bundle import validate_gate, read
validate_gate(read(base/'gate.json'))
print('Production imports and gate OK')
PY
cd "$base/delivery-code"
export PYTHONPATH="$PWD"
python -m unittest -v tests.test_h2_delivery tests.test_b_delivery
