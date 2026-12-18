#!/bin/bash -l
#SBATCH --job-name=batch
#SBATCH --account=pi_zkang
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=logs/env-%j.log
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
module load python/3.12.13 cuda/12.4
export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_DEFAULT_TIMEOUT=120 PIP_NO_CACHE_DIR=1
python3 -m venv cuda-env
source cuda-env/bin/activate
python -m pip install -q --upgrade pip
python -m pip install --progress-bar off 'numpy==1.26.4' 'torch==2.6.0' 'spconv-cu124==2.3.8' 'nuscenes-devkit==1.2.0' 'scipy>=1.10' 'Pillow>=9.5'
python -m pip check
python - <<'PY'
import torch, numpy, spconv, nuscenes, scipy
print('installed',torch.__version__,torch.version.cuda,spconv.__version__,numpy.__version__,scipy.__version__)
assert torch.version.cuda=='12.4'
PY
python -m pip freeze > env-lock.txt
