#!/bin/bash -l
#SBATCH --job-name=batch
#SBATCH --account=pi_zkang
#SBATCH --gres=gpu:1
#SBATCH --constraint=GTX1080Ti|RTX2080Ti|V100|A100|A6000|L40S|H100|H200
#SBATCH --mem=20G
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=logs/probe-%j.log
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
module load python/3.12.13 cuda/12.4
source cuda-env/bin/activate
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
base=$PWD
cd probe-code
python -m tools.cmt_probe --root "$base/../../data/nuscenes" --weights "$base/../lidar_voxel0075_epoch20.pth" --out "$base/gate.json"
