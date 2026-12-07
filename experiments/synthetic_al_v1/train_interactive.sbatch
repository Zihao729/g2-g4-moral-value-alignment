#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=gpuA100x4-interactive,gpuA100x8-interactive,gpuH200x8-interactive,gpuA40x4-interactive
#SBATCH --job-name=g4_synthAL_500
#SBATCH --array=0-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --signal=B:USR1@30
#SBATCH --chdir=/path/to/g4_project
#SBATCH --output=/path/to/g4_project/outputs/synthetic_al_v1/uncertainty500_vs_matched_random500/train_%A_%a.log
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
case "$SLURM_ARRAY_TASK_ID" in
  0) method=style ;;
  1) method=contrast ;;
  *) exit 2 ;;
esac
exec /usr/bin/python -u -m experiments.synthetic_al_v1.pipeline train --method "$method"
