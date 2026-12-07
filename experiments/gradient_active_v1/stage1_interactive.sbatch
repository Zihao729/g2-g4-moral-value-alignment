#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=gpuA100x4-interactive,gpuA100x8-interactive,gpuH200x8-interactive,gpuA40x4-interactive
#SBATCH --job-name=g4_gradAL2k
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:04:00
#SBATCH --signal=B:USR1@45
#SBATCH --chdir=/path/to/g4_project
#SBATCH --output=/path/to/g4_project/outputs/gradient_active_v1/seed101/stage1_%j.log
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
exec /usr/bin/python -u -m experiments.gradient_active_v1.pipeline stage1
