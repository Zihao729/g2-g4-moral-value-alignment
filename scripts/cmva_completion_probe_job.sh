#!/bin/bash
#SBATCH --job-name=g4-completion-check
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=gpuA100x4-interactive,gpuA100x8-interactive,gpuH200x8-interactive,gpuA40x4-interactive
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:10:00
#SBATCH --output=/path/to/g4_project/outputs/cmva_completion_fix_v1/job_%j.out
#SBATCH --error=/path/to/g4_project/outputs/cmva_completion_fix_v1/job_%j.err
set -euo pipefail
cd /path/to/g4_project
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec .venv-paper/bin/python scripts/cmva_completion_probe.py
