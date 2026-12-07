#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:10:00
#SBATCH --signal=B:USR1@60
#SBATCH --output=/path/to/g4_project/outputs/al70_full100_v1/agg_%j.out
#SBATCH --error=/path/to/g4_project/outputs/al70_full100_v1/agg_%j.err
set -euo pipefail
cd /path/to/g4_project
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec .venv-paper/bin/python scripts/al70_full100_aggregate.py "$@"
