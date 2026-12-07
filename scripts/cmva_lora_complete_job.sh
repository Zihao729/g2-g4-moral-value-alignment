#!/bin/bash
#SBATCH --job-name=g4-lora-complete
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=gpuA100x4-interactive,gpuA100x8-interactive,gpuH200x8-interactive,gpuA40x4-interactive
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --signal=B:USR1@120
#SBATCH --output=/path/to/g4_project/outputs/cmva_lora_complete_v1/job_%j.out
#SBATCH --error=/path/to/g4_project/outputs/cmva_lora_complete_v1/job_%j.err
set -euo pipefail
cd /path/to/g4_project
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv-paper/bin/python scripts/cmva_lora_complete.py --target-batches "${1:-1}" &
worker=$!
trap 'kill -USR1 "$worker" 2>/dev/null || true' USR1 TERM
set +e
wait "$worker"
status=$?
if kill -0 "$worker" 2>/dev/null; then wait "$worker"; status=$?; fi
set -e
if [ "$status" -ne 0 ]; then exit "$status"; fi
exec .venv-paper/bin/python scripts/cmva_lora_evaluate.py --step "${1:-1}"
