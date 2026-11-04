#!/bin/bash
#SBATCH -N 1
#SBATCH -p GPU-shared
#SBATCH -A cis260267p
#SBATCH -t 12:00:00
#SBATCH --gpus=v100:1
#SBATCH --job-name=attn-tsweep
#SBATCH --output=benchmarks/results/log/attn_tsweep_%j.out
#SBATCH --error=benchmarks/results/log/attn_tsweep_%j.err

set -euo pipefail

cd ~/llmsystem_final_project/minitorch/
mkdir -p benchmarks/results/log/

echo "host=$(hostname)"
echo "date=$(date)"
echo "pwd=$(pwd)"

module load anaconda3/2024.10-1
eval "$(conda shell.bash hook)"
module load cuda/12.4.0
conda activate llmsys_hw

nvidia-smi
which python
python -V
nvcc --version

bash compile_cuda.sh

SEQ_LENS="${SEQ_LENS:-40,128,256,512,1024}"
TAG="${TAG:-baseline}"
TOKEN_BUDGET="${TOKEN_BUDGET:-4096}"
WARMUP="${WARMUP:-2}"
ITERS="${ITERS:-5}"

python benchmarks/bench_attn_tsweep.py \
  --seq-lens "${SEQ_LENS}" \
  --token-budget "${TOKEN_BUDGET}" \
  --warmup "${WARMUP}" \
  --iters "${ITERS}" \
  --tag "${TAG}" \
  --out-dir benchmarks/results

python benchmarks/plot_attn_tsweep.py \
  --csv "benchmarks/results/attn_tsweep_${TAG}.csv" \
  --out-dir benchmarks/results \
  --title "Unfused MiniTorch baseline"

echo "Job finished at $(date)"
ls -la benchmarks/results/
