#!/bin/bash
#SBATCH -J attn-tsweep
#SBATCH -p GPU-shared
#SBATCH -t 12:00:00
#SBATCH --gres=gpu:v100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -o benchmarks/results/%x-%j.out
#SBATCH -e benchmarks/results/%x-%j.err
#SBATCH -A cis260267p

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p benchmarks/results

echo "host=$(hostname)"
echo "date=$(date)"
echo "pwd=$PWD"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"

module purge || true
module load cuda/11.7.1 2>/dev/null || module load cuda 2>/dev/null || true
module load anaconda3 2>/dev/null || module load python/3.10.0 2>/dev/null || true

if [[ -n "${CONDA_ENV:-}" ]]; then
  # shellcheck disable=SC1091
  source activate "$CONDA_ENV" 2>/dev/null || conda activate "$CONDA_ENV" || true
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
fi

python -V
python -c "import matplotlib" 2>/dev/null || pip install --user matplotlib

bash compile_cuda.sh

SEQ_LENS="${SEQ_LENS:-40,128,256,512,1024}"
TAG="${TAG:-baseline}"
TOKEN_BUDGET="${TOKEN_BUDGET:-4096}"
WARMUP="${WARMUP:-2}"
ITERS="${ITERS:-5}"

python benchmarks/bench_attn_tsweep.py \
  --seq-lens "$SEQ_LENS" \
  --token-budget "$TOKEN_BUDGET" \
  --warmup "$WARMUP" \
  --iters "$ITERS" \
  --tag "$TAG" \
  --out-dir benchmarks/results

python benchmarks/plot_attn_tsweep.py \
  --csv "benchmarks/results/attn_tsweep_${TAG}.csv" \
  --out-dir benchmarks/results \
  --title "Unfused MiniTorch baseline"

echo "done $(date)"
ls -la benchmarks/results/
