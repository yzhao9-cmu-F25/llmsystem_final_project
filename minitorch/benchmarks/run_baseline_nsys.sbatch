#!/bin/bash
#SBATCH -N 1
#SBATCH -p GPU-shared
#SBATCH -A cis260267p
#SBATCH -t 02:00:00
#SBATCH --gpus=v100:1
#SBATCH --job-name=attn-nsys
#SBATCH --output=benchmarks/results/nsight/attn_nsys_%j.out
#SBATCH --error=benchmarks/results/nsight/attn_nsys_%j.err

# Nsight Systems baseline for one attention T (default 512).

set -euo pipefail

cd ~/llmsystem_final_project/minitorch/
mkdir -p benchmarks/results/nsight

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
which nsys || true
nsys --version || true

bash compile_cuda.sh

SEQ_LEN="${SEQ_LEN:-512}"
TAG="${TAG:-baseline_t${SEQ_LEN}}"
OUT_DIR="benchmarks/results/nsight"
REP="${OUT_DIR}/${TAG}"

# Wall-clock probe without profiler (sanity check).
python benchmarks/bench_attn_tsweep.py \
  --seq-lens "${SEQ_LEN}" \
  --no-model \
  --no-step \
  --warmup 1 \
  --iters 3 \
  --tag "nsys_probe_${SEQ_LEN}" \
  --out-dir "${OUT_DIR}"

# Timeline: kernels vs memcpy / malloc.
nsys profile \
  -t cuda,nvtx \
  -o "${REP}" \
  --force-overwrite true \
  python benchmarks/bench_attn_tsweep.py \
    --seq-lens "${SEQ_LEN}" \
    --no-model \
    --no-step \
    --warmup 1 \
    --iters 3 \
    --tag "nsys_run_${SEQ_LEN}" \
    --out-dir "${OUT_DIR}"

STATS_TXT="${OUT_DIR}/${TAG}_stats.txt"
{
  echo "=== nsys stats ${TAG} ==="
  echo "date=$(date)"
  echo "host=$(hostname)"
  echo "seq_len=${SEQ_LEN}"
  echo
  nsys stats --report cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum "${REP}.nsys-rep"
} | tee "${STATS_TXT}"

echo "Wrote ${REP}.nsys-rep"
echo "Wrote ${STATS_TXT}"
ls -la "${OUT_DIR}/"
echo "Job finished at $(date)"
