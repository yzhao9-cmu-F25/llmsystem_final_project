#!/bin/bash
#SBATCH -N 1
#SBATCH -p GPU-shared
#SBATCH -A cis260267p
#SBATCH -t 02:00:00
#SBATCH --gpus=v100:1
#SBATCH --job-name=attn-nsys
#SBATCH --output=benchmarks/results/log/nsight/attn_nsys_%j.out
#SBATCH --error=benchmarks/results/log/nsight/attn_nsys_%j.err
#
# Nsight Systems baseline for one attention T (default 512).
# Optional: SEQ_LEN=128 sbatch benchmarks/run_baseline_nsys.sbatch

set -euo pipefail

cd ~/llmsystem_final_project/minitorch/
mkdir -p benchmarks/results/log/nsight benchmarks/results/nsight

echo "host=$(hostname)"
echo "date=$(date)"
echo "pwd=$(pwd)"

module purge || true
module load anaconda3/2024.10-1
module load cuda/12.4.0
eval "$(conda shell.bash hook)"
conda activate llmsys_hw

# Prefer the CUDA module's libraries over a newer conda cudart (avoids nsys API-index errors).
export CUDA_HOME="${CUDA_HOME:-/opt/packages/cuda/v12.4.0}"
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"

nvidia-smi
which python
python -V
nvcc --version
which nsys
nsys --version

python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda)
major, minor = torch.cuda.get_device_capability(0)
print("device", torch.cuda.get_device_name(0), "cc", f"{major}.{minor}")
if (major, minor) < (7, 5):
    print("WARNING: this GPU is CC {}.{} ; install a torch build with sm_70 "
          "(e.g. cu118) if you see unsupported-CC warnings.".format(major, minor))
PY

bash compile_cuda.sh

SEQ_LEN="${SEQ_LEN:-512}"
TAG="${TAG:-baseline_t${SEQ_LEN}}"
OUT_DIR="benchmarks/results/nsight"
REP="${OUT_DIR}/${TAG}"

# Wall-clock probe without profiler.
python benchmarks/bench_attn_tsweep.py \
  --seq-lens "${SEQ_LEN}" \
  --no-model \
  --no-step \
  --warmup 1 \
  --iters 3 \
  --tag "nsys_probe_${SEQ_LEN}" \
  --out-dir "${OUT_DIR}"

# Timeline: kernels vs memcpy / malloc.
# If analysis prints TargetProfilingFailed but still writes .nsys-rep, stats below may still work.
nsys profile \
  -t cuda \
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
  echo "nsys=$(nsys --version 2>&1 | head -1)"
  echo "CUDA_HOME=${CUDA_HOME}"
  echo "LD_LIBRARY_PATH=${LD_LIBRARY_PATH}"
  echo
  nsys stats --report cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum "${REP}.nsys-rep"
} | tee "${STATS_TXT}"

echo "Wrote ${REP}.nsys-rep"
echo "Wrote ${STATS_TXT}"
ls -la "${OUT_DIR}/"
echo "Job finished at $(date)"