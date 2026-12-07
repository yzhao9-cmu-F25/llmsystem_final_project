#!/usr/bin/env bash
# Nsight Compute profile of the FlashAttention kernels for one kernel version.
#
#   bash project/ncu_profile.sh v3-contig [L ...]      (default L = 1024 4096)
#
# For each L it writes
#   reports/<label>_L<L>.ncu-rep   full report (--set full), open in the Nsight Compute GUI
#   reports/<label>_L<L>.csv       selected metrics, one row per kernel launch
# The profiled process runs one forward and one backward (fwd, delta, bwd kernels).
# --clock-control none: Modal containers cannot lock GPU clocks, so ncu durations
# vary a bit; use the benchmark script for timings and ncu for counters.
set -euo pipefail

label=$1
shift
lengths=${*:-"1024 4096"}

METRICS=(
  gpu__time_duration.sum
  dram__bytes_read.sum
  dram__bytes_write.sum
  sm__warps_active.avg.pct_of_peak_sustained_active
  sm__maximum_warps_per_active_cycle_pct
  launch__registers_per_thread
  launch__shared_mem_per_block_static
  launch__grid_size
  launch__block_size
  sm__throughput.avg.pct_of_peak_sustained_elapsed
  gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed
  l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum
  l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum
  lts__t_sectors_op_red.sum
  lts__t_sectors_op_atom.sum
  l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum
  smsp__inst_executed.sum
  # warp stall breakdown: cycles a warp waits per issued instruction, split by reason
  smsp__issue_active.avg.pct_of_peak_sustained_active
  smsp__average_warp_latency_per_inst_issued.ratio
  "regex:smsp__average_warps_issue_stalled_.*_per_issue_active\.ratio"
)
metrics=$(IFS=,; echo "${METRICS[*]}")

mkdir -p reports
for L in $lengths; do
  out=reports/${label}_L${L}
  ncu --clock-control none --set full --metrics "$metrics" -k regex:flash_attn --launch-count 3 \
      -f -o "$out" \
      python -m project.benchmark_minitorch_flash --worker flash --shape 1 8 "$L" 32 --warmup 0 --repeats 1
  ncu --import "$out.ncu-rep" --csv --page raw --metrics "$metrics" > "$out.csv"
  echo "wrote $out.ncu-rep $out.csv"
done
