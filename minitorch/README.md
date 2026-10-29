# minitorch

MiniTorch package root for the 11-868 final project (FlashAttention).

Baseline timing (PSC):

```bash
mkdir -p benchmarks/results
# edit -A in benchmarks/run_attn_tsweep.sbatch
sbatch benchmarks/run_attn_tsweep.sbatch
```

Interactive / local GPU:

```bash
bash compile_cuda.sh
python benchmarks/bench_attn_tsweep.py --tag baseline
python benchmarks/plot_attn_tsweep.py --csv benchmarks/results/attn_tsweep_baseline.csv
```
