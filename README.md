# llmsystem_final_project

## Schedule

Deadlines: **poster Fri 2026-12-04**, **report Mon 2026-12-07**.
Rule: anything not done by Wed night is cut from the poster; the report can only use results we already have.

| day | goal | TODO items |
|---|---|---|
| Mon 11/30 | close out the ablation chain, start integration | moved to A100 (Modal); `v2-4warp`, `v3-contig` measured + ncu |
| Tue 12/01 | end-to-end works in MiniTorch | MHA integration (tests pass); short training run |
| Wed 12/02 | last kernel step + all numbers frozen | dQ warp reduction (time-boxed); repeat sweeps 3x; launch full epoch |
| Thu 12/03 | poster | plot script from `results/*.json`; poster layout and text |
| Fri 12/04 | **poster due** | final pass |
| Sat–Sun | report | methods, results, analysis (reuse poster figures) |
| Mon 12/07 | **report due** | final pass |

Items marked *(stretch)* below are only done if the schedule has slack.

## TODO

### 1. Experiment infrastructure
- [x] Sequence-length sweep benchmark (L = 512 … 4096), per-cell subprocess so OOM does not kill the sweep
- [x] `--flash-only`, `--label`, `--out results/<tag>.json` (records GPU, date, `kernel_md5`, settings)
- [x] Modal A100 runner (`modal_app.py`) and ncu script (`project/ncu_profile.sh`)
- [x] A100 sweep + ncu for every tagged version (`results/<tag>-a100.json`, `reports/<tag>-a100_L*.csv`)
- [x] Repeat each A100 sweep 3x and report the median (`project/median_results.py`)
- [ ] Label the HW4 fused-softmax L > 1024 abort as `UNSUP` instead of `FAIL`
- [ ] Run `--lengths 8192` to record the MiniTorch OOM point *(stretch)*

### 2. Kernel optimizations (one commit + tag per technique, applied to forward and backward)
- [x] `v2-4warp`: 4 warps per block for D=32. Backward: warps split the query rows, dK/dV partials
  reduced in shared memory. Forward: warps split the K/V tiles, online-softmax states merged at the end
- [x] `v3-contig`: coalesced tile loads. Backward: Q/dO tile; forward: K/V tile
- [x] `v4-dq-reduce`: sum dQ over the warp with `__shfl_xor_sync`, then one `atomicAdd` per element.
  Backward 4.4–6.6x faster than v3; L2 atomic sectors 3.22 G -> 12.7 M at L=4096
- [ ] Check every step at D=64 as well (or document D=32-only optimizations) *(stretch)*
- [ ] Max error vs fp64 per version (tests already pass for every version)

### 3. Profiling (explains *why* each step is faster)
- [x] ncu per version at L=1024 / 4096: DRAM bytes, occupancy, registers, load sectors/request, L2 atomics
- [ ] Roofline plot on A100 with every version marked *(stretch)*

### 4. Baselines and comparisons
- [ ] FA1-style forward (KV-outer loop, rescale O in HBM) as an ablation against our FA2-style partitioning *(stretch)*
- ~~PyTorch SDPA comparison~~ (dropped: the project compares against MiniTorch / HW4 only)

### 5. End-to-end integration (MiniTorch MHA, machine translation)
- ~~Key padding mask in the kernel~~ (not needed: HW4 MHA passes an all-zero pad mask, causal mask only)
- [x] Attention dropout: off (`--attn-dropout false`) for every compared run; FFN / residual dropout kept.
  In-kernel dropout (Philox RNG replayed in backward) is future work
- [x] `minitorch/flash_attention_fn.py`: autograd `Function` around the kernel; MHA / TransformerLayer /
  DecoderLM take `use_flash_attention`; training script takes `--use-flash-attention`, `--attn-dropout`,
  `--samples-per-epoch`, `--n-epochs`, `--log`
- [x] `tests/test_flash_mha.py` passes on A100 (flash MHA == unfused MHA, output and all gradients)
- [x] Full epoch with the final kernel (v4): tokens/s, loss vs HW4 fused, same seed and container
- [x] Extra run with `--model-max-length 512 --batch-size 16` (30 steps)
- [ ] Host peak memory (RSS) in training; nvidia-smi is not a fair memory metric here *(optional)*

### 6. Poster
- [x] Kernel illustrations (`poster/figures/kernel_v*.svg`, `poster/make_kernel_figures.py`)
- [ ] Update the illustrations: they show the backward kernel only; add the forward panel for v2 / v3
- [ ] Figures generated from `results/*.json`: time vs L, memory vs L (log-log), per-optimization ablation bars
- [ ] Note what drives each speedup (framework/PCIe overhead vs IO-awareness vs kernel tuning)

## Running

### On Modal (A100, what the results below use)

`modal_app.py` builds a CUDA 12.8 image, copies `llmsys_hw4/`, compiles every kernel for `sm_80`,
runs one shell command inside `llmsys_hw4/`, and copies new files under `results/` and `reports/` back.

```bash
modal run modal_app.py --cmd "python -m pytest -q tests/test_flash_attention.py tests/test_flash_mha.py"
modal run modal_app.py --cmd "python -m project.benchmark_minitorch_flash --flash-only --label v3-contig-a100 --out results/v3-contig-a100.json"
modal run modal_app.py --cmd "bash project/ncu_profile.sh v3-contig-a100"      # L = 1024 4096
modal run modal_app.py --tag v1-baseline --cmd "..."                            # use that tag's kernel
```

`--tag` only swaps in `src/flash_attention.cu` from that tag; benchmark and test scripts come from the
working tree. ncu runs with `--clock-control none` (Modal cannot lock clocks), so use the benchmark for
timings and ncu for counters. Full reports (`reports/*.ncu-rep`, not in git) open in the Nsight Compute GUI.

### Locally / on a GPU box

All commands run from `llmsys_hw4/`:

```bash
cd llmsys_hw4
bash compile_cuda.sh                                  # rebuild after editing src/*.cu
python -m pytest -q tests/test_flash_attention.py     # correctness (85 tests)
python -m project.benchmark_minitorch_flash           # sweep L = 512 1024 2048 4096
```

Options:

| flag | default | meaning |
|---|---|---|
| `--lengths L1 L2 ...` | `512 1024 2048 4096` | sequence lengths to sweep |
| `--batch` / `--heads` / `--dim` | `1` / `8` / `32` | other shape dims |
| `--baseline-repeats N` | `3` | timed MiniTorch iterations per cell (slow at large L) |
| `--flash-only` | off | skip the MiniTorch baselines (they do not depend on our kernel) |
| `--label NAME` | none | version name stored in the output, e.g. `v2-4warp-a100` |
| `--out PATH` | none | save results + metadata (GPU, date, `kernel_md5`, settings) as JSON |

`kernel_md5` identifies the exact `src/flash_attention.cu` that ran; check it against
`git show <tag>:llmsys_hw4/src/flash_attention.cu | md5`.

Output: one Markdown table per length (printed as soon as that length finishes), then a summary table.
Each (implementation, length) runs in its own subprocess, so an out-of-memory kill shows up as `OOM`
in that cell instead of aborting the sweep.

- `fwd_ms` / `bwd_ms`: median wall time with `cuda.synchronize()` around each call.
  Flash: 2 warmup + 5 timed. MiniTorch: 1 warmup + `--baseline-repeats` timed.
- `peak_mem_MB`: Flash reports peak **GPU** memory (torch allocator). MiniTorch reports peak **host**
  memory (tracemalloc, one fwd+bwd, mask included), because MiniTorch tensors live in numpy and are
  copied to the GPU per op.
- Every MiniTorch cell is first checked against the Flash output and gradients (`assert_allclose`).

## Results (A100)

NVIDIA A100-SXM4-40GB (Modal) | B=1 H=8 D=32 | causal FP32 | median of 3 sweeps per version (each cell: median of 5 after 2 warmup).
Raw data: `llmsys_hw4/results/<tag>-a100.json` (median, with per-run values), `<tag>-a100-r{1,2,3}.json` (single sweeps), ncu: `llmsys_hw4/reports/<tag>-a100_L*.csv`.

### Kernel versions

| tag | forward kernel | backward kernel |
|---|---|---|
| `v1-baseline` | 1 warp per block; each lane copies one K/V row | 1 warp per block; each lane copies one Q/dO row |
| `v2-4warp` | 4 warps split the K/V tiles; online-softmax states merged | 4 warps split the query rows; dK/dV reduced in smem |
| `v3-contig` | + coalesced K/V tile loads | + coalesced Q/dO tile loads |
| `v4-dq-reduce` | unchanged | + dQ summed over the warp's 32 keys with `__shfl_xor_sync`, then one `atomicAdd` per element (lane d writes column d) |

### Forward (ms, change vs `v1-baseline`)

| version | kernel_md5 | L=512 | L=1024 | L=2048 | L=4096 |
|---|---|---:|---:|---:|---:|
| `v1-baseline` | c43c4fa3 | 0.266 | 0.564 | 1.596 | 3.672 |
| `v2-4warp` | ab6ad18f | 0.208 (-22%) | 0.492 (-13%) | 1.299 (-19%) | 3.350 (-9%) |
| `v3-contig` | 58177888 | 0.114 (-57%) | 0.223 (-60%) | 0.499 (-69%) | 1.255 (-66%) |
| `v4-dq-reduce` | 63da5420 | 0.115 (-57%) | 0.225 (-60%) | 0.493 (-69%) | 1.602 (-56%)* |

\* The forward kernel is unchanged in v4 (ncu: same instruction count, 1.23 vs 1.27 ms for v3). The
benchmark alternates fwd and bwd, and the forward timed right after the much busier v4 backward reads
slower at L=4096 in all 3 runs (spread 0.5%).

### Backward (ms, change vs `v1-baseline`)

| version | kernel_md5 | L=512 | L=1024 | L=2048 | L=4096 |
|---|---|---:|---:|---:|---:|
| `v1-baseline` | c43c4fa3 | 2.396 | 7.064 | 24.132 | 61.757 |
| `v2-4warp` | ab6ad18f | 1.940 (-19%) | 6.060 (-14%) | 22.156 (-8%) | 62.378 (+1%) |
| `v3-contig` | 58177888 | 1.955 (-18%) | 5.709 (-19%) | 22.550 (-7%) | 62.339 (+1%) |
| `v4-dq-reduce` | 63da5420 | 0.653 (-73%) | 1.297 (-82%) | 3.375 (-86%) | 10.423 (-83%) |

Peak GPU memory is the same for every version: 4.0 / 8.1 / 16.1 / 32.2 MB.

### Nsight Compute

| kernel | metric | `v1-baseline` | `v2-4warp` | `v3-contig` | `v4-dq-reduce` |
|---|---|---:|---:|---:|---:|
| forward | achieved occupancy, L=4096 | 9.3% | 22.3% | 21.2% | (unchanged) |
| | registers / thread | 168 | 95 | 95 | 95 |
| | global load sectors / request | 32.0 | 31.9 | 4.8 | 4.8 |
| | ncu time, L=4096 | 3.67 ms | 3.32 ms | 1.26 ms | (unchanged) |
| backward | achieved occupancy, L=4096 | 9.9% | 12.2% | 12.5% | 17.4% |
| | registers / thread | 255 | 255 | 226 | 168 |
| | global load sectors / request | 31.2 | 31.2 | 5.6 | 5.6 |
| | L2 atomic-reduction sectors, L=4096 | 3.22 G | 3.22 G | 3.22 G | **12.7 M** |
| | issue active, L=4096 | — | — | 1.6% | **34.6%** |
| | cycles per issued instruction, L=4096 | — | — | 121.8 | **8.0** |
| | DRAM read, L=4096 | 21.5 MB | 21.5 MB | 21.3 MB | 21.3 MB |

Backward warp stalls at L=4096 (cycles per issued instruction, by reason; `reports/<tag>-a100_L4096.csv`):

| reason | `v3-contig` | `v4-dq-reduce` |
|---|---:|---:|
| long_scoreboard | 34.4 | 0.3 |
| lg_throttle | 28.1 | 0.0 |
| mio_throttle | 27.0 | 0.0 |
| short_scoreboard | 22.1 | 4.7 |
| barrier | 6.7 | 0.1 |
| other | 3.5 | 2.9 |

Notes:
- The same technique has opposite effects on the two kernels. Coalesced loads make the forward 2.6x
  faster (it was load-bound) and leave the backward unchanged, because the backward was bound by the
  dQ `atomicAdd` (3.2 G L2 atomic sectors, identical in v1–v3).
- In v1–v3 every lane of a warp atomically adds into the same `dq[q_row][d]`. v4 sums the 32 lanes
  with `__shfl_xor_sync` first, then lane d writes column d: 254x fewer L2 atomic sectors, and the
  backward is 3.0–6.7x faster than v3.
- The atomics were behind almost every stall type, not only `lg_throttle`: with them gone,
  `long_scoreboard` and `mio_throttle` also drop to ~0 (loads were queued behind the atomics in L2).
- No register spills for D=32 in any version (`ptxas -v`); D=64 backward spills (596 B).
- Backward is now 6–7x slower than forward (FlashAttention-2 reports ~2.5–3x); the rest comes from
  one-thread-per-row tiles and FP32 without tensor cores.
- Single sweeps at L=2048 vary up to ~20% (v1, v2); the other cells stay within ~3% across the 3 runs.

### Flash (`v4-dq-reduce`) vs MiniTorch attention

Same container as the v4 flash numbers (`results/v4-dq-reduce-a100.json`, median of 3 sweeps).
MiniTorch numbers depend on the host CPU and PCIe of the container (up to ~2.6x between containers),
so treat the speedups as order of magnitude. Memory numbers are stable.

| L | flash fwd+bwd (ms) | HW4 fused fwd+bwd (ms) | unfused fwd+bwd (ms) | vs HW4 fused | vs unfused | peak memory: flash (GPU) / fused / unfused (host) |
|---:|---:|---:|---:|---:|---:|---|
| 512 | 0.768 | 327.7 | 619.1 | 427x | 806x | 4.0 / 107.6 / 147.8 MB |
| 1024 | 1.522 | 1,652.8 | 2,911.4 | 1,086x | 1,913x | 8.1 / 423.1 / 583.4 MB |
| 2048 | 3.868 | not supported | 9,948.8 | - | 2,572x | 16.1 / - / 2318.6 MB |
| 4096 | 12.024 | not supported | 39,169.0 | - | 3,257x | 32.2 / - / 9245.1 MB |

- HW4 fused softmax stops at L=1024: the kernel keeps one row on chip (`src/softmax_kernel.cu:263`)
  and throws above that (its message says 512, the real limit is 1024).
- Flash memory grows linearly with L; MiniTorch grows quadratically because it materializes
  B·H·L·L score tensors (on the host, copied to the GPU per op).
- Most of the end-to-end speedup comes from running attention as one kernel instead of many
  MiniTorch ops with a host↔GPU copy each; the kernel tuning (v1 → v4) adds about 5x on top.

### End-to-end MiniTorch training (`v4-dq-reduce`)

IWSLT14 de-en machine translation, 4-layer pre-LN decoder (n_embd 256, 8 heads), Adam lr 0.02, seed
11111, attention dropout off in both runs. Both configurations of a setting ran back to back in one
A100 container. Logs: `llmsys_hw4/results/train/{epoch,long512}-{hw4fused,flash-v4}.jsonl` (per step:
loss, tokens/s, fwd/bwd/opt seconds); chart: `poster/figures/training.pdf`.

| setting | steps | HW4 fused tokens/s | flash tokens/s | speedup | wall time (fused / flash) | loss, last steps (fused / flash) |
|---|---:|---:|---:|---:|---|---|
| L=40, batch 128, full epoch | 157 | 411 | 437 | +6% | 1945 / 1802 s | 5.463 / 5.460 (last 10) |
| L=512, batch 16 | 30 | 171 | 241 | +41% | 1483 / 1033 s | 7.136 / 7.171 (last 5) |

Tokens/s is the median over steps after the first 3.

- Same seed, same first loss (9.362 / 9.403); the curves stay together, so flash does not change
  training behavior.
- The gain grows with L because attention becomes a larger share of the step. Most of each step is
  still MiniTorch's other ops with host↔GPU copies.
- nvidia-smi shows *higher* GPU memory for flash (1627 vs 1003 MiB at L=40, 2189 vs 1364 MiB at
  L=512). MiniTorch keeps tensors on the host, so the HW4 path's L×L scores never stay on the GPU,
  while the flash Function keeps q/k/v/out/lse on the GPU until backward (~160 MB at L=512; the rest
  of the gap is unexplained, probably allocator caching). Do not quote training GPU memory as a win;
  the memory claim rests on the attention benchmark above.

## Appendix: V100 (earlier runs)

Tesla V100-PCIE-32GB | B=1 H=8 D=32 | causal FP32 | `v1-baseline` kernel only
(`results/v1-baseline.json`). Flash: median of 5 (2 warmup), MiniTorch: median of 3 (1 warmup).

| L | flash fwd | flash bwd | unfused fwd | unfused bwd | HW4 fused fwd | HW4 fused bwd | peak memory: flash (GPU) / fused / unfused (host) |
|---:|---:|---:|---:|---:|---:|---:|---|
| 512 | 0.268 | 2.263 | 158.849 | 586.859 | 90.172 | 359.446 | 4.0 / 107.5 / 147.8 MB |
| 1024 | 0.613 | 6.400 | 895.843 | 3019.142 | 571.664 | 1681.519 | 8.1 / 423.0 / 583.4 MB |
| 2048 | 1.652 | 21.122 | 3544.551 | 11371.094 | not supported | not supported | 16.1 / - / 2318.7 MB |
| 4096 | 4.751 | 70.935 | 14029.733 | 47479.312 | not supported | not supported | 32.2 / - / 9245.2 MB |

On V100 an intermediate backward-only 4-warp kernel (not tagged on this branch) improved the backward
by 11% / 20% / 8% / 9% at L = 512 / 1024 / 2048 / 4096.
