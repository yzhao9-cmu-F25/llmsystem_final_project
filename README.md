# llmsystem_final_project

## Schedule

Deadlines: **poster Fri 2026-12-04**, **report Mon 2026-12-07**.
Rule: anything not done by Wed night is cut from the poster; the report can only use results we already have.

| day | goal | TODO items |
|---|---|---|
| Mon 11/30 | close out the ablation chain, start integration | `v3-contig` (code done, measurement blocked: instance offline) |
| Tue 12/01 | end-to-end works in MiniTorch | measure `v3-contig`; MHA integration test + short training run |
| Wed 12/02 | last kernel step + all numbers frozen | dQ atomic reduction (time-boxed); ncu per version; launch full epoch |
| Thu 12/03 | poster | plot script from `results/*.json`; poster layout and text |
| Fri 12/04 | **poster due** | final pass |
| Sat–Sun | report | methods, results, analysis (reuse poster figures) |
| Mon 12/07 | **report due** | final pass |

Items marked *(stretch)* below are only done if the schedule has slack.

## TODO

### 1. Experiment infrastructure
- [x] Sequence-length sweep benchmark (L = 512 … 4096), per-cell subprocess so OOM does not kill the sweep
- [x] `--flash-only`, `--label`, `--out results/<tag>.json` (records GPU, date, `kernel_md5`, settings)
- [x] Tag the V1 kernel as `v1-baseline`
- [x] Save the full V1 sweep (incl. MiniTorch baselines) as `results/v1-baseline.json`
- [ ] Label the HW4 fused-softmax L > 1024 abort as `UNSUP` instead of `FAIL`
- [ ] Run `--lengths 8192` to record the MiniTorch OOM point *(stretch)*

### 2. Isolated kernel optimizations (one commit + tag + `--flash-only` sweep each)
- [x] `v2-4warp`: D=32 four-warp query split only, without contiguous Q/dO loads
  (bwd vs v1: -11% @512, -20% @1024, -7% @2048, -9% @4096; gain shrinks at large L, likely dQ atomics)
- [ ] `v3-contig`: add contiguous Q/dO loads on top, keep only if it helps
- [ ] Reduce dQ `atomicAdd` contention (bwd/fwd is ~15x at L=4096, target ~2.5–3x)
- [ ] Check every step at D=64 as well (or document D=32-only optimizations) *(stretch)*
- [ ] For each version keep: fwd/bwd ms per L, peak GPU memory, 85 tests pass, max error vs fp64

### 3. Profiling (explains *why* each step is faster)
- [ ] ncu per version: DRAM bytes read/write, achieved occupancy, registers/thread, smem/block, atomic throughput
- [ ] Roofline plot on V100 with every version marked *(stretch)*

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
- [ ] `tests/test_flash_mha.py` passes on the GPU (flash MHA == unfused MHA, output and all gradients)
- [ ] Short training run (a few hundred steps): loss curve matches HW4 fused with the same seed
- [ ] Final full epoch with the final kernel: tokens/s, loss vs HW4 fused
- [ ] Extra run with larger `model_max_length` (e.g. 256/512), since L=40 hides the memory benefit *(stretch)*

### 6. Poster
- [x] Kernel illustrations for v1 / v2 / v3 (`poster/figures/kernel_v*.svg`, `poster/make_kernel_figures.py`)
- [ ] Figures generated from `results/*.json`: time vs L, memory vs L (log-log), per-optimization ablation bars
- [ ] Note what drives each speedup (framework/PCIe overhead vs IO-awareness vs kernel tuning)

## Running the benchmark

### Build, test, benchmark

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
| `--label NAME` | none | version name stored in the output, e.g. `v2-4warp` |
| `--out PATH` | none | save results + metadata (GPU, date, `kernel_md5`, settings) as JSON |

Example: `python -m project.benchmark_minitorch_flash --lengths 512` reproduces the single-shape table below.

Per-optimization run (a few seconds, baselines are already in `results/v1-baseline.json`):

```bash
python -m project.benchmark_minitorch_flash --flash-only --label v2-4warp --out results/v2-4warp.json
```

`kernel_md5` identifies the exact `src/flash_attention.cu` that ran, since the remote copy is synced
with scp and its git commit may not match.

Output: one Markdown table per length (printed as soon as that length finishes), then a summary table.
Each (implementation, length) runs in its own subprocess, so an out-of-memory kill shows up as `OOM`
in that cell instead of aborting the sweep.

- `fwd_ms` / `bwd_ms`: median wall time with `cuda.synchronize()` around each call.
  Flash: 2 warmup + 5 timed. MiniTorch: 1 warmup + `--baseline-repeats` timed.
- `peak_mem_MB`: Flash reports peak **GPU** memory (torch allocator). MiniTorch reports peak **host**
  memory (tracemalloc, one fwd+bwd, mask included), because MiniTorch tensors live in numpy and are
  copied to the GPU per op.
- Every MiniTorch cell is first checked against the Flash output and gradients (`assert_allclose`).

## Benchmark
> benchmark against homework4 minitorch(fused and unfused)
### Flash attention1 baseline
Tesla V100-PCIE-32GB | shape=(1, 8, 512, 32) | causal FP32 | median of 5 (after 2 warmup)
| implementation    |  fwd_ms |  bwd_ms | fwd_vs_flash | bwd_vs_flash |
|-------------------|--------:|--------:|-------------:|-------------:|
| flash             |   0.268 |   2.198 |         1.0x |         1.0x |
| unfused           | 131.454 | 516.157 |       490.7x |       234.8x |
| hw4_fused_softmax | 103.350 | 268.495 |       385.8x |       122.2x |

#### Sequence-length sweep

Tesla V100-PCIE-32GB | B=1 H=8 D=32 | causal FP32 | flash: median of 5 (2 warmup), minitorch: median of 3 (1 warmup)

L = 512
| implementation    |  fwd_ms |  bwd_ms | fwd_vs_flash | bwd_vs_flash | peak_mem_MB | mem_on |
|-------------------|--------:|--------:|-------------:|-------------:|------------:|-------:|
| flash             |   0.274 |   2.270 |         1.0x |         1.0x |         4.0 |    GPU |
| unfused           | 134.736 | 560.417 |       491.4x |       246.9x |       147.8 |   host |
| hw4_fused_softmax |  82.489 | 319.965 |       300.8x |       141.0x |       107.5 |   host |

L = 1024
| implementation    |  fwd_ms |   bwd_ms | fwd_vs_flash | bwd_vs_flash | peak_mem_MB | mem_on |
|-------------------|--------:|---------:|-------------:|-------------:|------------:|-------:|
| flash             |   0.612 |    6.336 |         1.0x |         1.0x |         8.1 |    GPU |
| unfused           | 865.140 | 2827.162 |      1412.6x |       446.2x |       583.4 |   host |
| hw4_fused_softmax | 550.439 | 1541.834 |       898.8x |       243.4x |       423.0 |   host |

L = 2048
| implementation    |   fwd_ms |    bwd_ms | fwd_vs_flash | bwd_vs_flash | peak_mem_MB | mem_on |
|-------------------|---------:|----------:|-------------:|-------------:|------------:|-------:|
| flash             |    1.616 |    20.939 |         1.0x |         1.0x |        16.1 |    GPU |
| unfused           | 3274.113 | 10704.486 |      2026.1x |       511.2x |      2318.7 |   host |
| hw4_fused_softmax |     FAIL |      FAIL |            - |            - |        FAIL |      - |

L = 4096
| implementation    |    fwd_ms |    bwd_ms | fwd_vs_flash | bwd_vs_flash | peak_mem_MB | mem_on |
|-------------------|----------:|----------:|-------------:|-------------:|------------:|-------:|
| flash             |     4.694 |    70.155 |         1.0x |         1.0x |        32.2 |    GPU |
| unfused           | 13966.826 | 46085.419 |      2975.5x |       656.9x |      9245.2 |   host |
| hw4_fused_softmax |      FAIL |      FAIL |            - |            - |        FAIL |      - |

Summary (bwd_ms / peak_mem_MB)
| L    | flash bwd | unfused bwd | hw4_fused_softmax bwd | flash MB | unfused MB | hw4_fused_softmax MB |
|------|----------:|------------:|----------------------:|---------:|-----------:|---------------------:|
| 512  |     2.270 |     560.417 |               319.965 |      4.0 |      147.8 |                107.5 |
| 1024 |     6.336 |    2827.162 |              1541.834 |      8.1 |      583.4 |                423.0 |
| 2048 |    20.939 |   10704.486 |                  FAIL |     16.1 |     2318.7 |                 FAIL |
| 4096 |    70.155 |   46085.419 |                  FAIL |     32.2 |     9245.2 |                 FAIL |

Notes:
- `hw4_fused_softmax` FAIL at L > 1024 is not a bug in this project: the HW4 softmax kernel only
  supports rows up to 1024 (`src/softmax_kernel.cu:263`) and throws, which aborts the process (exit -6).
- Flash memory grows linearly with L (4 → 8 → 16 → 32 MB); the MiniTorch baselines grow
  quadratically (~4x per doubling) because they materialize B·H·L·L score tensors.

### Kernel optimization progress (Flash only)

Tesla V100-PCIE-32GB | B=1 H=8 D=32 | causal FP32 | median of 5 after 2 warmup.
Raw data: `llmsys_hw4/results/<tag>.json`. Delta is relative to `v1-baseline`.

Backward (ms)
| version       | kernel_md5 |  L=512 | L=1024 | L=2048 | L=4096 |
|---------------|-----------:|-------:|-------:|-------:|-------:|
| `v1-baseline` |   c43c4fa3 |  2.263 |  6.400 | 21.122 | 70.935 |
| `v2-4warp`    |   8440da66 |  2.010 |  5.147 | 19.543 | 64.855 |
| delta v2      |            | -11.2% | -19.6% |  -7.5% |  -8.6% |

Forward (ms)
| version       |  L=512 | L=1024 | L=2048 | L=4096 |
|---------------|-------:|-------:|-------:|-------:|
| `v1-baseline` |  0.268 |  0.613 |  1.652 |  4.751 |
| `v2-4warp`    |  0.267 |  0.610 |  1.602 |  4.672 |

Peak GPU memory is unchanged across versions: 4.0 / 8.1 / 16.1 / 32.2 MB.

Notes:
- `v2-4warp` only touches the backward kernel (forward differences are run-to-run noise, < 3%).
- The backward gain shrinks at large L (−20% at 1024 → −9% at 4096): more K/V blocks
  `atomicAdd` into the same dQ rows as L grows, which the extra warps do not help with.

