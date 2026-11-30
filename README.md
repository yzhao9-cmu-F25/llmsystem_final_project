# llmsystem_final_project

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

Example: `python -m project.benchmark_minitorch_flash --lengths 512` reproduces the single-shape table below.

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

