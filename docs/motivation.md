# Why each optimization

Every step follows the same loop: measure a bottleneck with Nsight Compute, apply the technique that
targets it, then check that the same metric moved. Numbers are from an A100-SXM4-40GB, causal FP32,
B=1 H=8 D=32 (`llmsys_hw4/results/<tag>-a100.json`, `llmsys_hw4/reports/<tag>-a100_L*.csv`).

> References below were collected from memory. Check section titles against the papers and the
> current CUDA documentation before citing them in the poster or report.

## Overview

| version | technique | symptom (ncu, before) | effect (ncu / time, after) |
|---|---|---|---|
| `v1-baseline` | tiled attention + online softmax, one warp per block | — | — |
| `v2-4warp` | 4 warps per block in both kernels | achieved occupancy 3% (L=1024) | occupancy 11–22%; fwd −9…−21%, bwd −10…−17% (L ≤ 2048) |
| `v3-contig` | coalesced tile loads in both kernels | 31–32 global-load sectors per request | 4.8–5.6 sectors per request; fwd −56…−69% vs v1, bwd unchanged |
| `v4-dq-reduce` | warp-level dQ reduction before `atomicAdd` | 3.2 G L2 atomic-reduction sectors at L=4096, identical in v1–v3 | 12.7 M sectors (254x fewer); issue active 1.6% → 34.6%; bwd 3.0–6.7x faster than v3 |

## Algorithm: IO-aware attention

**Motivation.** Standard attention writes the B·H·L·L score and probability matrices to memory, so
memory grows as O(L²). In MiniTorch this is worse: every op copies its full input and output between
host and GPU. Measured peak memory of MiniTorch unfused attention: 148 MB at L=512, 9.2 GB at L=4096.
The HW4 fused softmax kernel keeps a whole row on chip, so it fails above L=1024.

**Technique.** Tile Q, K, V so that a tile fits in shared memory/registers, and combine tiles with an
online softmax (running max m, running sum l, rescale the partial output when m changes). The forward
saves only O and logsumexp; the backward recomputes the probabilities from Q, K and logsumexp.

**Result.** Flash peak GPU memory is 4 / 8 / 16 / 32 MB at L = 512 / 1024 / 2048 / 4096 (O(L)), and
HBM reads of the backward kernel are 21 MB at L=4096.

**References.**
- T. Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, NeurIPS 2022.
- T. Dao, *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*, 2023.
- M. Milakov, N. Gimelshein, *Online normalizer calculation for softmax*, 2018.

## v2-4warp: more warps per block

**Motivation.** In v1 each block has a single warp (32 threads). Nsight Compute shows achieved
occupancy of 2.9% (forward) and 3.0% (backward) at L=1024. With so few resident warps an SM has
nothing to switch to while a warp waits on memory, so latency is exposed. B·H = 8 is small, so the
grid alone does not fill the 108 SMs either.

**Technique.** Four warps per block for D=32.
- Forward: the 4 warps keep the same 32 query rows and split the K/V tiles round-robin. Each warp
  runs the online softmax over its tiles; the 4 partial states (m, l, O) are merged in shared memory
  with the same rescaling rule used between tiles.
- Backward: the 4 warps keep the same 32 keys and split the query rows round-robin; their dK/dV
  partials are summed in shared memory.

**Result.** Achieved occupancy rises to 11–12% (L=1024) and 22% (forward, L=4096), close to the
theoretical limit (backward capped at 12.5% by 255 registers/thread, forward at 25% by shared memory).
Forward −9…−21%, backward −10…−17% for L ≤ 2048. At L=4096 the backward does not improve (see v4).

**Design note (likely question).** FlashAttention-2 §3.3 argues against splitting K/V across warps
in the forward ("split-K": every warp writes partial results to shared memory, synchronizes and adds
them) and instead splits Q across warps. Our forward v2 is split-K. Reason: our tiles map one thread
to one query row with 32-row tiles; splitting Q across 4 warps means 128-row tiles and a 4x smaller
grid (64 blocks at L=1024, fewer than the 108 SMs). Split-K keeps the grid size, and the merge happens
once per block. An FA2-style Q split is a possible ablation.

**References.**
- NVIDIA, *CUDA C++ Best Practices Guide*, section "Occupancy".
- T. Dao, *FlashAttention-2*, §3.2 "Parallelism" (parallelize over the sequence dimension when the
  batch × heads is small) and §3.3 "Work Partitioning Between Warps".

## v3-contig: coalesced tile loads

**Motivation.** In v1/v2 each thread copies one whole row of a tile, so at a given step the 32 lanes
of a warp read addresses 128 bytes apart. Nsight Compute shows 31–32 sectors per global-load request:
one warp load turns into 32 separate memory transactions.

**Technique.** Treat a tile as one contiguous array (32 rows × D floats are adjacent in memory) and let
consecutive threads read consecutive elements. One warp step then reads 32 adjacent floats = one
128-byte transaction.

**Result.** Sectors per request drop to 4.8 (forward) and 5.6 (backward) at L=4096. The forward gets
2.6x faster than v2 (1.265 ms vs 3.367 ms at L=4096) because it was load-bound. The backward does not
change: its loads were never the bottleneck. Same technique, opposite effect, explained by the next
bottleneck.

**References.**
- NVIDIA, *CUDA C++ Best Practices Guide*, section "Coalesced Access to Global Memory".
- NVIDIA, *Nsight Compute Profiling Guide*, "Memory Workload Analysis" (sectors per request as the
  coalescing indicator).

## v4-dq-reduce: warp-level dQ reduction

**Motivation.** The backward runs one block per K/V tile, so many blocks contribute to the same dQ
rows and must use `atomicAdd`. Inside a block, the 32 lanes of a warp (one key each) all add into the
same `dq[q_row][d]` for every query row. Nsight Compute shows 3.22 G L2 atomic-reduction sectors at
L=4096, identical in v1, v2 and v3, while DRAM traffic is only 21 MB. The backward is 49x slower than
the forward at L=4096 (FlashAttention implementations are typically ~2.5–3x).

**Technique.** Sum the 32 lane contributions with `__shfl_xor_sync` (5 steps), then one lane issues a
single `atomicAdd` per (row, d). Same result up to floating-point summation order, 32x fewer atomics.

**Expected result.** L2 atomic sectors drop ~32x; the backward gain should be largest at long L.

**Result.** L2 atomic-reduction sectors 3.22 G → 12.7 M at L=4096 (254x: per query row, v3 issues 32 lanes ×
32 columns = 1,024 single-address atomics, while v4 issues one instruction whose 32 lanes write 32
consecutive floats = 4 sectors; 1,024 / 4 = 256). Issue active 1.6% → 34.6%, cycles per issued
instruction 121.8 → 8.0, and `long_scoreboard`, `lg_throttle`, `mio_throttle` stalls all drop to ~0.
Backward 62.3 → 10.4 ms at L=4096 (3.0–6.7x faster than v3 across L). Forward unchanged.

**References.**
- T. Dao, *FlashAttention-2*, backward pass: dQ is accumulated across thread blocks with atomic adds.
- NVIDIA Developer Blog, *Using CUDA Warp-Level Primitives* (2018).
- NVIDIA Developer Blog, *Faster Parallel Reductions on Kepler* (2014).

## What is not attributable to the kernel

End-to-end speedups against MiniTorch (427–1,086x vs HW4 fused, 806–3,257x vs unfused, v4) mostly come from
running attention as one kernel instead of many MiniTorch ops that each copy data host↔GPU. The kernel
tuning from v1 to v4 adds about 5x on top. MiniTorch timings vary up to ~2.6x between runs on
different containers; memory numbers are stable.
