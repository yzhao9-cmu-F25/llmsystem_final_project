# Poster talk: pitch and Q&A

Numbers are A100-SXM4-40GB, B=1, H=8, D=32, causal FP32, median of 3 sweeps (see README).

## 30-second version

Standard attention stores the L×L score matrix, so memory grows quadratically. We wrote a
FlashAttention-2 style fused kernel (forward and backward) for MiniTorch that never stores that
matrix: memory is linear in L, and against HW4's fused softmax it uses 52x less memory and is about
1,000x faster at L=1024, and it keeps going to L=4096 where HW4 stops. Then we optimized it one
technique at a time and used Nsight Compute to explain every step. Plugged into MiniTorch training,
it is 41% faster at L=512 with the same loss curve.

## 2-minute walkthrough (follow the poster)

1. **Problem (section 1).** Attention materializes L×L scores. In MiniTorch that is also many small
   ops, each copying data between host and GPU. Goal: one fused, IO-aware FP32 kernel for fwd + bwd.
2. **Algorithm (2, 3).** Tile Q, K, V through shared memory. Online softmax keeps a running max and
   sum per row, so the full row is never needed. Store only the log-sum-exp per row; backward
   recomputes P tile by tile. dK, dV stay on chip; dQ is shared across blocks, so it needs atomicAdd.
3. **Optimizations (5).** One technique per version, applied to both kernels:
   - v2: 4 warps per block (occupancy 3–9% → 11–22%).
   - v3: coalesced tile loads (32 → 5 sectors per load request).
   - v4: sum dQ inside the warp with shuffles before the atomicAdd.
4. **The interesting part (6, 7).** The same change had opposite effects. Coalescing made the
   forward 2.7x faster and did nothing for the backward. Nsight showed why: the backward was not
   load-bound but atomic-bound. All 32 lanes of a warp were adding into the same dQ address,
   3.2 G atomic sectors in L2. After v4 that is 12.7 M, the issue rate goes from 1.6% to 35%, and the
   backward is 6x faster (62 → 10 ms at L=4096).
5. **Results (8).** Kernel vs MiniTorch: about 3,300x faster than unfused at L=4096. In real
   training the gain is smaller (+6% at L=40, +41% at L=512) because attention is only part of the
   step, but it grows with sequence length.
6. **Takeaway (9).** Profile before tuning: the bottleneck decides which optimization matters.

## Likely questions

**Isn't 1,000x unfair? HW4 fused and unfused attention are MiniTorch, not PyTorch.**
Yes, and we say so. Most of that gap is one fused kernel vs many MiniTorch ops that each copy data
between host and GPU. The part that is our kernel work is v1 → v4: about 5x on fwd + bwd.

**How far are you from the official FlashAttention-2?**
We did not benchmark against it. Our backward is 6–7x slower than our forward; FA2 reports about
2.5–3x. The gap is one row per thread, FP32 without tensor cores, and no register tiling.

**Why is the backward the hard part?**
The backward is parallel over K/V tiles, and every K/V tile contributes to every later query row's
dQ, so different blocks must add into the same dQ rows. That needs atomics (FA2 does the same).
Our mistake in v1–v3 was that the 32 lanes of a warp also each added separately into the same
address. v4 reduces inside the warp first.

**Why does the forward not need atomics?**
Each block owns one tile of query rows and writes its own output rows. In v2 the 4 warps split the
K/V tiles, but they merge their partial (max, sum, O) in shared memory, not global memory.

**Why 254x fewer atomic sectors, not 32x?**
Per query row, v3 does 32 lanes × 32 columns = 1,024 single-address atomics, each one sector. v4
does one instruction whose 32 lanes write 32 consecutive floats, 128 B = 4 sectors. 1,024 / 4 = 256.

**Does it save memory in training?**
Not measurably on the GPU. MiniTorch keeps tensors on the host, so HW4's L×L scores never stay on
the GPU anyway, and nvidia-smi actually shows flash using more GPU memory (it keeps q/k/v/out/lse on
the GPU until backward). The 52x memory claim is from the attention benchmark, where both are
measured the same way.

**Why is the training speedup so much smaller than the kernel speedup?**
Amdahl: attention is a small part of a MiniTorch training step at L=40 (+6%). At L=512 attention is
a bigger share, so +41%.

**Why does HW4 fused stop at L=1024?**
Its softmax kernel keeps one whole row on chip and throws above 1024. Ours tiles the row, so length
is limited only by memory, which is linear.

**Is it correct?**
89 tests: kernel vs a NumPy reference for output and all gradients, and MiniTorch MHA with flash vs
unfused MHA. dQ uses atomics, so the summation order is not deterministic; tests use tolerances.

**Why D=32, 4 warps?**
D = n_embd / n_head = 256 / 8 in the HW4 model. 4 warps = 128 threads per block; we did not sweep the
warp count. Occupancy is capped by shared memory in the forward (4 blocks per SM, 25%) and by
registers in the backward (226 per thread, 2 blocks per SM, 12.5%).

**v4 forward at L=4096 is 1.60 ms but v3 is 1.26 ms. Did v4 slow the forward?**
No. v4 does not touch the forward kernel; ncu times it at 1.23 vs 1.27 ms with the same instruction
count. The benchmark times forward right after backward, and after the busier v4 backward that
forward reads slower. A measurement artifact, noted in the README.

**What would you do next?**
Several query rows per thread (register tiling) to cut shared-memory traffic; TF32 tensor cores; better
load balance for the causal mask (later query tiles do more work); in-kernel dropout.
