// FlashAttention-2 style forward and backward, FP32, GPU-resident.
//
// Same calling convention as attention_resident.cu: every pointer is a DEVICE
// pointer (torch tensor .data_ptr()), nothing is allocated or copied here, and
// each extern "C" entry point returns cudaGetLastError() as an int.
//
// Layout (all contiguous, row-major):
//   q, k, v, out, dout, dq, dk, dv : [B, H, T, D]
//   lse, delta                     : [B, H, T]
// One (b, h) pair is one "bh" index; its rows start at bh * T * D.
//
// NumPy reference for every kernel: references/flash_attention_numpy/attention.py
//   forward  kernel  <->  attention_query_tile   (one block = one Q tile)
//   backward kernel  <->  attention_kv_tile_backward (one block = one K/V tile)

#include <cuda_runtime.h>
#include <math.h>
#include <cmath>

namespace flash {

// Tile sizes and thread ownership:
//   forward : lane r of every warp owns query row q_start + r; warps split the K/V tiles.
//   backward: each warp covers BLOCK_K keys; warps split the query rows.
// If you change the thread mapping inside a kernel, update the launch config
// in launch_forward / launch_backward to match.
// Note: We assume that BLOCK_Q is always equal to BLOCK_K
constexpr int BLOCK_Q = 32;
constexpr int BLOCK_K = 32;
// The K/V tile load assigns one key row per thread, so the sizes must match.
static_assert(BLOCK_Q == BLOCK_K, "tile load assumes BLOCK_Q == BLOCK_K");

// Process ONE K/V tile for ONE query row (the calling thread's row).
// Mirrors attention_query_tile's loop body (NumPy L108-121) for a single row.
//
//   q_r          : this thread's query row, in registers
//   K_blk, V_blk : the current K/V tile in shared memory
//   start        : global index of K_blk[0]
//   row          : global index of this thread's query row
//   m, l, u      : running online-softmax state, updated in place
//
// __forceinline__ matters: if this were a real call, the compiler would have
// to pass u[] by address and could spill it to (slow) local memory.
template <int D>
__device__ __forceinline__ void online_softmax_tile(
    const float (&q_r)[D], const float (&K_blk)[BLOCK_K][D],
    const float (&V_blk)[BLOCK_K][D], int start, int row, int T, float scale,
    bool causal, float& m, float& l, float (&u)[D]) {
    //  (a) scores + mask -> float s[BLOCK_K]
    int q_pos = row;
    float s[BLOCK_K] = {0};
    for (int i = 0; i < BLOCK_K; i++) {
        int k_pos = start + i;
        float dot = 0.f;
        for (int j = 0; j < D; j++) {
            dot += q_r[j] * K_blk[i][j];
        }
        bool masked = k_pos >= T || (causal && k_pos > q_pos);
        // key kc = start + c is masked (-INFINITY) if kc >= T
        // or (causal && kc > row); otherwise s[c] = scale * dot(q_r, K_blk[c])
        s[i] = masked ? -INFINITY : dot * scale;
    }
    //  (b) online softmax update
    //        m_blk = max(s);  m_new = fmaxf(m, m_blk);  alpha = expf(m - m_new)
    float m_blk = -INFINITY;
    for (int i = 0; i < BLOCK_K; i++) {
        m_blk = fmaxf(m_blk, s[i]);
    }
    float m_new = fmaxf(m, m_blk);
    // Every key so far is masked: nothing to add. Without this, alpha = expf(-inf - -inf)
    // is NaN. Tiles in key order never hit it (key 0 is always visible), but a warp that
    // starts on a later tile (split-K forward) can see a fully masked tile first.
    if (m_new == -INFINITY)
        return;
    float alpha = expf(m - m_new);
    l = alpha * l;
    for (int d = 0; d < D; d++)
        u[d] *= alpha;
    for (int i = 0; i < BLOCK_K; i++) {
        float p = expf(s[i] - m_new);
        l += p;
        for (int d = 0; d < D; d++)
            u[d] += p * V_blk[i][d];
    }

    m = m_new;
}

// Sum x over the 32 lanes of a warp; every lane gets the total.
// Every lane of the warp must call this (it uses the full-warp mask).
__device__ __forceinline__ float warp_sum(float x) {
    // 5 rounds of __shfl_xor_sync with offset 16, 8, 4, 2, 1
    for (int offset = 16; offset > 0; offset /= 2) {
        x += __shfl_xor_sync(0xffffffff, x, offset);
    }
    return x;
}

// Forward
// grid  = (ceil(T / BLOCK_Q), B * H)
// block = (Warps * BLOCK_Q)
//   blockIdx.x -> query tile, q_start = blockIdx.x * BLOCK_Q
//   blockIdx.y -> bh
//   lane       -> query row q_start + lane (every warp holds the same 32 rows)
//   warp       -> K/V tiles warp, warp + Warps, ... (split-K inside the block)
//
// Each warp runs the online softmax over its own tiles, so it ends with a partial
// state (m_w, l_w, u_w) per row. The partial states are merged with the same
// rescaling rule that joins consecutive tiles:
//   m = max_w m_w,  l = sum_w l_w * e^(m_w - m),  u = sum_w u_w * e^(m_w - m)
//
// Writes out[bh, i, :] = softmax(scale * q_i K^T [+ causal mask]) V
//        lse[bh, i]    = m_i + log(l_i)        (natural log, like the NumPy L)
//
// Must handle: T not a multiple of BLOCK_Q / BLOCK_K (partial last tiles),
// causal and non-causal, T = 1.
template <int D, int Warps>
__global__ void flash_attn_fwd_kernel(const float* __restrict__ q,
                                      const float* __restrict__ k,
                                      const float* __restrict__ v,
                                      float* __restrict__ out,
                                      float* __restrict__ lse, int T,
                                      float scale, bool causal) {
    const int bh = blockIdx.y;
    const int q_start = blockIdx.x * BLOCK_Q;
    const int lane = threadIdx.x % BLOCK_Q;
    const int warp = threadIdx.x / BLOCK_Q;
    const int row = q_start + lane;
    const size_t base = static_cast<size_t>(bh) * T * D;

    //  1. load this thread's q row (and init m = -inf, l = 0, u[D] = 0)
    const bool valid = row < T;
    float q_r[D];
    if (valid) {
        for (int d = 0; d < D; d++)
            q_r[d] = q[base + static_cast<size_t>(row) * D + d];
    }
    float m = -INFINITY;
    float l = 0;
    float u[D] = {0};

    // One K/V tile per warp. Only the owning warp reads its tile, so __syncwarp is
    // enough and warps can run different numbers of tiles.
    __shared__ float K_blk[Warps][BLOCK_K][D];
    __shared__ float V_blk[Warps][BLOCK_K][D];
    //  2. for each of this warp's K/V tiles (stop early when causal):
    const int k_end = causal ? min(T, q_start + BLOCK_Q) : T;
    for (int start = warp * BLOCK_K; start < k_end; start += Warps * BLOCK_K) {
        // v5-fwd-contig: the K/V tile is one contiguous chunk of BLOCK_K * D floats;
        // neighbouring lanes read neighbouring addresses (coalesced).
        const size_t tile = base + static_cast<size_t>(start) * D;
        for (int elem = lane; elem < BLOCK_K * D; elem += BLOCK_Q) {
            const bool in_range = start + elem / D < T;
            K_blk[warp][elem / D][elem % D] = in_range ? k[tile + elem] : 0.f;
            V_blk[warp][elem / D][elem % D] = in_range ? v[tile + elem] : 0.f;
        }
        __syncwarp();
        if (valid) {
            online_softmax_tile<D>(q_r, K_blk[warp], V_blk[warp], start, row, T,
                                   scale, causal, m, l, u);
        }
        // the next tile overwrites this warp's shared memory
        __syncwarp();
    }

    //  3. write out = u / l and lse = m + logf(l)
    if constexpr (Warps == 1) {
        if (valid) {
            for (int d = 0; d < D; d++)
                out[base + static_cast<size_t>(row) * D + d] = u[d] / l;
            lse[static_cast<size_t>(bh) * T + row] = m + logf(l);
        }
    } else {
        __shared__ float m_part[Warps][BLOCK_Q];
        __shared__ float l_part[Warps][BLOCK_Q];
        // K_blk has the shape [Warps][BLOCK_Q][D] the partial u needs; reuse it once
        // every warp has finished reading its last tile.
        float(*u_part)[BLOCK_Q][D] = K_blk;
        __syncthreads();
        m_part[warp][lane] = m;
        l_part[warp][lane] = l;
        for (int d = 0; d < D; d++)
            u_part[warp][lane][d] = u[d];
        __syncthreads();

        // A warp with no visible keys for a row has m_w = -inf, so its weight
        // e^(m_w - m) is 0. Warp 0 always sees key 0, so m is finite for valid rows.
        const int rows = min(BLOCK_Q, T - q_start);
        for (int elem = threadIdx.x; elem < rows * D; elem += blockDim.x) {
            const int r = elem / D;
            const int d = elem % D;
            float m_all = -INFINITY;
#pragma unroll
            for (int w = 0; w < Warps; w++)
                m_all = fmaxf(m_all, m_part[w][r]);
            float l_all = 0.f;
            float u_all = 0.f;
#pragma unroll
            for (int w = 0; w < Warps; w++) {
                const float c = expf(m_part[w][r] - m_all);
                l_all += c * l_part[w][r];
                u_all += c * u_part[w][r][d];
            }
            out[base + static_cast<size_t>(q_start + r) * D + d] =
                u_all / l_all;
            if (d == 0)
                lse[static_cast<size_t>(bh) * T + q_start + r] =
                    m_all + logf(l_all);
        }
    }
}

// Backward, step 1: delta = rowsum(dout * out)
// grid  = (ceil(B * H * T / 256))
// block = (256)
//   one thread per row r in [0, B*H*T): delta[r] = sum_d dout[r, d] * out[r, d]
template <int D>
__global__ void flash_attn_bwd_delta_kernel(const float* __restrict__ out,
                                            const float* __restrict__ dout,
                                            float* __restrict__ delta,
                                            int rows) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows)
        return;

    const size_t off = (size_t)r * D;
    float sum = 0.f;
#pragma unroll
    for (int d = 0; d < D; ++d) {
        sum += dout[off + d] * out[off + d];
    }
    delta[r] = sum;
}

// Backward, step 2: dQ, dK, dV
// grid  = (ceil(T / BLOCK_K), B * H)
// block = (Warps * BLOCK_K)
//   blockIdx.x -> K/V tile, k_start = blockIdx.x * BLOCK_K
//   blockIdx.y -> bh
//
// dk, dv : each block owns its K/V rows exclusively -> plain stores.
// dq     : many K/V blocks add into the same rows -> must use atomicAdd.
//          The launcher zeroes dq before this kernel runs.
template <int D, int Warps>
__global__ void flash_attn_bwd_kernel(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ dout,
    const float* __restrict__ lse, const float* __restrict__ delta,
    float* __restrict__ dq, float* __restrict__ dk, float* __restrict__ dv,
    int T, float scale, bool causal) {
    const int bh = blockIdx.y;
    const int k_start = blockIdx.x * BLOCK_K;
    const int lane = threadIdx.x % BLOCK_K;
    const int warp = threadIdx.x / BLOCK_K;
    const int k_row = k_start + lane;
    const bool valid_key = k_row < T;
    const size_t row_base = static_cast<size_t>(bh) * T;
    const size_t k_offset = (row_base + k_row) * D;

    float k_r[D] = {0}, v_r[D] = {0};
    float dk_acc[D] = {0};
    float dv_acc[D] = {0};
    if (valid_key) {
#pragma unroll
        for (int d = 0; d < D; ++d) {
            k_r[d] = k[k_offset + d];
            v_r[d] = v[k_offset + d];
        }
    }

    __shared__ float Q_blk[BLOCK_Q][D];
    __shared__ float dO_blk[BLOCK_Q][D];
    __shared__ float lse_blk[BLOCK_Q];
    __shared__ float delta_blk[BLOCK_Q];

    // Earlier query tiles are fully masked for this K/V tile in causal mode.
    for (int q_start = causal ? k_start : 0; q_start < T; q_start += BLOCK_Q) {
        const int q_count = min(BLOCK_Q, T - q_start);
        // v3-contig: the Q / dO tile is one contiguous chunk of q_count * D floats, so
        // all threads stride through it together: neighbouring threads read neighbouring
        // addresses (coalesced), and every warp helps instead of only warp 0.
        const size_t tile_row = row_base + q_start;
        if (threadIdx.x < q_count) {
            lse_blk[threadIdx.x] = lse[tile_row + threadIdx.x];
            delta_blk[threadIdx.x] = delta[tile_row + threadIdx.x];
        }
        for (int elem = threadIdx.x; elem < q_count * D; elem += blockDim.x) {
            const size_t pos = tile_row * D + elem;
            Q_blk[elem / D][elem % D] = q[pos];
            dO_blk[elem / D][elem % D] = dout[pos];
        }

        __syncthreads();

        for (int i = warp; i < q_count; i += Warps) {
            const int q_row = q_start + i;
            const bool active = valid_key && !(causal && k_row > q_row);

            float score = 0.f;
            float dp = 0.f;
#pragma unroll
            for (int d = 0; d < D; ++d) {
                score += Q_blk[i][d] * k_r[d];
                dp += dO_blk[i][d] * v_r[d];
            }

            float p = expf(scale * score - lse_blk[i]);
            float scaled_ds = scale * p * (dp - delta_blk[i]);

            if (!active) {
                p = 0.f;
                scaled_ds = 0.f;
            }

            const size_t q_offset = (row_base + q_row) * D;
            float dq_mine[(D + 31) / 32] = {0};
#pragma unroll
            for (int d = 0; d < D; ++d) {
                dv_acc[d] += p * dO_blk[i][d];
                dk_acc[d] += scaled_ds * Q_blk[i][d];
                const float s = warp_sum(scaled_ds * k_r[d]);
                if ((d & 31) == lane)
                    dq_mine[d / 32] = s;
            }
#pragma unroll
            for (int c = 0; c < (D + 31) / 32; ++c) {
                const int d = c * 32 + lane;
                if (d < D)
                    atomicAdd(&dq[q_offset + d], dq_mine[c]);
            }
        }

        // All readers must finish before the next tile overwrites shared memory.
        __syncthreads();
    }

    if constexpr (Warps == 1) {
        if (valid_key) {
#pragma unroll
            for (int d = 0; d < D; ++d) {
                dk[k_offset + d] = dk_acc[d];
                dv[k_offset + d] = dv_acc[d];
            }
        }
    } else {
        __shared__ float partial[Warps][BLOCK_K][D];
        // Reuse the same scratch space for the two gradient reductions.
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
#pragma unroll
            for (int d = 0; d < D; ++d)
                partial[warp][lane][d] = pass == 0 ? dk_acc[d] : dv_acc[d];
            __syncthreads();

            float* grad = pass == 0 ? dk : dv;
            const int keys = min(BLOCK_K, T - k_start);
            for (int elem = threadIdx.x; elem < keys * D; elem += blockDim.x) {
                float sum = 0.f;
#pragma unroll
                for (int w = 0; w < Warps; ++w)
                    sum += partial[w][elem / D][elem % D];
                grad[(row_base + k_start) * D + elem] = sum;
            }
            if (pass == 0)
                __syncthreads();
        }
    }
}

// Launch helpers (templated on head dim so per-thread arrays fit registers)
template <int D>
static void launch_forward(const float* q, const float* k, const float* v,
                           float* out, float* lse, int BH, int T, float scale,
                           bool causal, cudaStream_t stream) {
    dim3 grid((T + BLOCK_Q - 1) / BLOCK_Q, BH);
    constexpr int warps = D == 32 ? 4 : 1;
    flash_attn_fwd_kernel<D, warps><<<grid, warps * BLOCK_Q, 0, stream>>>(
        q, k, v, out, lse, T, scale, causal);
}

template <int D>
static void launch_backward(const float* q, const float* k, const float* v,
                            const float* out, const float* dout,
                            const float* lse, float* delta, float* dq,
                            float* dk, float* dv, int BH, int T, float scale,
                            bool causal, cudaStream_t stream) {
    const int rows = BH * T;
    flash_attn_bwd_delta_kernel<D>
        <<<(rows + 255) / 256, 256, 0, stream>>>(out, dout, delta, rows);

    dim3 grid((T + BLOCK_K - 1) / BLOCK_K, BH);
    constexpr int warps = D == 32 ? 4 : 1;
    flash_attn_bwd_kernel<D, warps><<<grid, warps * BLOCK_K, 0, stream>>>(
        q, k, v, dout, lse, delta, dq, dk, dv, T, scale, causal);
}

static bool valid_shape(int batch, int heads, int length, int dim) {
    return batch >= 1 && heads >= 1 && length >= 1 && batch * heads <= 65535 &&
           (dim == 16 || dim == 32 || dim == 64);
}

}  // namespace flash

// C entry points (called from project/flash_attention.py via ctypes)
extern "C" int flash_attn_forward(const float* q, const float* k,
                                  const float* v, float* out, float* lse,
                                  int batch, int heads, int length, int dim,
                                  bool causal, cudaStream_t stream) {
    if (!flash::valid_shape(batch, heads, length, dim)) {
        return cudaErrorInvalidValue;
    }
    const int BH = batch * heads;
    const float scale = 1.f / sqrtf((float)dim);

    switch (dim) {
        case 16:
            flash::launch_forward<16>(q, k, v, out, lse, BH, length, scale,
                                      causal, stream);
            break;
        case 32:
            flash::launch_forward<32>(q, k, v, out, lse, BH, length, scale,
                                      causal, stream);
            break;
        case 64:
            flash::launch_forward<64>(q, k, v, out, lse, BH, length, scale,
                                      causal, stream);
            break;
    }
    return cudaGetLastError();
}

// delta is a caller-owned [B, H, T] workspace; dq is zeroed here.
extern "C" int flash_attn_backward(const float* q, const float* k,
                                   const float* v, const float* out,
                                   const float* dout, const float* lse,
                                   float* delta, float* dq, float* dk,
                                   float* dv, int batch, int heads, int length,
                                   int dim, bool causal, cudaStream_t stream) {
    if (!flash::valid_shape(batch, heads, length, dim)) {
        return cudaErrorInvalidValue;
    }
    const int BH = batch * heads;
    const float scale = 1.f / sqrtf((float)dim);

    cudaError_t err = cudaMemsetAsync(
        dq, 0, (size_t)BH * length * dim * sizeof(float), stream);
    if (err != cudaSuccess) {
        return err;
    }

    switch (dim) {
        case 16:
            flash::launch_backward<16>(q, k, v, out, dout, lse, delta, dq, dk,
                                       dv, BH, length, scale, causal, stream);
            break;
        case 32:
            flash::launch_backward<32>(q, k, v, out, dout, lse, delta, dq, dk,
                                       dv, BH, length, scale, causal, stream);
            break;
        case 64:
            flash::launch_backward<64>(q, k, v, out, dout, lse, delta, dq, dk,
                                       dv, BH, length, scale, causal, stream);
            break;
    }
    return cudaGetLastError();
}
