// reuse the existing HW4 kernels, calling them with GPU pointers
#include "softmax_kernel.cu"
#include "combine.cu"

__global__ void scale_and_mask(float *scores, int count, int length,
                              float scale, bool causal) {
  int pos = blockIdx.x * blockDim.x + threadIdx.x;
  if (pos >= count) {
    return;
  }

  // scores are stored as [batch, head, query, key]
  int row = (pos / length) % length;
  int col = pos % length;

  scores[pos] *= scale;
  if (causal && col > row) {
    scores[pos] += -1e8f;
  }
}

extern "C" int resident_matmul(float *out, const int *out_shape,
                              const int *out_strides, float *a,
                              const int *a_shape, const int *a_strides,
                              float *b, const int *b_shape, const int *b_strides,
                              int batches, int rows, int cols,
                              cudaStream_t stream) {
  // use the same block and grid layout as the wrapper in combine.cu
  dim3 block(TILE, TILE);
  dim3 grid((rows + TILE - 1) / TILE, (cols + TILE - 1) / TILE, batches);

  MatrixMultiplyKernel<<<grid, block, 0, stream>>>(
      out, out_shape, out_strides, a, a_shape, a_strides, b, b_shape, b_strides);
  return cudaGetLastError();
}

extern "C" int resident_softmax(float *scores, const float *pad_mask,
                               int batch, int heads, int length, int dim,
                               bool causal, cudaStream_t stream) {
  if (length < 1 || length > 1024) {
    return cudaErrorInvalidValue;
  }

  // scale the scores and hide future keys before softmax
  int count = batch * heads * length * length;
  scale_and_mask<<<(count + 255) / 256, 256, 0, stream>>>(
      scores, count, length, 1.f / sqrtf(float(dim)), causal);

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    return err;
  }

  // keep the kernel choices and launch sizes from launch_attn_softmax
  // the causal mask is already applied above, so mask_future stays false
  using namespace lightseq::cuda;
  dim3 grid(1, batch, heads);
  if (length <= 32) {
    ker_attn_softmax_lt32<float, 32, 1><<<grid, 32, 0, stream>>>(
        scores, pad_mask, length, length, false);
  } else if (length <= 64) {
    ker_attn_softmax_lt32<float, 32, 2><<<grid, 32, 0, stream>>>(
        scores, pad_mask, length, length, false);
  } else if (length <= 128) {
    grid.x = 16;
    ker_attn_softmax<float, 64, 2><<<grid, 64, 0, stream>>>(
        scores, pad_mask, length, length, false);
  } else if (length <= 256) {
    grid.x = 32;
    ker_attn_softmax<float, 128, 2><<<grid, 128, 0, stream>>>(
        scores, pad_mask, length, length, false);
  } else if (length <= 512) {
    grid.x = 64;
    ker_attn_softmax<float, 256, 2><<<grid, 256, 0, stream>>>(
        scores, pad_mask, length, length, false);
  } else {
    grid.x = 128;
    ker_attn_softmax<float, 512, 2><<<grid, 512, 0, stream>>>(
        scores, pad_mask, length, length, false);
  }
  return cudaGetLastError();
}
