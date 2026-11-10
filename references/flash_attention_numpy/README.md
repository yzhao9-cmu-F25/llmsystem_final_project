# NumPy attention reference

Standalone learning skeletons for the project's FP32 causal attention forward
and backward. These files depend only on NumPy and do not import MiniTorch or
change the CUDA backend. Implementation bodies are intentionally left as TODOs.

Implement the functions in `attention.py` in this order:

1. `dense_forward`: establish a stable, full-matrix forward oracle.
2. `dense_backward`: establish the analytical gradient oracle.
3. `tiled_forward`: match the dense result using online softmax.
4. `tiled_backward`: match the dense gradients using tile-local recomputation.

## Interface

```python
from attention import dense_forward, dense_backward

# q, k, v: float32 arrays of shape [B, 8, T, 32]
o, lse = dense_forward(q, k, v, causal=True)
dq, dk, dv = dense_backward(q, k, v, o, do, lse, causal=True)
```

Run this example from this directory, or add this directory to Python's import
path. `do` is supplied by the caller and has the same shape as `o`.
`lse[b, h, i]` is the natural-log logsumexp over all allowed keys for query `i`.
The default score scale is `1 / sqrt(32)` for the project configuration.
Dropout is disabled in every function.

## Validation plan

- Start with small shapes and test both causal and noncausal attention.
- Compare tiled outputs, saved L, and all three gradients against dense results.
- Cover T=1, T=40, partial tiles, and unequal query/key tile sizes.
- Check the analytical dense backward against an independent autograd baseline
  and finite differences of the scalar objective `sum(o * do)`.
- Use FP64 finite differences first to isolate derivation errors; calibrate FP32
  tolerances separately rather than requiring bitwise equality.

The outer-K/V backward loop owns a complete dK/dV tile. Its updates to dQ are
sequential here; a parallel CUDA implementation must explicitly handle multiple
blocks contributing to the same dQ elements.
