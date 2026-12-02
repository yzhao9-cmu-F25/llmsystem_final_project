"""MiniTorch MultiHeadAttention: FlashAttention path vs. the original unfused path.

Same weights, attention dropout off, so both paths must give the same output and
the same gradients for the input and every parameter.
Needs a GPU and the compiled minitorch/cuda_kernels/flash_attention.so.
Run from llmsys_hw4/:
    python -m pytest tests/test_flash_mha.py -v
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

import minitorch  # noqa: E402
from minitorch.cuda_kernel_ops import CudaKernelOps  # noqa: E402

backend = minitorch.TensorBackend(CudaKernelOps)


def run(mha, x_np, g_np, flash):
    mha.use_flash_attention = flash
    for p in mha.parameters():
        p.value.grad = None
    x = minitorch.tensor_from_numpy(x_np.copy(), backend=backend, requires_grad=True)
    out = mha(x)
    out.backward(minitorch.tensor_from_numpy(g_np.copy(), backend=backend))
    grads = {name: p.value.grad.to_numpy().copy() for name, p in mha.named_parameters()}
    return out.to_numpy().copy(), x.grad.to_numpy().copy(), grads


@pytest.mark.parametrize("batch,length", [(2, 40), (1, 33), (2, 100)])
def test_flash_mha_matches_unfused(batch, length):
    rng = np.random.default_rng(0)
    n_embd, n_head = 256, 8
    mha = minitorch.MultiHeadAttention(n_embd, n_head, causal=True, p_dropout=0.1,
                                       backend=backend, attn_dropout=False)
    x_np = rng.standard_normal((batch, length, n_embd)).astype(np.float32)
    g_np = rng.standard_normal((batch, length, n_embd)).astype(np.float32)

    ref_out, ref_dx, ref_grads = run(mha, x_np, g_np, flash=False)
    out, dx, grads = run(mha, x_np, g_np, flash=True)

    np.testing.assert_allclose(out, ref_out, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(dx, ref_dx, rtol=1e-3, atol=1e-4)
    for name, ref in ref_grads.items():
        np.testing.assert_allclose(grads[name], ref, rtol=1e-3, atol=1e-4, err_msg=name)


def test_flash_requires_causal():
    with pytest.raises(ValueError):
        minitorch.MultiHeadAttention(256, 8, causal=False, backend=backend, use_flash_attention=True)
