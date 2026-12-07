"""CUDA FlashAttention vs. the NumPy reference in references/flash_attention_numpy.

Needs a GPU and the compiled minitorch/cuda_kernels/flash_attention.so.
Run from llmsys_hw4/:
    python -m pytest tests/test_flash_attention.py -v -k forward    # forward only
    python -m pytest tests/test_flash_attention.py -v               # everything
"""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA not available", allow_module_level=True)

REF_DIR = Path(__file__).resolve().parents[2] / "references" / "flash_attention_numpy"
sys.path.insert(0, str(REF_DIR))
from attention import dense_backward, dense_forward  # noqa: E402

from project.flash_attention import FlashAttention  # noqa: E402

# T values cover: T=1, below/at/above one tile (31/32/33), the project's T=40,
# several tiles with a partial last one (129), and a larger multiple (256).
SEQ_LENS = [1, 31, 32, 33, 40, 129, 256]
DIMS = [16, 32, 64]
RTOL, ATOL = 1e-4, 1e-5          # forward, same as the resident benchmark
BWD_RTOL, BWD_ATOL = 1e-3, 1e-4  # backward: atomics + longer FP32 reductions


def make_inputs(B, H, T, D, seed):
    rng = np.random.default_rng(seed)
    return [rng.standard_normal((B, H, T, D)).astype(np.float32) for _ in range(4)]


def run_flash(q, k, v, causal):
    attn = FlashAttention(q.shape, causal=causal)
    attn.upload(*(torch.from_numpy(x) for x in (q, k, v)))
    out, lse = attn.forward()
    torch.cuda.synchronize()
    return attn, out.cpu().numpy(), lse.cpu().numpy()


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("D", DIMS)
@pytest.mark.parametrize("T", SEQ_LENS)
def test_forward(T, D, causal):
    B, H = 2, 3
    q, k, v, _ = make_inputs(B, H, T, D, seed=T * 100 + D)
    # float64 oracle
    ref_o, ref_l = dense_forward(*(x.astype(np.float64) for x in (q, k, v)), causal=causal)

    _, out, lse = run_flash(q, k, v, causal)
    np.testing.assert_allclose(out, ref_o, rtol=RTOL, atol=ATOL, err_msg="out")
    np.testing.assert_allclose(lse, ref_l, rtol=RTOL, atol=ATOL, err_msg="lse")


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("D", DIMS)
@pytest.mark.parametrize("T", SEQ_LENS)
def test_backward(T, D, causal):
    B, H = 2, 3
    q, k, v, do = make_inputs(B, H, T, D, seed=T * 100 + D + 7)
    q64, k64, v64, do64 = (x.astype(np.float64) for x in (q, k, v, do))
    ref_o, ref_l = dense_forward(q64, k64, v64, causal=causal)
    ref_grads = dense_backward(q64, k64, v64, ref_o, do64, ref_l, causal=causal)

    attn, _, _ = run_flash(q, k, v, causal)
    grads = attn.backward(torch.from_numpy(do))
    torch.cuda.synchronize()
    for name, got, want in zip(("dq", "dk", "dv"), grads, ref_grads):
        np.testing.assert_allclose(
            got.cpu().numpy(), want, rtol=BWD_RTOL, atol=BWD_ATOL, err_msg=name
        )


def test_backward_is_repeatable():
    """dq must be re-zeroed on every call (atomics accumulate otherwise)."""
    q, k, v, do = make_inputs(1, 2, 40, 32, seed=0)
    attn, _, _ = run_flash(q, k, v, causal=True)
    first = attn.backward(torch.from_numpy(do))[0].clone()
    second = attn.backward()[0]
    torch.cuda.synchronize()
    np.testing.assert_allclose(second.cpu().numpy(), first.cpu().numpy(), rtol=1e-5, atol=1e-6)
