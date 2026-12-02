"""MiniTorch autograd wrapper around the CUDA FlashAttention kernels (causal only).

MiniTorch keeps tensors in host numpy memory, so every call copies q/k/v to the
GPU, runs the fused kernel, and copies the result back. Inside the kernel the
B*H*L*L score matrix never exists.

Each FlashAttention object owns one set of GPU buffers per shape and those
buffers are overwritten by the next call. A model has several attention layers
that run their forwards before any backward, so forward() clones what the
backward needs (q, k, v, out, lse: all O(L), no L*L) and backward() copies it
back into the buffers before launching the kernel.
"""

from .tensor_functions import Function, tensor_from_numpy

_kernels = {}


def _kernel(shape):
    if shape not in _kernels:
        # Lazy import: needs torch + the compiled flash_attention.so, which the
        # rest of MiniTorch does not.
        from project.flash_attention import FlashAttention

        _kernels[shape] = FlashAttention(shape, causal=True)
    return _kernels[shape]


def _to_gpu(tensor):
    import torch

    return torch.from_numpy(tensor.to_numpy())


class FlashAttentionFn(Function):
    @staticmethod
    def forward(ctx, q, k, v):
        shape = tuple(q.shape)
        fa = _kernel(shape)
        fa.upload(_to_gpu(q), _to_gpu(k), _to_gpu(v))
        out, lse = fa.forward()
        ctx.save_for_backward(shape, fa.q.clone(), fa.k.clone(), fa.v.clone(), out.clone(), lse.clone())
        return tensor_from_numpy(out.cpu().numpy(), backend=q.backend)

    @staticmethod
    def backward(ctx, grad_out):
        shape, q, k, v, out, lse = ctx.saved_values
        fa = _kernel(shape)
        for buffer, saved in ((fa.q, q), (fa.k, k), (fa.v, v), (fa.out, out), (fa.lse, lse)):
            buffer.copy_(saved)
        grads = fa.backward(_to_gpu(grad_out))
        return tuple(tensor_from_numpy(g.cpu().numpy(), backend=grad_out.backend) for g in grads)


def flash_attention(q, k, v):
    """Causal softmax(q k^T / sqrt(d)) v for q, k, v of shape (B, H, T, D)."""
    return FlashAttentionFn.apply(q, k, v)
