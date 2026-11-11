"""FlashAttention forward/backward with reusable GPU buffers.

Mirrors project/resident_attention.py: torch owns the GPU memory, the CUDA
entry points in src/flash_attention.cu receive device pointers, and nothing is
allocated or copied inside a timed forward/backward call.
"""

import ctypes
from pathlib import Path

import torch

SUPPORTED_DIMS = (16, 32, 64)


class FlashAttention:
    def __init__(self, shape, causal=True):
        self.batch, self.heads, self.length, self.dim = shape
        if self.length < 1:
            raise ValueError("sequence length must be positive")
        if self.dim not in SUPPORTED_DIMS:
            raise ValueError(f"head dim must be one of {SUPPORTED_DIMS}")
        if self.batch * self.heads > 65535:
            raise ValueError("batch size times heads exceeds the kernel grid limit")
        self.causal = causal

        kernel_dir = Path(__file__).resolve().parents[1] / "minitorch/cuda_kernels"
        self.lib = ctypes.CDLL(str(kernel_dir / "flash_attention.so"))
        pointer = ctypes.c_void_p
        sizes = [ctypes.c_int] * 4

        # q, k, v, out, lse | batch, heads, length, dim | causal, stream
        self.lib.flash_attn_forward.argtypes = (
            [pointer] * 5 + sizes + [ctypes.c_bool, pointer]
        )
        self.lib.flash_attn_forward.restype = ctypes.c_int

        # q, k, v, out, dout, lse, delta, dq, dk, dv | sizes | causal, stream
        self.lib.flash_attn_backward.argtypes = (
            [pointer] * 10 + sizes + [ctypes.c_bool, pointer]
        )
        self.lib.flash_attn_backward.restype = ctypes.c_int

        # allocate once and reuse for every call
        def buf(*s):
            return torch.empty(s, device="cuda", dtype=torch.float32)

        self.q, self.k, self.v = buf(*shape), buf(*shape), buf(*shape)
        self.out = buf(*shape)
        self.lse = buf(self.batch, self.heads, self.length)
        self.dout = buf(*shape)
        self.dq, self.dk, self.dv = buf(*shape), buf(*shape), buf(*shape)
        self.delta = buf(self.batch, self.heads, self.length)

    def _sizes(self):
        return self.batch, self.heads, self.length, self.dim

    def upload(self, q, k, v):
        self.q.copy_(q)
        self.k.copy_(k)
        self.v.copy_(v)

    def forward(self):
        """
        Returns (out, lse). Both buffers are overwritten by the next call.
        """
        stream = torch.cuda.current_stream().cuda_stream
        err = self.lib.flash_attn_forward(
            self.q.data_ptr(), self.k.data_ptr(), self.v.data_ptr(),
            self.out.data_ptr(), self.lse.data_ptr(),
            *self._sizes(), self.causal, stream,
        )
        if err:
            raise RuntimeError(f"flash_attn_forward CUDA error {err}")
        return self.out, self.lse

    def backward(self, dout=None):
        """
        Uses out/lse from the last forward(). Returns (dq, dk, dv).
        Pass dout to upload it first, or fill self.dout yourself beforehand.
        """
        if dout is not None:
            self.dout.copy_(dout)
        stream = torch.cuda.current_stream().cuda_stream
        err = self.lib.flash_attn_backward(
            self.q.data_ptr(), self.k.data_ptr(), self.v.data_ptr(),
            self.out.data_ptr(), self.dout.data_ptr(), self.lse.data_ptr(),
            self.delta.data_ptr(),
            self.dq.data_ptr(), self.dk.data_ptr(), self.dv.data_ptr(),
            *self._sizes(), self.causal, stream,
        )
        if err:
            raise RuntimeError(f"flash_attn_backward CUDA error {err}")
        return self.dq, self.dk, self.dv
