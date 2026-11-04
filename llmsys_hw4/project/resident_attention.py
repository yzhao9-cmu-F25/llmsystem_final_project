"""Forward-only attention with reusable GPU buffers and the project CUDA kernels."""

import ctypes
from pathlib import Path

import torch


class ResidentAttention:
    def __init__(self, shape, causal=True):
        self.batch, self.heads, self.length, self.dim = shape
        if not 1 <= self.length <= 1024:
            raise ValueError("sequence length must be between 1 and 1024")
        self.causal = causal

        kernel_dir = Path(__file__).resolve().parents[1] / "minitorch/cuda_kernels"
        self.lib = ctypes.CDLL(str(kernel_dir / "attention_resident.so"))
        pointer = ctypes.c_void_p

        # matmul takes three tensors, each with its shape and strides
        self.lib.resident_matmul.argtypes = [pointer] * 9 + [ctypes.c_int] * 3 + [pointer]
        self.lib.resident_matmul.restype = ctypes.c_int

        self.lib.resident_softmax.argtypes = [
            pointer, pointer,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_bool, pointer,
        ]
        self.lib.resident_softmax.restype = ctypes.c_int

        # allocate once and reuse these buffers for every forward call
        self.q = torch.empty(shape, device="cuda", dtype=torch.float32)
        self.k = torch.empty_like(self.q)
        self.v = torch.empty_like(self.q)
        self.out = torch.empty_like(self.q)
        score_shape = (self.batch, self.heads, self.length, self.length)
        self.scores = torch.empty(score_shape, device="cuda", dtype=torch.float32)
        self.pad_mask = torch.zeros(
            (self.batch, self.length), device="cuda", dtype=torch.float32
        )

        # flatten batch and head for the existing matrix multiply kernel
        batches = self.batch * self.heads
        length, dim = self.length, self.dim
        self.q_shape = torch.tensor(
            [batches, length, dim], device="cuda", dtype=torch.int32
        )
        self.q_strides = torch.tensor(
            [length * dim, dim, 1], device="cuda", dtype=torch.int32
        )

        self.kt_shape = torch.tensor(
            [batches, dim, length], device="cuda", dtype=torch.int32
        )
        self.kt_strides = torch.tensor(
            [length * dim, 1, dim], device="cuda", dtype=torch.int32
        )

        self.score_shape = torch.tensor(
            [batches, length, length], device="cuda", dtype=torch.int32
        )
        self.score_strides = torch.tensor(
            [length * length, length, 1], device="cuda", dtype=torch.int32
        )

    def upload(self, q, k, v):
        self.q.copy_(q)
        self.k.copy_(k)
        self.v.copy_(v)

    def matmul(
        self, out, out_shape, out_strides,
        a, a_shape, a_strides, b, b_shape, b_strides,
        rows, cols, stream,
    ):
        err = self.lib.resident_matmul(
            out.data_ptr(), out_shape.data_ptr(), out_strides.data_ptr(),
            a.data_ptr(), a_shape.data_ptr(), a_strides.data_ptr(),
            b.data_ptr(), b_shape.data_ptr(), b_strides.data_ptr(),
            self.batch * self.heads, rows, cols, stream,
        )
        if err:
            raise RuntimeError(f"resident matmul CUDA error {err}")

    def forward(self):
        # the returned buffer is reused by the next forward call
        stream = torch.cuda.current_stream().cuda_stream

        # read K with transposed strides instead of making another copy
        self.matmul(
            self.scores, self.score_shape, self.score_strides,
            self.q, self.q_shape, self.q_strides,
            self.k, self.kt_shape, self.kt_strides,
            self.length, self.length, stream,
        )

        err = self.lib.resident_softmax(
            self.scores.data_ptr(), self.pad_mask.data_ptr(),
            self.batch, self.heads, self.length, self.dim, self.causal, stream,
        )
        if err:
            raise RuntimeError(f"resident softmax CUDA error {err}")

        # scores now contain the attention weights
        self.matmul(
            self.out, self.q_shape, self.q_strides,
            self.scores, self.score_shape, self.score_strides,
            self.v, self.q_shape, self.q_strides,
            self.length, self.dim, stream,
        )
        return self.out
