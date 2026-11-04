"""Compare complete attention forward calls on fixed Q, K and V inputs."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import pycuda.autoprimaryctx as primary

# let PyCUDA and PyTorch use the same CUDA context
sys.modules["pycuda.autoinit"] = primary

import minitorch
from minitorch.cuda_kernel_ops import CudaKernelOps


def attention(q, k, v, mask, pad_mask, use_fused):
    # follow the HW4 MHA attention steps, leaving out dropout and head merging
    # QK^T / sqrt(d)
    scores = (q @ k.permute(0, 1, 3, 2)) / (q.shape[-1] ** 0.5)

    if mask is not None:
        scores = scores + mask

    # both paths still compute the full score matrix
    if use_fused:
        weights = scores.attn_softmax(pad_mask)
    else:
        weights = minitorch.nn.softmax(scores, dim=3)

    return weights @ v


def reference_attention(q, k, v, mask):
    # use float64 here to make the reference more accurate
    q = q.astype(np.float64)
    k = k.astype(np.float64)
    v = v.astype(np.float64)

    scores = (q @ k.swapaxes(-1, -2)) / (q.shape[-1] ** 0.5)
    if mask is not None:
        scores = scores + mask

    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    weights = weights / weights.sum(axis=-1, keepdims=True)
    return weights @ v


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq-lens", type=int, nargs="+", default=[40, 128, 512])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--no-causal", action="store_true")
    report_dir = Path(__file__).resolve().parents[2] / "reports"
    parser.add_argument(
        "--output", type=Path, default=report_dir / "attention_baseline.json"
    )
    args = parser.parse_args()

    if min(args.batch_size, args.heads, args.dim, args.repeat) < 1 or args.warmup < 0:
        parser.error("sizes and repeat must be positive, warmup cannot be negative")
    if any(length < 1 or length > 1024 for length in args.seq_lens):
        parser.error("the current fused softmax supports lengths from 1 to 1024")

    backend = minitorch.TensorBackend(CudaKernelOps)
    results = []

    print("Complete attention forward, FP32, dropout off, gradients off")
    print("Timing includes backend allocations and CPU/GPU copies")
    print("HW4 fused softmax is not FlashAttention")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    for seq_len in args.seq_lens:
        # each length gets the same inputs even when run on its own
        rng = np.random.default_rng(args.seed + seq_len)
        shape = (args.batch_size, args.heads, seq_len, args.dim)
        q_np = rng.standard_normal(shape).astype(np.float32)
        k_np = rng.standard_normal(shape).astype(np.float32)
        v_np = rng.standard_normal(shape).astype(np.float32)

        mask_np = None
        mask = None
        if not args.no_causal:
            # hide future keys, keeping the diagonal visible
            mask_np = np.ones((seq_len, seq_len), dtype=np.float32)
            mask_np = np.triu(mask_np, 1) * -1e8
            mask_shape = (args.batch_size, args.heads, seq_len, seq_len)
            mask_np = np.broadcast_to(mask_np, mask_shape).copy()
            mask = minitorch.tensor_from_numpy(mask_np, backend=backend)

        q = minitorch.tensor_from_numpy(q_np, backend=backend)
        k = minitorch.tensor_from_numpy(k_np, backend=backend)
        v = minitorch.tensor_from_numpy(v_np, backend=backend)
        pad_mask = minitorch.zeros((args.batch_size, 1, 1, seq_len), backend=backend)
        reference = reference_attention(q_np, k_np, v_np, mask_np)

        variants = [("unfused", False), ("hw4_fused_softmax", True)]
        errors = {}
        samples = {name: [] for name, _ in variants}

        # check both paths before measuring them
        for name, use_fused in variants:
            out = attention(q, k, v, mask, pad_mask, use_fused)
            actual = out.to_numpy()
            np.testing.assert_allclose(
                actual, reference, rtol=1e-4, atol=1e-5,
                err_msg=f"{name}, T={seq_len}",
            )

            diff = actual - reference
            relative_error = np.linalg.norm(diff) / np.linalg.norm(reference)
            errors[name] = {
                "max_abs_error": float(np.max(np.abs(diff))),
                "relative_l2_error": float(relative_error),
            }

        for _ in range(args.warmup):
            for _, use_fused in variants:
                out = attention(q, k, v, mask, pad_mask, use_fused)
        torch.cuda.synchronize()

        # alternate which path runs first to reduce order bias
        for repeat in range(args.repeat):
            order = variants if repeat % 2 == 0 else variants[::-1]
            for name, use_fused in order:
                torch.cuda.synchronize()
                start = time.perf_counter()
                out = attention(q, k, v, mask, pad_mask, use_fused)
                torch.cuda.synchronize()
                elapsed_ms = (time.perf_counter() - start) * 1000

                samples[name].append(elapsed_ms)

        medians = {name: float(np.median(times)) for name, times in samples.items()}
        speedup = medians["unfused"] / medians["hw4_fused_softmax"]
        results.append({
            "seq_len": seq_len,
            "correctness": errors,
            "samples_ms": samples,
            "median_ms": medians,
            "speedup_ratio_of_medians": speedup,
        })

        print(
            f"T={seq_len}: correctness passed | "
            f"unfused={medians['unfused']:.3f} ms | "
            f"HW4 fused={medians['hw4_fused_softmax']:.3f} ms | "
            f"speedup={speedup:.2f}x",
            flush=True,
        )

    report = {
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "numpy_version": np.__version__,
        "dtype": "float32",
        "batch_size": args.batch_size,
        "heads": args.heads,
        "dim": args.dim,
        "seed": args.seed,
        "causal": not args.no_causal,
        "dropout": 0,
        "requires_grad": False,
        "warmup": args.warmup,
        "repeat": args.repeat,
        "rtol": 1e-4,
        "atol": 1e-5,
        "timing_scope": "attention forward wall time including backend allocations and copies",
        "excluded": "input and mask creation, reference checks, projections, head merge, backward",
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
