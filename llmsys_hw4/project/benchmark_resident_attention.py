"""Compare HW4 attention with a forward-only GPU-resident path."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

# reuse the baseline attention and NumPy reference
# import this first so PyCUDA uses the same context as PyTorch
from project.benchmark_attention import attention, reference_attention
from project.resident_attention import ResidentAttention

import minitorch
from minitorch.cuda_kernel_ops import CudaKernelOps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq-lens", type=int, nargs="+", default=[40, 128, 512])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--no-causal", action="store_true")
    report_dir = Path(__file__).resolve().parents[2] / "reports"
    parser.add_argument(
        "--output", type=Path, default=report_dir / "attention_resident.json"
    )
    args = parser.parse_args()

    if min(args.batch_size, args.heads, args.dim, args.repeat) < 1 or args.warmup < 0:
        parser.error("sizes and repeat must be positive, warmup cannot be negative")
    if any(length < 1 or length > 1024 for length in args.seq_lens):
        parser.error("sequence lengths must be between 1 and 1024")
    if args.batch_size * args.heads > 65535:
        parser.error("batch size times heads exceeds the kernel grid limit")

    backend = minitorch.TensorBackend(CudaKernelOps)
    names = ["hw4_fused", "resident", "resident_with_copies"]
    results = []
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("FP32 attention forward, dropout off, no backward or FlashAttention")
    print("Resident buffers are allocated before timing")

    for length in args.seq_lens:
        rng = np.random.default_rng(args.seed + length)
        shape = (args.batch_size, args.heads, length, args.dim)
        q_np = rng.standard_normal(shape).astype(np.float32)
        k_np = rng.standard_normal(shape).astype(np.float32)
        v_np = rng.standard_normal(shape).astype(np.float32)
        q_cpu = torch.from_numpy(q_np)
        k_cpu = torch.from_numpy(k_np)
        v_cpu = torch.from_numpy(v_np)

        mask_np = None
        mask = None
        if not args.no_causal:
            mask_np = np.ones((length, length), dtype=np.float32)
            mask_np = np.triu(mask_np, 1) * -1e8
            mask_shape = (args.batch_size, args.heads, length, length)
            mask_np = np.broadcast_to(mask_np, mask_shape).copy()
            mask = minitorch.tensor_from_numpy(mask_np, backend=backend)

        reference = reference_attention(q_np, k_np, v_np, mask_np)
        q = minitorch.tensor_from_numpy(q_np, backend=backend)
        k = minitorch.tensor_from_numpy(k_np, backend=backend)
        v = minitorch.tensor_from_numpy(v_np, backend=backend)
        pad_mask = minitorch.zeros((args.batch_size, 1, 1, length), backend=backend)

        resident = ResidentAttention(shape, causal=not args.no_causal)
        resident.upload(q_cpu, k_cpu, v_cpu)
        torch.cuda.synchronize()

        # use the same calls for correctness checks, warmup and timing
        def run_attention(name):
            if name == "hw4_fused":
                return attention(q, k, v, mask, pad_mask, True)
            if name == "resident_with_copies":
                resident.upload(q_cpu, k_cpu, v_cpu)
                return resident.forward().cpu()
            return resident.forward()

        errors = {}
        for name in names:
            out = run_attention(name)
            if name == "hw4_fused":
                actual = out.to_numpy()
            else:
                actual = out.cpu().numpy()
            np.testing.assert_allclose(
                actual, reference, rtol=1e-4, atol=1e-5,
                err_msg=f"{name}, T={length}",
            )

            diff = actual - reference
            relative_error = np.linalg.norm(diff) / np.linalg.norm(reference)
            errors[name] = {
                "max_abs_error": float(np.abs(diff).max()),
                "relative_l2_error": float(relative_error),
            }

        for _ in range(args.warmup):
            for name in names:
                run_attention(name)
        torch.cuda.synchronize()

        # wall time includes the Python calls and waiting for GPU completion
        samples = {name: [] for name in names}
        for repeat in range(args.repeat):
            # give each path a turn to run first
            first = repeat % len(names)
            order = names[first:] + names[:first]
            for name in order:
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_push(f"T={length}/{name}")
                start = time.perf_counter()
                out = run_attention(name)
                torch.cuda.synchronize()
                elapsed_ms = (time.perf_counter() - start) * 1000
                torch.cuda.nvtx.range_pop()
                samples[name].append(elapsed_ms)

        # CUDA events measure the stream interval without input or output copies
        # the interval can still include gaps between kernel launches
        gpu_samples = []
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        for _ in range(args.repeat):
            start_event.record()
            resident.forward()
            end_event.record()
            end_event.synchronize()
            gpu_samples.append(start_event.elapsed_time(end_event))

        medians = {name: float(np.median(samples[name])) for name in names}
        gpu_median = float(np.median(gpu_samples))
        speedup = medians["hw4_fused"] / medians["resident_with_copies"]
        results.append({
            "seq_len": length,
            "correctness": errors,
            "wall_samples_ms": samples,
            "wall_median_ms": medians,
            "resident_stream_samples_ms": gpu_samples,
            "resident_stream_median_ms": gpu_median,
            "hw4_over_resident_with_copies": speedup,
        })
        print(
            f"T={length}: correctness passed | HW4={medians['hw4_fused']:.3f} ms | "
            f"resident={medians['resident']:.3f} ms | "
            f"resident + copies={medians['resident_with_copies']:.3f} ms | "
            f"GPU stream={gpu_median:.3f} ms",
            flush=True,
        )

    settings = vars(args).copy()
    settings["output"] = str(args.output)
    report = {
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "numpy_version": np.__version__,
        "settings": settings,
        "dtype": "float32",
        "dropout": 0,
        "requires_grad": False,
        "rtol": 1e-4,
        "atol": 1e-5,
        "scope": "attention core forward only, no projections, head merge or backward",
        "allocation": "resident workspace and shape metadata allocated before timing",
        "copies": "resident_with_copies includes Q/K/V upload and output download using pageable host tensors",
        "differences": "same matmul and softmax kernels, combined scale/mask kernel, strided K transpose, reused buffers",
        "interpretation": "speedup includes wrapper and preprocessing changes, not a pure transfer-only ablation or FlashAttention speedup",
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
