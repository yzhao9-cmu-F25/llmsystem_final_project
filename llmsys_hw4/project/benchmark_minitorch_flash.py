"""Sequence-length sweep: FlashAttention vs. MiniTorch attention (causal FP32).

Usage (from llmsys_hw4/):
    python -m project.benchmark_minitorch_flash                    # default lengths
    python -m project.benchmark_minitorch_flash --lengths 512 8192
    python -m project.benchmark_minitorch_flash --flash-only --label v2-4warp --out results/v2-4warp.json

Each (implementation, length) runs in its own subprocess, so an out-of-memory
kill only loses that one cell instead of the whole sweep, and every peak-memory
reading starts from a clean process.

Memory column meaning:
  flash    -> peak GPU memory from the torch allocator (all kernel buffers).
  minitorch-> peak host (numpy) memory from tracemalloc for one fwd+bwd,
              including the B*H*L*L mask. MiniTorch keeps tensors on the host
              and copies them to the GPU per op, so its L*L intermediates
              live in host RAM.
"""

import argparse
import datetime
import hashlib
import json
import pathlib
import subprocess
import sys
import time
import tracemalloc
from statistics import median

MODES = ("flash", "unfused", "hw4_fused_softmax")
KERNEL_SRC = pathlib.Path("src/flash_attention.cu")
DEFAULT_LENGTHS = (512, 1024, 2048, 4096)


# --------------------------------------------------------------------------
# worker side: runs one (mode, length) and prints one JSON line
# --------------------------------------------------------------------------


def timed(torch, operation):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = operation()
    torch.cuda.synchronize()
    return result, (time.perf_counter() - start) * 1000


def run_worker(mode, shape, warmup, repeats):
    from project.benchmark_attention import CudaKernelOps, attention, minitorch, np, torch
    from project.flash_attention import FlashAttention

    batch, heads, length, _ = shape
    rng = np.random.default_rng(1234)
    arrays = [rng.standard_normal(shape).astype(np.float32) for _ in range(4)]

    torch.cuda.reset_peak_memory_stats()
    gpu_base = torch.cuda.memory_allocated()
    flash = FlashAttention(shape, causal=True)
    flash.upload(*map(torch.from_numpy, arrays[:3]))
    flash.forward()
    flash.backward(torch.from_numpy(arrays[3]))

    samples = []
    if mode == "flash":
        for iteration in range(warmup + repeats):
            _, forward_ms = timed(torch, flash.forward)
            _, backward_ms = timed(torch, flash.backward)
            if iteration >= warmup:
                samples.append((forward_ms, backward_ms))
        peak_bytes = torch.cuda.max_memory_allocated() - gpu_base
        return {
            "fwd": median(s[0] for s in samples),
            "bwd": median(s[1] for s in samples),
            "mem_mb": peak_bytes / 2**20,
            "mem_where": "GPU",
        }

    expected_out = flash.out.cpu().numpy()
    expected_grads = [g.cpu().numpy() for g in (flash.dq, flash.dk, flash.dv)]
    del flash
    torch.cuda.empty_cache()

    backend = minitorch.TensorBackend(CudaKernelOps)

    def mini(array):
        return minitorch.tensor_from_numpy(array.copy(), backend=backend)

    def make_mask():
        causal = np.triu(np.ones((length, length), dtype=np.float32), 1) * -1e8
        return mini(np.broadcast_to(causal, (batch, heads, length, length)))

    q, k, v, dout = map(mini, arrays)
    for tensor in (q, k, v):
        tensor.requires_grad_(True)
    pad = minitorch.zeros((batch, 1, 1, length), backend=backend)
    use_fused = mode == "hw4_fused_softmax"

    def step(mask):
        for tensor in (q, k, v):
            tensor.zero_grad_()
        out, forward_ms = timed(torch, lambda: attention(q, k, v, mask, pad, use_fused))
        _, backward_ms = timed(torch, lambda: out.backward(dout))
        return out, forward_ms, backward_ms

    mask = make_mask()
    for iteration in range(warmup + repeats):
        out, forward_ms, backward_ms = step(mask)
        if iteration == 0:
            np.testing.assert_allclose(out.to_numpy(), expected_out, rtol=1e-4, atol=1e-5)
            for tensor, grad in zip((q, k, v), expected_grads):
                np.testing.assert_allclose(tensor.grad.to_numpy(), grad, rtol=1e-3, atol=1e-4)
        if iteration >= warmup:
            samples.append((forward_ms, backward_ms))
    del mask, out

    # Separate untimed pass: tracemalloc slows Python down, so keep it out of the timings.
    tracemalloc.start()
    step(make_mask())
    peak_bytes = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return {
        "fwd": median(s[0] for s in samples),
        "bwd": median(s[1] for s in samples),
        "mem_mb": peak_bytes / 2**20,
        "mem_where": "host",
    }


# --------------------------------------------------------------------------
# parent side: launches workers and prints tables as results arrive
# --------------------------------------------------------------------------


def launch(mode, shape, args):
    warmup, repeats = (2, 5) if mode == "flash" else (1, args.baseline_repeats)
    cmd = [
        sys.executable,
        "-m",
        "project.benchmark_minitorch_flash",
        "--worker",
        mode,
        "--shape",
        *map(str, shape),
        "--warmup",
        str(warmup),
        "--repeats",
        str(repeats),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode == 0:
        return {"status": "ok", **json.loads(proc.stdout.strip().splitlines()[-1])}
    # A negative return code means a signal; -9 (SIGKILL) is almost always the OOM killer.
    status = "OOM" if proc.returncode == -9 or "MemoryError" in proc.stderr else "FAIL"
    tail = proc.stderr.strip().splitlines()[-1:] or [f"exit {proc.returncode}"]
    return {"status": status, "error": tail[0]}


def should_skip(mode, length, history):
    """Decide whether to skip running `mode` at `length`.

    history: {mode: [(length, status), ...]} for the lengths already run, in order,
             where status is "ok", "OOM", or "FAIL".
    Return True to skip this cell (it is recorded as "skip" in the tables).
    """
    if mode == "flash":
        return False
    # Memory only grows with L: once a baseline OOMs, larger L will too.
    return any(status == "OOM" for _, status in history[mode])


def fmt_ratio(value, base):
    return f"{value / base:.1f}x" if value is not None and base else "-"


def print_table(header, body):
    """Markdown table whose columns also line up in the terminal."""
    widths = [max(len(row[i]) for row in (header, *body)) for i in range(len(header))]

    def line(cells):
        parts = [cells[0].ljust(widths[0])] + [c.rjust(w) for c, w in zip(cells[1:], widths[1:])]
        return "| " + " | ".join(parts) + " |"

    print(line(header))
    print("|" + "|".join(["-" * (widths[0] + 2)] + ["-" * (w + 1) + ":" for w in widths[1:]]) + "|")
    for row in body:
        print(line(row))
    print(flush=True)


def cell(result, key, spec):
    return format(result[key], spec) if result["status"] == "ok" else result["status"]


def print_length_table(results, modes):
    flash = results["flash"]
    base_fwd = flash["fwd"] if flash["status"] == "ok" else None
    base_bwd = flash["bwd"] if flash["status"] == "ok" else None
    body = []
    for mode in modes:
        r = results[mode]
        ok = r["status"] == "ok"
        body.append(
            (
                mode,
                cell(r, "fwd", ".3f"),
                cell(r, "bwd", ".3f"),
                fmt_ratio(r["fwd"] if ok else None, base_fwd),
                fmt_ratio(r["bwd"] if ok else None, base_bwd),
                cell(r, "mem_mb", ".1f"),
                r.get("mem_where", "-"),
            )
        )
    print_table(("implementation", "fwd_ms", "bwd_ms", "fwd_vs_flash", "bwd_vs_flash", "peak_mem_MB", "mem_on"), body)
    for mode in modes:
        if results[mode].get("error"):
            print(f"  {mode}: {results[mode]['error']}")


def run_metadata(args, torch):
    """Everything needed to tell later which kernel and settings produced a result file."""
    try:
        commit = subprocess.run(["git", "-c", "safe.directory=*", "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True).stdout.strip() or "unknown"
    except OSError:
        commit = "unknown"
    return {
        "label": args.label,
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "gpu": torch.cuda.get_device_name(),
        # The remote copy is synced with scp, so the git commit may not match the
        # kernel that actually ran; the source hash always does.
        "git_commit": commit,
        "kernel_md5": hashlib.md5(KERNEL_SRC.read_bytes()).hexdigest(),
        "batch": args.batch, "heads": args.heads, "dim": args.dim, "causal": True, "dtype": "fp32",
        "flash_timing": "median of 5 after 2 warmup",
        "baseline_timing": f"median of {args.baseline_repeats} after 1 warmup",
    }


def run_sweep(args):
    import torch

    modes = ("flash",) if args.flash_only else MODES
    meta = run_metadata(args, torch)
    print(
        f"{meta['gpu']} | B={args.batch} H={args.heads} D={args.dim} | causal FP32"
        f" | kernel {meta['kernel_md5'][:8]}" + (f" | {args.label}" if args.label else "")
        + f"\nflash: {meta['flash_timing']}"
        + ("" if args.flash_only else f", minitorch: {meta['baseline_timing']}") + "\n",
        flush=True,
    )
    history = {mode: [] for mode in modes}
    summary = []
    records = []
    for length in args.lengths:
        shape = (args.batch, args.heads, length, args.dim)
        print(f"### L = {length}", flush=True)
        results = {}
        for mode in modes:
            if should_skip(mode, length, history):
                results[mode] = {"status": "skip"}
            else:
                results[mode] = launch(mode, shape, args)
                history[mode].append((length, results[mode]["status"]))
            records.append({"length": length, "mode": mode, **results[mode]})
        print_length_table(results, modes)
        summary.append((length, results))

    print("### Summary (bwd_ms / peak_mem_MB)")
    header = ("L", *(f"{m} bwd" for m in modes), *(f"{m} MB" for m in modes))
    body = [
        (str(length), *(cell(r[m], "bwd", ".3f") for m in modes), *(cell(r[m], "mem_mb", ".1f") for m in modes))
        for length, r in summary
    ]
    print_table(header, body)

    if args.out:
        out = pathlib.Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"meta": meta, "results": records}, indent=2) + "\n")
        print(f"saved {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--lengths", type=int, nargs="+", default=list(DEFAULT_LENGTHS))
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument(
        "--baseline-repeats", type=int, default=3, help="timed MiniTorch iterations per cell (they get slow at large L)"
    )
    parser.add_argument("--flash-only", action="store_true",
                        help="skip the MiniTorch baselines (they do not change between kernel versions)")
    parser.add_argument("--label", help="version name stored in the output, e.g. v1-baseline")
    parser.add_argument("--out", help="write results + metadata as JSON, e.g. results/v1-baseline.json")
    # internal: worker-mode arguments
    parser.add_argument("--worker", choices=MODES, help=argparse.SUPPRESS)
    parser.add_argument("--shape", type=int, nargs=4, help=argparse.SUPPRESS)
    parser.add_argument("--warmup", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--repeats", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        print(json.dumps(run_worker(args.worker, tuple(args.shape), args.warmup, args.repeats)))
    else:
        run_sweep(args)


if __name__ == "__main__":
    main()
