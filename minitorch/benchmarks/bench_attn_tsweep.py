#!/usr/bin/env python3
"""
Baseline MiniTorch timing vs sequence length (synthetic inputs).

Measures unfused multi-head attention, full DecoderLM forward, and optional
single training-step phases (forward / backward / optimizer). 
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
import traceback
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# Package root = parent of benchmarks/
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)


def sync_cuda() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass
    try:
        import pycuda.driver as cuda

        cuda.Context.synchronize()
    except Exception:
        pass


def timed_call(fn, iters: int, warmup: int) -> Tuple[float, float]:
    """Return (median_seconds, mean_seconds) over iters timed runs."""
    for _ in range(max(0, warmup)):
        fn()
        sync_cuda()

    samples: List[float] = []
    for _ in range(iters):
        sync_cuda()
        t0 = time.perf_counter()
        fn()
        sync_cuda()
        samples.append(time.perf_counter() - t0)

    return statistics.median(samples), statistics.mean(samples)


def auto_batch_size(seq_len: int, token_budget: int, cap: int) -> int:
    return max(1, min(cap, token_budget // max(seq_len, 1)))


def parse_seq_lens(text: str) -> List[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def build_backend(use_fused_kernel: bool):
    import minitorch
    from minitorch.cuda_kernel_ops import CudaKernelOps

    # CudaKernelOps always dlopens the HW4 .so files; compile_cuda.sh first.
    _ = use_fused_kernel
    return minitorch.TensorBackend(CudaKernelOps)


def make_token_batch(
    batch_size: int,
    seq_len: int,
    n_vocab: int,
    backend,
    seed: int,
    requires_grad: bool = False,
):
    import minitorch

    rng = np.random.default_rng(seed)
    data = rng.integers(0, n_vocab, size=(batch_size, seq_len), dtype=np.int64)
    return minitorch.tensor(
        data.tolist(), backend=backend, requires_grad=requires_grad
    )


def make_hidden_batch(
    batch_size: int,
    seq_len: int,
    n_embd: int,
    backend,
    seed: int,
    requires_grad: bool = False,
):
    import minitorch

    rng = np.random.default_rng(seed)
    data = rng.standard_normal((batch_size, seq_len, n_embd), dtype=np.float32)
    return minitorch.tensor_from_numpy(
        data, backend=backend, requires_grad=requires_grad
    )


def bench_attention(
    backend,
    batch_size: int,
    seq_len: int,
    n_embd: int,
    n_head: int,
    use_fused_kernel: bool,
    warmup: int,
    iters: int,
    seed: int,
) -> Dict[str, float]:
    import minitorch

    layer = minitorch.MultiHeadAttention(
        n_embd,
        n_head,
        causal=True,
        p_dropout=0.0,
        bias=True,
        backend=backend,
        use_fused_kernel=use_fused_kernel,
    )
    x = make_hidden_batch(batch_size, seq_len, n_embd, backend, seed)

    def run_full_attn():
        return layer(x)

    med, mean = timed_call(run_full_attn, iters=iters, warmup=warmup)

    # Stage breakdown on a fresh forward (single run; diagnostic only).
    from minitorch.nn import softmax
    from minitorch.tensor_functions import zeros

    sync_cuda()
    t0 = time.perf_counter()
    q, kT, v = layer.project_to_query_key_value(x)
    sync_cuda()
    t_proj = time.perf_counter() - t0

    sync_cuda()
    t0 = time.perf_counter()
    scores = (q @ kT) / (q.shape[-1] ** 0.5)
    if layer.causal:
        scores = scores + layer.create_causal_mask(batch_size, n_head, seq_len)
    sync_cuda()
    t_scores = time.perf_counter() - t0

    sync_cuda()
    t0 = time.perf_counter()
    if use_fused_kernel:
        pad_mask = zeros((batch_size, 1, 1, seq_len), backend=backend)
        attn = scores.attn_softmax(pad_mask)
    else:
        attn = softmax(scores, dim=3)
    sync_cuda()
    t_softmax = time.perf_counter() - t0

    sync_cuda()
    t0 = time.perf_counter()
    _ = (attn @ v).permute(0, 2, 1, 3).contiguous().view(batch_size, seq_len, n_embd)
    sync_cuda()
    t_av = time.perf_counter() - t0

    tokens = float(batch_size * seq_len)
    return {
        "attn_fwd_med_s": med,
        "attn_fwd_mean_s": mean,
        "attn_fwd_ms_per_token": (med * 1e3) / tokens,
        "attn_proj_s": t_proj,
        "attn_scores_s": t_scores,
        "attn_softmax_s": t_softmax,
        "attn_av_s": t_av,
    }


def bench_model_forward(
    backend,
    batch_size: int,
    seq_len: int,
    n_vocab: int,
    n_embd: int,
    n_head: int,
    use_fused_kernel: bool,
    warmup: int,
    iters: int,
    seed: int,
) -> Dict[str, float]:
    import minitorch

    model = minitorch.DecoderLM(
        n_vocab=n_vocab,
        n_embd=n_embd,
        n_head=n_head,
        n_positions=seq_len,
        p_dropout=0.0,
        ln_eps=1e-5,
        bias=True,
        backend=backend,
        use_fused_kernel=use_fused_kernel,
    )
    idx = make_token_batch(batch_size, seq_len, n_vocab, backend, seed)

    def run_fwd():
        return model(idx)

    med, mean = timed_call(run_fwd, iters=iters, warmup=warmup)
    tokens = float(batch_size * seq_len)
    return {
        "model_fwd_med_s": med,
        "model_fwd_mean_s": mean,
        "model_fwd_ms_per_token": (med * 1e3) / tokens,
    }


def bench_train_step(
    backend,
    batch_size: int,
    seq_len: int,
    n_vocab: int,
    n_embd: int,
    n_head: int,
    use_fused_kernel: bool,
    warmup: int,
    iters: int,
    seed: int,
) -> Dict[str, float]:
    import minitorch

    model = minitorch.DecoderLM(
        n_vocab=n_vocab,
        n_embd=n_embd,
        n_head=n_head,
        n_positions=seq_len,
        p_dropout=0.0,
        ln_eps=1e-5,
        bias=True,
        backend=backend,
        use_fused_kernel=use_fused_kernel,
    )
    optimizer = minitorch.Adam(model.parameters(), lr=0.02)
    idx = make_token_batch(batch_size, seq_len, n_vocab, backend, seed)

    def one_step() -> Tuple[float, float, float]:
        # Synthetic objective: mean logits. Enough to drive full backward
        # through the DecoderLM without loading IWSLT.
        sync_cuda()
        t0 = time.perf_counter()
        optimizer.zero_grad()
        logits = model(idx)
        loss = logits.mean()
        sync_cuda()
        t1 = time.perf_counter()

        loss.backward()
        sync_cuda()
        t2 = time.perf_counter()

        optimizer.step()
        sync_cuda()
        t3 = time.perf_counter()
        return t1 - t0, t2 - t1, t3 - t2

    for _ in range(max(0, warmup)):
        one_step()

    fwds, bwds, opts = [], [], []
    for _ in range(iters):
        f, b, o = one_step()
        fwds.append(f)
        bwds.append(b)
        opts.append(o)

    tokens = float(batch_size * seq_len)
    fwd_med = statistics.median(fwds)
    bwd_med = statistics.median(bwds)
    opt_med = statistics.median(opts)
    step_med = fwd_med + bwd_med + opt_med
    return {
        "step_fwd_med_s": fwd_med,
        "step_bwd_med_s": bwd_med,
        "step_opt_med_s": opt_med,
        "step_total_med_s": step_med,
        "step_bwd_frac": (bwd_med / step_med) if step_med > 0 else float("nan"),
        "step_ms_per_token": (step_med * 1e3) / tokens,
    }


def run_one_config(args, seq_len: int, batch_size: int) -> Dict[str, object]:
    backend = build_backend(args.use_fused_kernel)
    row: Dict[str, object] = {
        "seq_len": seq_len,
        "batch_size": batch_size,
        "n_embd": args.n_embd,
        "n_head": args.n_head,
        "n_vocab": args.n_vocab,
        "d_head": args.n_embd // args.n_head,
        "use_fused_kernel": int(args.use_fused_kernel),
        "warmup": args.warmup,
        "iters": args.iters,
        "status": "ok",
        "error": "",
    }

    try:
        if args.bench_attn:
            row.update(
                bench_attention(
                    backend,
                    batch_size,
                    seq_len,
                    args.n_embd,
                    args.n_head,
                    args.use_fused_kernel,
                    args.warmup,
                    args.iters,
                    args.seed + seq_len,
                )
            )
        if args.bench_model:
            row.update(
                bench_model_forward(
                    backend,
                    batch_size,
                    seq_len,
                    args.n_vocab,
                    args.n_embd,
                    args.n_head,
                    args.use_fused_kernel,
                    args.warmup,
                    args.iters,
                    args.seed + 1000 + seq_len,
                )
            )
        if args.bench_step:
            row.update(
                bench_train_step(
                    backend,
                    batch_size,
                    seq_len,
                    args.n_vocab,
                    args.n_embd,
                    args.n_head,
                    args.use_fused_kernel,
                    args.warmup,
                    args.iters,
                    args.seed + 2000 + seq_len,
                )
            )
    except Exception as exc:
        row["status"] = "error"
        row["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()

    return row


FIELDNAMES = [
    "seq_len",
    "batch_size",
    "n_embd",
    "n_head",
    "n_vocab",
    "d_head",
    "use_fused_kernel",
    "warmup",
    "iters",
    "status",
    "error",
    "attn_fwd_med_s",
    "attn_fwd_mean_s",
    "attn_fwd_ms_per_token",
    "attn_proj_s",
    "attn_scores_s",
    "attn_softmax_s",
    "attn_av_s",
    "model_fwd_med_s",
    "model_fwd_mean_s",
    "model_fwd_ms_per_token",
    "step_fwd_med_s",
    "step_bwd_med_s",
    "step_opt_med_s",
    "step_total_med_s",
    "step_bwd_frac",
    "step_ms_per_token",
]


def write_csv(path: str, rows: Sequence[Dict[str, object]]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in FIELDNAMES})


def parse_args(argv: Optional[Sequence[str]] = None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--seq-lens",
        type=str,
        default="40,128,256,512,1024",
        help="Comma-separated sequence lengths",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=0,
        help="Fixed batch size. 0 = auto from --token-budget (default)",
    )
    p.add_argument(
        "--token-budget",
        type=int,
        default=4096,
        help="When batch-size=0, batch_size = min(cap, budget // seq_len)",
    )
    p.add_argument("--batch-cap", type=int, default=128)
    p.add_argument("--n-embd", type=int, default=256)
    p.add_argument("--n-head", type=int, default=8)
    p.add_argument("--n-vocab", type=int, default=10000)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--seed", type=int, default=11111)
    p.add_argument("--use-fused-kernel", action="store_true", default=False)
    p.add_argument("--no-attn", action="store_true", help="Skip MultiHeadAttention microbench")
    p.add_argument("--no-model", action="store_true", help="Skip full DecoderLM forward")
    p.add_argument("--no-step", action="store_true", help="Skip single train-step timing")
    p.add_argument(
        "--out-dir",
        type=str,
        default=os.path.join("benchmarks", "results"),
        help="Directory for CSV/JSON (relative to package root unless absolute)",
    )
    p.add_argument("--tag", type=str, default="baseline")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    args.bench_attn = not args.no_attn
    args.bench_model = not args.no_model
    args.bench_step = not args.no_step

    if args.n_embd % args.n_head != 0:
        raise SystemExit("n_embd must be divisible by n_head")

    seq_lens = parse_seq_lens(args.seq_lens)
    out_dir = args.out_dir
    if not os.path.isabs(out_dir):
        out_dir = os.path.join(ROOT, out_dir)
    os.makedirs(out_dir, exist_ok=True)

    meta = {
        "seq_lens": seq_lens,
        "batch_size_arg": args.batch_size,
        "token_budget": args.token_budget,
        "n_embd": args.n_embd,
        "n_head": args.n_head,
        "n_vocab": args.n_vocab,
        "use_fused_kernel": args.use_fused_kernel,
        "warmup": args.warmup,
        "iters": args.iters,
        "tag": args.tag,
        "cwd": ROOT,
    }
    print(json.dumps(meta, indent=2), flush=True)

    rows: List[Dict[str, object]] = []
    for seq_len in seq_lens:
        if args.batch_size > 0:
            batch_size = args.batch_size
        else:
            batch_size = auto_batch_size(seq_len, args.token_budget, args.batch_cap)
        print(
            f"\n=== seq_len={seq_len} batch_size={batch_size} ===",
            flush=True,
        )
        row = run_one_config(args, seq_len, batch_size)
        rows.append(row)
        print(json.dumps({k: row[k] for k in row if k != "error" or row["error"]}, indent=2), flush=True)

    csv_path = os.path.join(out_dir, f"attn_tsweep_{args.tag}.csv")
    json_path = os.path.join(out_dir, f"attn_tsweep_{args.tag}.json")
    write_csv(csv_path, rows)
    with open(json_path, "w") as f:
        json.dump({"meta": meta, "rows": rows}, f, indent=2)

    print(f"\nWrote {csv_path}", flush=True)
    print(f"Wrote {json_path}", flush=True)
    n_err = sum(1 for r in rows if r.get("status") != "ok")
    return 1 if n_err else 0


if __name__ == "__main__":
    raise SystemExit(main())
