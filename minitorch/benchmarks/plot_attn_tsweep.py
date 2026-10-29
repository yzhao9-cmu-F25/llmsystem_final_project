#!/usr/bin/env python3
"""
Plot line charts from bench_attn_tsweep.py CSV output.
"""

from __future__ import annotations

import argparse
import csv
import os
from typing import Dict, List, Optional, Sequence


def read_rows(path: str) -> List[Dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fget(row: Dict[str, str], key: str) -> Optional[float]:
    val = row.get(key, "")
    if val is None or val == "":
        return None
    try:
        return float(val)
    except ValueError:
        return None


def plot(csv_path: str, out_dir: str, title_prefix: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in read_rows(csv_path) if r.get("status", "ok") == "ok"]
    if not rows:
        raise SystemExit(f"No successful rows in {csv_path}")

    rows = sorted(rows, key=lambda r: int(r["seq_len"]))
    xs = [int(r["seq_len"]) for r in rows]
    os.makedirs(out_dir, exist_ok=True)

    def line_plot(ykeys, ylabel, fname, labels=None):
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        labels = labels or ykeys
        for key, label in zip(ykeys, labels):
            ys = [fget(r, key) for r in rows]
            if all(v is None for v in ys):
                continue
            ax.plot(xs, ys, marker="o", linewidth=2, label=label)
        ax.set_xlabel("Sequence length T")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{title_prefix}: {ylabel}")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        out = os.path.join(out_dir, fname)
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"Wrote {out}")

    line_plot(
        ["attn_fwd_med_s", "model_fwd_med_s"],
        "Latency (s, median)",
        "latency_vs_T.png",
        labels=["MHA forward", "DecoderLM forward"],
    )
    line_plot(
        ["attn_fwd_ms_per_token", "model_fwd_ms_per_token", "step_ms_per_token"],
        "ms / token",
        "ms_per_token_vs_T.png",
        labels=["MHA forward", "DecoderLM forward", "Train step"],
    )
    line_plot(
        ["step_fwd_med_s", "step_bwd_med_s", "step_opt_med_s", "step_total_med_s"],
        "Train-step phase latency (s)",
        "step_phases_vs_T.png",
        labels=["Forward", "Backward", "Optimizer", "Total"],
    )
    line_plot(
        ["attn_proj_s", "attn_scores_s", "attn_softmax_s", "attn_av_s"],
        "Attention stage time (s, single run)",
        "attn_stages_vs_T.png",
        labels=["QKV proj", "Scores (+mask)", "Softmax", "Attn @ V"],
    )
    line_plot(
        ["step_bwd_frac"],
        "Backward fraction of step",
        "bwd_fraction_vs_T.png",
        labels=["bwd / (fwd+bwd+opt)"],
    )


def parse_args(argv: Optional[Sequence[str]] = None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", required=True, help="Path to attn_tsweep_*.csv")
    p.add_argument(
        "--out-dir",
        default="",
        help="Output directory for PNGs (default: same dir as CSV)",
    )
    p.add_argument("--title", default="Unfused MiniTorch baseline")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.csv))
    plot(args.csv, out_dir, args.title)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
