"""Poster charts, built only from the committed A100 results.

    uv run --with matplotlib python poster/make_plots.py [--out DIR]

Inputs : llmsys_hw4/results/<tag>-a100.json, llmsys_hw4/reports/<tag>-a100_L4096.csv
Outputs: <out>/{ablation,memory_vs_L,speed_vs_L,ncu_backward}.pdf (default poster/figures/)

Figures are drawn at their printed size (inches) so the fonts come out at poster size.
Colors: versions use an ordinal one-hue ramp; implementations and stall reasons use the
validated categorical order (blue, orange, aqua, yellow) with gray for "other".
"""

import argparse
import csv
import json
from statistics import median
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "llmsys_hw4/results"
REP = ROOT / "llmsys_hw4/reports"

VERSIONS = ["v1-baseline", "v2-4warp", "v3-contig", "v4-dq-reduce"]
SHORT = {"v1-baseline": "v1\nbaseline", "v2-4warp": "v2\n4 warps", "v3-contig": "v3\ncoalesced",
         "v4-dq-reduce": "v4\ndQ reduce"}
RAMP = {"v1-baseline": "#84b9f3", "v2-4warp": "#519ced", "v3-contig": "#2370cd", "v4-dq-reduce": "#0f4a96"}
IMPL = {"flash": "#257de0", "hw4_fused_softmax": "#f47230", "unfused": "#00b894"}
IMPL_NAME = {"flash": "Flash (ours)", "hw4_fused_softmax": "HW4 fused", "unfused": "MiniTorch unfused"}
TEXT, TEXT2, GRID, AXIS = "#191919", "#666666", "#e6e6e6", "#bdbdbd"
LENGTHS = [512, 1024, 2048, 4096]
FULL = "v4-dq-reduce"  # the run that also contains the MiniTorch baselines
# Drawn at 3/4 of the printed column width, so text is ~1.33x larger once scaled to fit.
SCALE = 0.75


def _fs(w, h):
    return (w * SCALE, h * SCALE)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 17, "axes.titlesize": 20, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.edgecolor": AXIS, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 1, "legend.frameon": False, "pdf.fonttype": 42,
})


def results(tag):
    data = json.load(open(RES / f"{tag}-a100.json"))
    return {(r["mode"], r["length"]): r for r in data["results"]}


def ncu_backward(tag, length=4096):
    rows = list(csv.reader(open(REP / f"{tag}-a100_L{length}.csv")))
    header = rows[0]
    for row in rows[2:]:
        rec = dict(zip(header, row))
        if "flash_attn_bwd_kernel" in rec["Kernel Name"]:
            return {k: float(v.replace(",", "")) for k, v in rec.items()
                    if "__" in k and v not in ("", "n/a")}
    raise KeyError(tag)


def bars(ax, labels, values, colors, fmt, note=None):
    xs = range(len(values))
    ax.bar(xs, values, width=0.68, color=colors, edgecolor="white", linewidth=2)
    top = max(values)
    for x, v, n in zip(xs, values, note or [None] * len(values)):
        label = fmt(v) + (f"\n{n}" if n else "")
        ax.text(x, v + top * 0.02, label, ha="center", va="bottom", fontsize=15, color=TEXT)
    ax.set_xticks(list(xs), labels)
    ax.set_ylim(0, top * 1.28)
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0)


def ablation(out):
    """Forward and backward time per version at L=4096 (separate panels, separate scales)."""
    R = {v: results(v) for v in VERSIONS}
    fig, (af, ab) = plt.subplots(1, 2, figsize=_fs(9.4, 4.6), gridspec_kw={"width_ratios": [3, 4]})
    fwd_v = VERSIONS[:3]  # v4 does not touch the forward kernel
    fwd = [R[v][("flash", 4096)]["fwd"] for v in fwd_v]
    bars(af, [SHORT[v].split("\n")[0] for v in fwd_v], fwd, [RAMP[v] for v in fwd_v], lambda x: f"{x:.2f}",
         [None] + [f"{fwd[0] / x:.1f}×" for x in fwd[1:]])
    af.set_title("Forward (ms)")
    bwd = [R[v][("flash", 4096)]["bwd"] for v in VERSIONS]
    bars(ab, [SHORT[v].split("\n")[0] for v in VERSIONS], bwd, [RAMP[v] for v in VERSIONS], lambda x: f"{x:.1f}",
         [None] + [f"{bwd[0] / x:.1f}×" for x in bwd[1:]])
    ab.set_title("Backward (ms)")
    fig.tight_layout(w_pad=3)
    fig.savefig(out / "ablation.pdf")


def line_chart(ax, series, unsupported_at=None):
    for mode, ys in series.items():
        xs = [L for L, y in zip(LENGTHS, ys) if y is not None]
        yv = [y for y in ys if y is not None]
        ax.plot(xs, yv, color=IMPL[mode], linewidth=2.5, marker="o", markersize=9,
                markeredgecolor="white", markeredgewidth=2, label=IMPL_NAME[mode])
        if mode == "hw4_fused_softmax" and unsupported_at:
            ax.plot(unsupported_at, yv[-1], marker="x", markersize=14, markeredgewidth=3,
                    color=IMPL[mode], linestyle="none")
            ax.annotate("unsupported", (unsupported_at, yv[-1]), textcoords="offset points",
                        xytext=(0, -14), fontsize=14, color=TEXT2, ha="center", va="top")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(LENGTHS, [str(L) for L in LENGTHS])
    ax.minorticks_off()
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=14, handlelength=1.6)


def memory(out):
    R = results(FULL)  # flash memory is identical in every version
    series = {m: [R[(m, L)]["mem_mb"] if R[(m, L)]["status"] == "ok" else None for L in LENGTHS]
              for m in ("unfused", "hw4_fused_softmax", "flash")}
    fig, ax = plt.subplots(figsize=_fs(9.4, 5.4))
    line_chart(ax, series, unsupported_at=2048)
    ax.set_title("Peak memory vs L (MB, log)")
    lo, hi = series["flash"][-1], series["unfused"][-1]
    ax.annotate("", xy=(4096, lo * 1.25), xytext=(4096, hi / 1.25),
                arrowprops=dict(arrowstyle="<->", color=TEXT, lw=1.8))
    ax.text(3700, (lo * hi) ** 0.5, f"{hi / lo:.0f}×\nless", ha="right", va="center", fontsize=17,
            fontweight="bold")
    ax.text(1448, series["unfused"][1] * 3.2, "O(L²)", ha="center", fontsize=15, color=TEXT2)
    ax.text(1448, series["flash"][1] * 2.1, "O(L)", ha="center", fontsize=15, color=TEXT2)
    ax.set_xlim(420, 5000)
    fig.tight_layout()
    fig.savefig(out / "memory_vs_L.pdf")


def speed(out):
    base = flash = results(FULL)  # final kernel and baselines measured in the same container
    tot = lambda r: r["fwd"] + r["bwd"] if r["status"] == "ok" else None  # noqa: E731
    series = {"unfused": [tot(base[("unfused", L)]) for L in LENGTHS],
              "hw4_fused_softmax": [tot(base[("hw4_fused_softmax", L)]) for L in LENGTHS],
              "flash": [tot(flash[("flash", L)]) for L in LENGTHS]}
    fig, ax = plt.subplots(figsize=_fs(9.4, 5.0))
    line_chart(ax, series, unsupported_at=2048)
    ax.set_title("fwd + bwd time vs L (ms, log)")
    ratio = series["unfused"][-1] / series["flash"][-1]
    ratio = round(ratio, -2) if ratio >= 1000 else round(ratio, -1)  # baselines vary run to run
    ax.annotate(f"≈{ratio:,.0f}× vs unfused", (4096, series["flash"][-1]),
                textcoords="offset points", xytext=(-8, 16), ha="right", fontsize=16, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "speed_vs_L.pdf")


STALLS = [("long_scoreboard", "wait memory", "#257de0"),
          ("lg_throttle", "global queue full", "#f47230"),
          ("mio_throttle", "smem queue full", "#00b894"),
          ("short_scoreboard", "wait smem/exp", "#f2a600")]


def ncu(out):
    fig, (aa, ast) = plt.subplots(1, 2, figsize=_fs(9.4, 5.0), gridspec_kw={"width_ratios": [4, 3]})
    atom = [ncu_backward(v)["lts__t_sectors_op_red.sum"] for v in VERSIONS]
    aa.bar(range(4), atom, width=0.68, color=[RAMP[v] for v in VERSIONS], edgecolor="white", linewidth=2)
    aa.set_yscale("log")
    aa.set_ylim(1e6, 3e10)
    aa.minorticks_off()
    for x, v in enumerate(atom):
        aa.text(x, v * 1.4, f"{v / 1e9:.2f} G" if v > 1e9 else f"{v / 1e6:.1f} M", ha="center", fontsize=14)
    aa.set_xticks(range(4), [SHORT[v].split("\n")[0] for v in VERSIONS])
    aa.tick_params(axis="x", length=0)
    aa.grid(axis="x", visible=False)
    aa.set_title("L2 atomic sectors", fontsize=18)

    pre = "smsp__average_warps_issue_stalled_"
    for x, tag in enumerate(["v3-contig", "v4-dq-reduce"]):
        m = ncu_backward(tag)
        total = m["smsp__average_warp_latency_per_inst_issued.ratio"]
        bottom = 0.0
        for key, _, color in STALLS:
            val = m[f"{pre}{key}_per_issue_active.ratio"]
            ast.bar(x, val, bottom=bottom, width=0.6, color=color, edgecolor="white", linewidth=2)
            bottom += val
        ast.bar(x, total - bottom, bottom=bottom, width=0.6, color="#c8c8c8", edgecolor="white", linewidth=2)
        ast.text(x, total + 3, f"{total:.0f}", ha="center", fontsize=15, fontweight="bold")
    ast.set_xticks([0, 1], ["v3", "v4"])
    ast.set_xlim(-0.6, 1.6)
    ast.set_ylim(0, 150)
    ast.tick_params(axis="x", length=0)
    ast.grid(axis="x", visible=False)
    ast.set_title("Stall cycles / instr.", fontsize=18)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in STALLS] + \
              [plt.Rectangle((0, 0), 1, 1, color="#c8c8c8")]
    names = [d for _, d, _ in STALLS] + ["other"]
    fig.legend(handles, names, loc="lower center", ncol=3, fontsize=13, bbox_to_anchor=(0.5, 0.0),
               handlelength=1.2, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.17, 1, 1), w_pad=2)
    fig.savefig(out / "ncu_backward.pdf")


def sig2(x):
    """Round to 2 significant figures (MiniTorch timings vary run to run)."""
    from math import floor, log10
    return round(x, -int(floor(log10(abs(x)))) + 1)


def headline(out):
    """Poster headline numbers vs HW4 fused softmax at L=1024 (its largest supported length)."""
    R = results(FULL)
    f, h = R[("flash", 1024)], R[("hw4_fused_softmax", 1024)]
    longest = max(L for L in LENGTHS if R[("flash", L)]["status"] == "ok")
    hw_max = max(L for L in LENGTHS if R[("hw4_fused_softmax", L)]["status"] == "ok")
    vals = {
        "HLmemX": f"{h['mem_mb'] / f['mem_mb']:.0f}", "HLmemFlash": f"{f['mem_mb']:.0f}",
        "HLmemHW": f"{h['mem_mb']:.0f}",
        "HLfwdX": f"\\(\\sim\\){sig2(h['fwd'] / f['fwd']):,.0f}", "HLfwdFlash": f"{f['fwd']:.2f}",
        "HLfwdHW": f"{h['fwd']:.0f}",
        "HLbwdX": f"\\(\\sim\\){sig2(h['bwd'] / f['bwd']):,.0f}", "HLbwdFlash": f"{f['bwd']:.1f}",
        "HLbwdHW": f"{h['bwd']:.0f}",
        "HLlenX": f"{longest // hw_max}", "HLlenFlash": str(longest), "HLlenHW": str(hw_max),
    }
    lines = [f"% generated by poster/make_plots.py from results/{FULL}-a100.json; do not edit"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in vals.items()]
    (out / "headline.tex").write_text("\n".join(lines) + "\n")


TRAIN = [("epoch", "L=40\nfull epoch"), ("long512", "L=512\n30 steps")]


def train_log(run, impl):
    rows = [json.loads(line) for line in open(RES / "train" / f"{run}-{impl}.jsonl")]
    return rows[3:]  # skip warm-up steps (first CUDA calls, tokenizer)


def training(out):
    """End-to-end MiniTorch MT training: median tokens/s, HW4 fused vs flash (same container per setting)."""
    fig, ax = plt.subplots(figsize=_fs(9.4, 4.3))
    width = 0.36
    for g, (run, label) in enumerate(TRAIN):
        tps = {impl: median(r["tokens_per_sec"] for r in train_log(run, impl)) for impl in ("hw4fused", "flash-v4")}
        for k, (impl, mode) in enumerate((("hw4fused", "hw4_fused_softmax"), ("flash-v4", "flash"))):
            x = g + (k - 0.5) * width
            ax.bar(x, tps[impl], width=width, color=IMPL[mode], edgecolor="white", linewidth=2,
                   label=IMPL_NAME[mode] if g == 0 else None)
            note = f"\n+{(tps['flash-v4'] / tps['hw4fused'] - 1) * 100:.0f}%" if impl == "flash-v4" else ""
            ax.text(x, tps[impl] + 8, f"{tps[impl]:.0f}{note}", ha="center", va="bottom", fontsize=15, color=TEXT)
    ax.set_xticks(range(len(TRAIN)), [label for _, label in TRAIN])
    ax.set_ylim(0, 720)
    ax.set_title("Training throughput (tokens/s)")
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0)
    ax.legend(loc="upper right", ncol=1, fontsize=14)
    fig.tight_layout()
    fig.savefig(out / "training.pdf", bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(pathlib.Path(__file__).parent / "figures"))
    out = pathlib.Path(parser.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    for make in (ablation, memory, speed, ncu, training, headline):
        make(out)
        print(f"wrote {make.__name__}")


if __name__ == "__main__":
    main()
