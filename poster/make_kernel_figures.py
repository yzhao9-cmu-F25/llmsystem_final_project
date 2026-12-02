"""Generate the kernel illustrations for v1 / v2 / v3.

    python poster/make_kernel_figures.py                 # writes poster/figures/kernel_v*.svg
    python poster/make_kernel_figures.py --page out.html # also writes an HTML preview page

Each version applies one technique to BOTH kernels, so every figure is a 2 x 2 grid:
  rows    = forward kernel, backward kernel
  columns = A: how a tile is loaded from HBM into shared memory
            B: how the work of one block is split across warps
The panels that changed relative to the previous version are outlined and tagged
(v2 changes column B, v3 changes column A).
"""

import argparse
import pathlib

# Standalone SVG colours (poster on a white background).
FILE_COLORS = {
    "fg": "#1d2330", "muted": "#7b8599", "cell": "#e9edf3", "acc": "#e0445a", "on-acc": "#ffffff",
    "w0": "#3b6fd8", "w1": "#12a37f", "w2": "#d99a00", "w3": "#8a4fd1",
}
FONT = "IBM Plex Sans, Inter, Helvetica, Arial, sans-serif"
MONO = "IBM Plex Mono, Menlo, Consolas, monospace"

VERSIONS = {
    1: dict(title="v1-baseline", warps=1, contig=False, changed=None),
    2: dict(title="v2-4warp", warps=4, contig=False, changed="B"),
    3: dict(title="v3-contig", warps=4, contig=True, changed="A"),
}

W, H = 760, 680
PANEL_W, PANEL_H = 356, 270
COLS = {"A": 16, "B": 388}
ROWS = {"fwd": 86, "bwd": 396}  # panel top edges


class Svg:
    def __init__(self, color):
        self.c = color
        self.parts = []

    def rect(self, x, y, w, h, fill=None, stroke=None, sw=1, rx=0, dash=None, fill_opacity=None):
        style = [f"fill:{self.c(fill) if fill else 'none'}"]
        if fill_opacity is not None:
            style.append(f"fill-opacity:{fill_opacity}")
        if stroke:
            style += [f"stroke:{self.c(stroke)}", f"stroke-width:{sw}"]
        if dash:
            style.append(f"stroke-dasharray:{dash}")
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" style="{";".join(style)}"/>')

    def line(self, x1, y1, x2, y2, stroke, sw=1.1):
        self.parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
                          f'style="stroke:{self.c(stroke)};stroke-width:{sw}"/>')

    def text(self, x, y, s, size=12, fill="fg", anchor="start", weight=400, mono=False):
        s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        self.parts.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                          f'font-weight="{weight}" font-family="{MONO if mono else FONT}" '
                          f'style="fill:{self.c(fill)}">{s}</text>')


def panel_frame(s, v, version, col, top, title):
    x = COLS[col]
    changed = v["changed"] == col
    s.rect(x, top, PANEL_W, PANEL_H, stroke="acc" if changed else "muted", sw=2 if changed else 1,
           rx=8, dash="6 4" if changed else None)
    if changed:
        s.rect(x + PANEL_W - 112, top - 10, 100, 20, fill="acc", rx=10)
        s.text(x + PANEL_W - 62, top + 4, f"changed in v{version}", 11, "on-acc", "middle", 600)
    s.text(x + 16, top + 26, title, 13, weight=600)
    return x


def load_panel(s, v, version, kernel):
    """Column A: which addresses one warp reads in one load step."""
    top = ROWS[kernel]
    tile = "K / V" if kernel == "fwd" else "Q / dO"
    x = panel_frame(s, v, version, "A", top, f"A · Load {tile} tile (HBM → shared)")
    gx, gy, cs = x + 20, top + 44, 15
    for r in range(8):
        for col in range(8):
            hot = (r == 0) if v["contig"] else (col == 0)
            s.rect(gx + col * (cs + 1), gy + r * (cs + 1), cs, cs, fill="acc" if hot else "cell")
    s.text(gx, top + 194, f"{tile.replace(' ', '')} tile in HBM: 32 rows × 32 floats,", 11, "muted")
    s.text(gx, top + 208, "stored row after row (8 × 8 shown)", 11, "muted")
    s.rect(gx, top + 236, 11, 11, fill="acc")
    s.text(gx + 18, top + 246, "addresses one warp reads in one load step", 11, "muted")

    mat = "K" if kernel == "fwd" else "Q"
    if v["contig"]:
        lines = [("one load step:", "muted"), (f"lane j reads {mat}[base + j]", "fg", True),
                 ("→ 32 consecutive floats", "fg"), ("→ 1 × 128 B transaction", "acc"), None]
        lines += ([("each warp loads its own", "fg"), ("tile, 32 steps", "fg")] if kernel == "fwd"
                  else [("all 128 threads load", "fg"), ("the shared tile, 8 steps", "fg")])
    else:
        lines = [("one load step:", "muted"), (f"lane r reads {mat}[r][t]", "fg", True),
                 ("→ 32 addresses, 128 B apart", "fg"), ("→ 32 memory transactions", "fg"), None]
        if v["warps"] == 1:
            lines += [("loaders: 32 threads", "fg"), ("(the block's only warp)", "muted")]
        elif kernel == "fwd":
            lines += [("each warp loads its own", "fg"), ("tile, one row per lane", "muted")]
        else:
            lines += [("loaders: warp 0 only;", "fg"), ("warps 1–3 wait at the barrier", "muted")]
    ax, ay = x + 168, top + 52
    for item in lines:
        if item:
            s.text(ax, ay, item[0], 12, item[1], mono=len(item) > 2)
        ay += 18


def work_panel(s, v, version, kernel):
    """Column B: which warp handles which tiles / rows."""
    top = ROWS[kernel]
    if kernel == "fwd":
        title, item, unit = "B · Split 32 query rows × all K/V tiles", "K/V tile", "query rows"
    else:
        title, item, unit = "B · Split 32 keys × all query rows", "row", "keys"
    x = panel_frame(s, v, version, "B", top, title)
    rx0, ry0, rw, rh, gap = x + 16, top + 44, 96, 14, 4
    warps = v["warps"]
    bx = x + 212
    boxes = [(bx, top + 88, 40)] if warps == 1 else [(bx, top + 44 + w * 36, 28) for w in range(4)]
    for i in range(8):
        w = i % warps
        y = ry0 + i * (rh + gap)
        s.rect(rx0, y, rw, rh, fill=f"w{w}", fill_opacity=0.22, stroke=f"w{w}", rx=2)
        s.text(rx0 + 6, y + 11, f"{item} {i}", 10.5, mono=True)
        bxw, by, bh = boxes[w]
        s.line(rx0 + rw, y + rh / 2, bxw, by + bh / 2, f"w{w}")
    s.text(rx0, top + 200, f"⋮  ({'one tile per 32 keys' if kernel == 'fwd' else '32 rows per Q tile'})",
           11, "muted")
    for w, (bxw, by, bh) in enumerate(boxes):
        s.rect(bxw, by, 128, bh, fill=f"w{w}", fill_opacity=0.15, stroke=f"w{w}", sw=1.5, rx=4)
        if warps == 1:
            s.text(bxw + 64, by + 17, "warp 0", 12, anchor="middle", weight=600)
            s.text(bxw + 64, by + 32, f"32 lanes = 32 {unit}", 10.5, "muted", "middle")
        else:
            s.text(bxw + 64, by + 18, f"warp {w} · 32 {unit}", 11, anchor="middle", weight=600)

    if kernel == "fwd":
        notes = ([("one warp walks every K/V tile in order", "fg"),
                  ("32 threads per block → low occupancy", "fg")] if warps == 1 else
                 [("warp w takes tiles w, w+4, …; same 32 rows", "fg"),
                  ("4 partial (m, l, O) merged in smem → O, lse", "fg")])
    else:
        notes = ([("each thread loops over all 32 rows", "fg"),
                  ("32 threads per block → low occupancy", "fg")] if warps == 1 else
                 [("warp w takes rows w, w+4, w+8, …", "fg"),
                  ("dK, dV partials of 4 warps summed in smem", "fg")])
        notes.append(("dQ: atomicAdd to HBM for every (key, row) pair", "muted"))
    for k, (t, col) in enumerate(notes):
        s.text(rx0, top + 224 + k * 17, t, 11.5, col)


def figure(version, color):
    v = VERSIONS[version]
    s = Svg(color)
    s.text(20, 28, f"{v['title']}", 18, weight=600)
    s.text(20, 48, "causal FP32 · D = 32 · A = how a tile reaches shared memory · "
                   "B = how a block's work is split across warps", 12, "muted")
    s.text(20, ROWS["fwd"] - 16, "Forward kernel · one block = one tile of 32 query rows, loops over K/V tiles",
           12.5, weight=600)
    s.text(20, ROWS["bwd"] - 16, "Backward kernel · one block = one tile of 32 keys, loops over Q / dO tiles",
           12.5, weight=600)
    for kernel in ("fwd", "bwd"):
        load_panel(s, v, version, kernel)
        work_panel(s, v, version, kernel)

    label = {
        1: "v1: one warp per block in both kernels; each lane copies a whole row when loading a tile.",
        2: "v2: four warps per block. Forward warps split the K/V tiles and merge their softmax states; "
           "backward warps split the query rows and sum their dK, dV. Loading is unchanged.",
        3: "v3: coalesced tile loads in both kernels, so one warp read is one 128-byte transaction.",
    }[version]
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" '
            f'aria-label="{label}">' + "".join(s.parts) + "</svg>"), label


PAGE = """<title>FlashAttention Kernel Versions</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;600&family=IBM+Plex+Mono&display=swap">
<style>
/* layout: one column of full-width figures, each with its measured result underneath */
:root {
  --bg: #f7f8fa; --fg: #1d2330; --muted: #6b7489; --cell: #e3e8ef; --acc: #d8364d; --on-acc: #ffffff;
  --w0: #3b6fd8; --w1: #12a37f; --w2: #c98d00; --w3: #8a4fd1; --panel: #ffffff; --line: #dde2ea;
  --sans: "IBM Plex Sans", Inter, system-ui, sans-serif; --mono: "IBM Plex Mono", Menlo, monospace;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #12151b; --fg: #e6e9ef; --muted: #98a1b3; --cell: #272d39; --acc: #ff6b7f; --on-acc: #12151b;
  --w0: #6c96f0; --w1: #3cc79f; --w2: #e8b53a; --w3: #b183ec; --panel: #191d25; --line: #2b313d; color-scheme: dark } }
:root[data-theme="dark"] {
  --bg: #12151b; --fg: #e6e9ef; --muted: #98a1b3; --cell: #272d39; --acc: #ff6b7f; --on-acc: #12151b;
  --w0: #6c96f0; --w1: #3cc79f; --w2: #e8b53a; --w3: #b183ec; --panel: #191d25; --line: #2b313d; color-scheme: dark }
body { background: var(--bg); color: var(--fg); font-family: var(--sans); font-size: 15px; line-height: 1.55;
  padding-block: 32px 48px; padding-left: max(16px, env(safe-area-inset-left, 0px));
  padding-right: max(16px, env(safe-area-inset-right, 0px)); }
main { max-width: 860px; margin: 0 auto; display: grid; gap: 28px; }
h1 { font-size: 1.6rem; margin: 0; text-wrap: balance; }
.lede { margin: 6px 0 0; color: var(--muted); max-width: 65ch; }
figure { margin: 0; background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 16px; }
.svgwrap { overflow-x: auto; }
figure svg { display: block; width: 100%; min-width: 560px; height: auto; }
figcaption { margin-top: 10px; display: grid; gap: 4px; }
figcaption .what { margin: 0; }
figcaption .num { margin: 0; font-family: var(--mono); font-size: 13px; color: var(--muted);
  font-variant-numeric: tabular-nums; }
.files { color: var(--muted); font-size: 13px; }
code { font-family: var(--mono); font-size: 0.92em; }
</style>
<main>
  <header>
    <h1>FlashAttention kernels: v1 → v3</h1>
    <p class="lede">Each version applies one technique to both kernels. Rows are the forward and backward
    kernel; column <b>A</b> is how a tile moves from HBM into shared memory, column <b>B</b> is how a block's
    work is split across warps. Outlined panels changed from the previous version.
    A100, causal FP32, B=1 H=8 D=32.</p>
  </header>
  __FIGURES__
  <p class="files">Poster-ready SVGs: <code>poster/figures/kernel_v1.svg</code>, <code>kernel_v2.svg</code>,
  <code>kernel_v3.svg</code>. Regenerate with <code>python poster/make_kernel_figures.py</code>.</p>
</main>
"""

RESULTS = {
    1: "fwd 0.565 / 3.681 ms · bwd 7.106 / 62.361 ms   (L = 1024 / 4096)",
    2: "fwd 0.494 / 3.367 ms (−12% / −9%) · bwd 5.972 / 62.905 ms (−16% / +1%)",
    3: "fwd 0.223 / 1.265 ms (−60% / −66%) · bwd 5.806 / 62.325 ms (−18% / 0%)",
}


def figure_v4(color):
    """v4: how one row of dQ is written by the backward kernel, before vs after."""
    w, h = 760, 362
    s = Svg(color)
    s.text(20, 28, "v4-dq-reduce", 18, weight=600)
    s.text(20, 48, "backward kernel only · one warp = 32 keys (one per lane) · writing dQ for one query row i",
           12, "muted")
    lane_y = [96 + 22 * j for j in range(8)]  # 8 of the 32 lanes are drawn

    # left panel: every lane atomically adds into the same address
    s.rect(16, 66, 356, 284, stroke="muted", rx=8)
    s.text(32, 88, "v1–v3: 32 lanes → the same address", 13, weight=600)
    for j, y in enumerate(lane_y):
        s.rect(32, y, 64, 16, fill="w0", fill_opacity=0.18, stroke="w0", rx=2)
        s.text(38, y + 12, f"lane {j}", 10.5, mono=True)
        s.line(96, y + 8, 236, 172, "acc", 1.2)
    s.rect(236, 158, 100, 28, fill="acc", fill_opacity=0.15, stroke="acc", sw=2, rx=4)
    s.text(286, 177, "dq[i][d]", 12, anchor="middle", mono=True)
    s.text(32, lane_y[-1] + 34, "⋮  (32 lanes per warp)", 11, "muted")
    s.text(32, 322, "32 atomicAdds per (i, d), queued in L2;", 11.5)
    s.text(32, 338, "1024 per row → 3.22 G L2 atomic sectors", 11.5, "acc")

    # right panel: butterfly sum in registers, then lane d writes column d
    s.rect(388, 66, 356, 284, stroke="acc", sw=2, rx=8, dash="6 4")
    s.rect(388 + 356 - 112, 56, 100, 20, fill="acc", rx=10)
    s.text(388 + 356 - 62, 70, "changed in v4", 11, "on-acc", "middle", 600)
    s.text(404, 88, "v4: sum in registers, then 1 write each", 13, weight=600)
    cols = [404, 456, 508, 560]
    for r, offset in enumerate((4, 2, 1)):
        for j, y in enumerate(lane_y):
            s.line(cols[r], y + 8, cols[r + 1], lane_y[j ^ offset] + 8, "w0", 0.9)
            s.line(cols[r], y + 8, cols[r + 1], y + 8, "w0", 0.9)
    for c in cols:
        for y in lane_y:
            s.rect(c - 3, y + 5, 6, 6, fill="w0", rx=3)
    for k, (c0, c1) in enumerate(zip(cols, cols[1:])):
        s.text((c0 + c1) / 2, lane_y[-1] + 34, f"xor {(4, 2, 1)[k]}", 11, "muted", "middle")
    s.text(404, lane_y[-1] + 52, "(8 lanes drawn; a full warp uses xor 16, 8, 4, 2, 1)", 10.5, "muted")
    for j, y in enumerate(lane_y):
        s.line(563, y + 8, 640, y + 8, "w1", 1.4)
        s.rect(640, y, 88, 16, fill="w1", fill_opacity=0.18, stroke="w1", rx=2)
        s.text(646, y + 12, f"dq[i][{j}]", 10.5, mono=True)
    s.text(404, 322, "5 × __shfl_xor_sync, then lane d → dq[i][d]:", 11.5)
    s.text(404, 338, "32 atomics per row, one instruction → 12.7 M sectors", 11.5, "w1")
    label = ("v4: the warp sums its 32 dQ contributions with shuffles, then lane d writes column d, "
             "instead of 32 lanes atomically adding into one address.")
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" '
            f'aria-label="{label}">' + "".join(s.parts) + "</svg>"), label


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--page", help="also write an HTML preview page to this path")
    args = parser.parse_args()

    out = pathlib.Path(__file__).parent / "figures"
    out.mkdir(exist_ok=True)
    for version in VERSIONS:
        svg, _ = figure(version, lambda name: FILE_COLORS[name])
        (out / f"kernel_v{version}.svg").write_text(svg + "\n")
        print(f"wrote {out / f'kernel_v{version}.svg'}")
    svg, _ = figure_v4(lambda name: FILE_COLORS[name])
    (out / "kernel_v4.svg").write_text(svg + "\n")
    print(f"wrote {out / 'kernel_v4.svg'}")

    if args.page:
        blocks = []
        for version in VERSIONS:
            svg, label = figure(version, lambda name: f"var(--{name})")
            blocks.append(f'<figure><div class="svgwrap">{svg}</div><figcaption>'
                          f'<p class="what">{label}</p><p class="num">{RESULTS[version]}</p>'
                          f'</figcaption></figure>')
        pathlib.Path(args.page).write_text(PAGE.replace("__FIGURES__", "\n  ".join(blocks)))
        print(f"wrote {args.page}")


if __name__ == "__main__":
    main()
