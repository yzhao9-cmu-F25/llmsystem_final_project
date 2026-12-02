"""Generate the backward-kernel illustrations for v1 / v2 / v3.

    python poster/make_kernel_figures.py                 # writes poster/figures/kernel_v*.svg
    python poster/make_kernel_figures.py --page out.html # also writes an HTML preview page

Every figure has the same two panels so versions can be compared side by side:
  A = how the Q / dO tile is loaded from HBM into shared memory
  B = how the 32 query rows of a tile are split across warps
The panel that changed relative to the previous version is outlined and tagged.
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

    def line(self, x1, y1, x2, y2, stroke, sw=1.2, marker=None):
        m = f' marker-end="url(#{marker})"' if marker else ""
        self.parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
                          f'style="stroke:{self.c(stroke)};stroke-width:{sw}"{m}/>')

    def text(self, x, y, s, size=12, fill="fg", anchor="start", weight=400, mono=False):
        s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        self.parts.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                          f'font-weight="{weight}" font-family="{MONO if mono else FONT}" '
                          f'style="fill:{self.c(fill)}">{s}</text>')


def figure(version, color, ids=""):
    v = VERSIONS[version]
    W, H = 760, 360
    s = Svg(color)
    arrow = f"arr{ids}{version}"
    s.parts.append(f'<defs><marker id="{arrow}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
                   f'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" '
                   f'style="fill:{color("muted")}"/></marker></defs>')

    s.text(20, 28, f"{v['title']}: backward kernel", 16, weight=600)
    s.text(20, 46, "one block = one K/V tile of 32 keys (one key per lane) · D = 32 · loop over query tiles",
           12, "muted")

    # ---- panels and "changed" badges ------------------------------------------------------
    for name, x in (("A", 16), ("B", 388)):
        changed = v["changed"] == name
        s.rect(x, 62, 356, 282, stroke="acc" if changed else "muted", sw=2 if changed else 1,
               rx=8, dash="6 4" if changed else None)
        if changed:
            s.rect(x + 356 - 112, 52, 100, 20, fill="acc", rx=10)
            s.text(x + 356 - 62, 66, f"changed in v{version}", 11, "on-acc", "middle", 600)

    # ---- panel A: load ------------------------------------------------------------------
    s.text(32, 88, "A · Load Q / dO tile (HBM → shared)", 13, weight=600)
    gx, gy, cs = 36, 104, 15
    for r in range(8):
        for col in range(8):
            hot = (r == 0) if v["contig"] else (col == 0)
            s.rect(gx + col * (cs + 1), gy + r * (cs + 1), cs, cs, fill="acc" if hot else "cell")
    s.text(gx, 250, "Q tile in HBM: 32 rows × 32 floats,", 11, "muted")
    s.text(gx, 264, "stored row after row (8 × 8 shown)", 11, "muted")
    s.rect(gx, 292, 11, 11, fill="acc")
    s.text(gx + 18, 302, "addresses one warp reads in one load step", 11, "muted")

    ax, ay = 184, 112
    if v["contig"]:
        lines = [("one load step:", "muted"), ("thread j reads Q[base + j]", "fg", True),
                 ("→ 32 consecutive floats", "fg"), ("→ 1 × 128 B transaction", "acc"),
                 None, ("loaders: all 128 threads,", "fg"), ("8 steps each", "fg")]
    else:
        lines = [("one load step:", "muted"), ("thread r reads Q[r][t]", "fg", True),
                 ("→ 32 addresses, 128 B apart", "fg"), ("→ 32 memory transactions", "fg"), None]
        lines += ([("loaders: 32 threads", "fg"), ("(the block's only warp)", "muted")] if v["warps"] == 1
                  else [("loaders: warp 0 only;", "fg"), ("warps 1–3 wait at the barrier", "muted")])
    for item in lines:
        if item:
            s.text(ax, ay, item[0], 12, item[1], mono=len(item) > 2)
        ay += 18

    # ---- panel B: compute ---------------------------------------------------------------
    s.text(404, 88, "B · Compute: 32 keys × 32 query rows", 13, weight=600)
    rx0, ry0, rw, rh, gap = 404, 104, 96, 14, 4
    warps = v["warps"]
    if warps == 1:
        boxes = [(600, 150, 40)]
    else:
        boxes = [(600, 104 + w * 38, 30) for w in range(4)]
    for i in range(8):
        w = i % warps
        y = ry0 + i * (rh + gap)
        s.rect(rx0, y, rw, rh, fill=f"w{w}", fill_opacity=0.22, stroke=f"w{w}", rx=2)
        s.text(rx0 + 6, y + 11, f"row {i}", 10.5, mono=True)
        bx, by, bh = boxes[w]
        s.line(rx0 + rw, y + rh / 2, bx, by + bh / 2, f"w{w}", 1.1)
    s.text(rx0, 262, "⋮  (32 rows per tile)", 11, "muted")
    for w, (bx, by, bh) in enumerate(boxes):
        s.rect(bx, by, 128, bh, fill=f"w{w}", fill_opacity=0.15, stroke=f"w{w}", sw=1.5, rx=4)
        if warps == 1:
            s.text(bx + 64, by + 17, "warp 0", 12, anchor="middle", weight=600)
            s.text(bx + 64, by + 32, "32 lanes = 32 keys", 11, "muted", "middle")
        else:
            s.text(bx + 64, by + 19, f"warp {w} · 32 lanes", 11.5, anchor="middle", weight=600)

    notes = ([("each thread loops over all 32 rows: 32 iterations", "fg"),
              ("32 threads per block → low occupancy", "fg")] if warps == 1 else
             [("warp w takes rows w, w+4, w+8, …: 8 iterations", "fg"),
              ("128 threads/block · dK, dV partials summed in smem", "fg")])
    notes.append(("dQ: atomicAdd to HBM for every (key, row) pair", "muted"))
    for k, (t, col) in enumerate(notes):
        s.text(404, 290 + k * 18, t, 11.5, col)

    label = {1: "v1: one warp per K/V tile; each thread reads a whole Q row, then loops over all 32 query rows.",
             2: "v2: four warps share the K/V tile and split the query rows round-robin; loading is unchanged.",
             3: "v3: all 128 threads load the Q/dO tile as one contiguous array, so each warp read is one 128-byte transaction."}
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" '
            f'aria-label="{label[version]}">' + "".join(s.parts) + "</svg>"), label[version]


PAGE = """<title>FlashAttention Backward Kernel Versions</title>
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
    <h1>FlashAttention backward kernel: v1 → v3</h1>
    <p class="lede">Same two panels in every figure: <b>A</b> is how one Q/dO tile moves from HBM into shared
    memory, <b>B</b> is how its 32 query rows are split across warps. The outlined panel is what changed
    from the previous version. V100, causal FP32, B=1 H=8 D=32.</p>
  </header>
  __FIGURES__
  <p class="files">Poster-ready SVGs: <code>poster/figures/kernel_v1.svg</code>, <code>kernel_v2.svg</code>,
  <code>kernel_v3.svg</code>. Regenerate with <code>python poster/make_kernel_figures.py</code>.</p>
</main>
"""

RESULTS = {
    1: "bwd 2.263 / 6.400 / 21.122 / 70.935 ms  at L = 512 / 1024 / 2048 / 4096",
    2: "bwd 2.010 / 5.147 / 19.543 / 64.855 ms  (−11% / −20% / −7% / −9% vs v1)",
    3: "bwd: not measured yet (remote instance offline)",
}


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

    if args.page:
        blocks = []
        for version in VERSIONS:
            svg, label = figure(version, lambda name: f"var(--{name})", ids="p")
            blocks.append(f'<figure><div class="svgwrap">{svg}</div><figcaption>'
                          f'<p class="what">{label}</p><p class="num">{RESULTS[version]}</p>'
                          f'</figcaption></figure>')
        pathlib.Path(args.page).write_text(PAGE.replace("__FIGURES__", "\n  ".join(blocks)))
        print(f"wrote {args.page}")


if __name__ == "__main__":
    main()
