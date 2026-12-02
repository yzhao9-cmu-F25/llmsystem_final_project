"""Merge repeated benchmark runs into one result file (per-cell median).

    python -m project.median_results results/v4-dq-reduce-a100.json results/v4-dq-reduce-a100-r*.json

The output has the same schema as benchmark_minitorch_flash --out, plus meta.runs (how many
files were merged) and per-cell "fwd_runs" / "bwd_runs" with the individual values.
A cell is "ok" only if it was ok in every run. All inputs must have the same kernel_md5.
"""

import json
import sys
from statistics import median


def main(out_path, paths):
    runs = [json.load(open(p)) for p in paths]
    md5s = {r["meta"]["kernel_md5"] for r in runs}
    if len(md5s) != 1:
        raise SystemExit(f"inputs come from different kernels: {sorted(md5s)}")

    cells = {}
    for run in runs:
        for rec in run["results"]:
            cells.setdefault((rec["mode"], rec["length"]), []).append(rec)

    merged = []
    for (mode, length), recs in sorted(cells.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        if len(recs) == len(runs) and all(r["status"] == "ok" for r in recs):
            merged.append({
                "length": length, "mode": mode, "status": "ok",
                "fwd": median(r["fwd"] for r in recs), "bwd": median(r["bwd"] for r in recs),
                "mem_mb": median(r["mem_mb"] for r in recs), "mem_where": recs[0]["mem_where"],
                "fwd_runs": [r["fwd"] for r in recs], "bwd_runs": [r["bwd"] for r in recs],
            })
        else:
            bad = next(r for r in recs if r["status"] != "ok") if any(r["status"] != "ok" for r in recs) else recs[0]
            merged.append({"length": length, "mode": mode, "status": bad["status"],
                           "error": bad.get("error", f"present in {len(recs)} of {len(runs)} runs")})

    meta = dict(runs[0]["meta"])
    meta["runs"] = len(runs)
    meta["label"] = meta["label"].rsplit("-r", 1)[0]
    meta["date"] = max(r["meta"]["date"] for r in runs)
    with open(out_path, "w") as f:
        f.write(json.dumps({"meta": meta, "results": merged}, indent=2) + "\n")
    print(f"wrote {out_path} (median of {len(runs)} runs)")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2:])
