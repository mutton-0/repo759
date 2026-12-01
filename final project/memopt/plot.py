"""Figures and markdown tables from the output of run_euler.sh.

  python plot.py memopt-<jobid>.out [--out figures]

Reads the "csv,..." lines (format of main.cu) and writes
  ladder.png   time of each stage per version, N = 4096, d = 64
  prefill.png  GFLOP/s vs N (Nq = Nk = N), one panel per d
  decode.png   time vs Nk for Nq = 1, one panel per d
and prints the tables used in README.md. Failed rows are skipped.
"""
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# one fixed color per version, so a version keeps its color in every figure
VERSIONS = ["v0", "v1", "v2a", "v2b", "v3", "v4", "v5", "v6"]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300",
          "#6250d6", "#e34948"]
STAGES = [("qk", "#2a78d6"), ("softmax", "#eb6834"), ("pv", "#1baf7a")]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 200,
})


def read(files):
    """Best time of every (version, Nq, Nk, d) and the GPU name. All files
    must come from the same GPU model (Euler has two, see README)."""
    rows, gpus = {}, set()
    for fn in files:
        for line in open(fn):
            if line.startswith("gpu "):
                gpus.add(line.split("  ")[0][4:])
            p = line.strip().split(",")
            if p[0] != "csv" or len(p) < 12 or p[11] != "PASS":
                continue
            key = (p[1], int(p[2]), int(p[3]), int(p[4]))  # version Nq Nk d
            r = dict(zip(["qk", "softmax", "pv", "total", "gflops"],
                         map(float, p[5:10])))
            if key not in rows or r["total"] < rows[key]["total"]:
                rows[key] = r  # best over repeated runs
    if len(gpus) > 1:
        sys.exit("files come from different GPUs: " + ", ".join(sorted(gpus)))
    return rows, gpus.pop() if gpus else ""


def versions_in(rows):
    seen = {k[0] for k in rows}
    return [v for v in VERSIONS if v in seen]


def color(v):
    return COLORS[VERSIONS.index(v)]


def label_gpu(fig, gpu):
    fig.text(0.99, 0.01, gpu, ha="right", va="bottom", fontsize=7,
             color=MUTED)


def ladder(rows, out, gpu, N=4096, d=64):
    vs = [v for v in versions_in(rows) if (v, N, N, d) in rows]
    if not vs:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    bottom = [0.0] * len(vs)
    for stage, c in STAGES:
        h = [rows[(v, N, N, d)][stage] for v in vs]
        ax.bar(vs, h, bottom=bottom, color=c, width=0.6, label=stage,
               edgecolor="white", linewidth=1)
        bottom = [b + x for b, x in zip(bottom, h)]
    t0 = rows[(vs[0], N, N, d)]["total"]
    for i, v in enumerate(vs):
        t = rows[(v, N, N, d)]["total"]
        ax.annotate(f"{t:.2f} ms\n{t0 / t:.1f}x", (i, t), ha="center",
                    va="bottom", fontsize=8, color=INK,
                    xytext=(0, 2), textcoords="offset points")
    ax.set_ylim(0, max(bottom) * 1.18)
    ax.set_ylabel("time (ms)")
    ax.set_title(f"Time per stage, N = {N}, d = {d} (speedup vs {vs[0]})",
                 color=INK)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    fig.tight_layout()
    label_gpu(fig, gpu)
    fig.savefig(f"{out}/ladder.png")


def panels(rows, out, gpu, name, decode):
    ds = sorted({k[3] for k in rows})
    fig, axes = plt.subplots(1, len(ds), figsize=(5.0 * len(ds), 3.8),
                             squeeze=False)
    for ax, d in zip(axes[0], ds):
        for v in versions_in(rows):
            pts = sorted((k[2], r) for k, r in rows.items()
                         if k[0] == v and k[3] == d
                         and (k[1] == 1) == decode and (decode or k[1] == k[2]))
            if not pts:
                continue
            x = [p[0] for p in pts]
            y = [p[1]["total"] if decode else p[1]["gflops"] for p in pts]
            ax.plot(x, y, "o-", color=color(v), lw=2, ms=5, label=v)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        if decode:
            ax.set_xlabel("Nk (keys), Nq = 1")
            ax.set_ylabel("total time (ms)")
            ax.set_title(f"Decoding, d = {d}", color=INK)
        else:
            ax.set_xlabel("N (Nq = Nk = N)")
            ax.set_ylabel("GFLOP/s")
            ax.set_title(f"Prefill, d = {d}", color=INK)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels))
    fig.tight_layout(rect=(0, 0.02, 1, 0.92))
    label_gpu(fig, gpu)
    fig.savefig(f"{out}/{name}.png")


def table(rows, d, decode):
    vs = versions_in(rows)
    xs = sorted({k[2] for k in rows if k[3] == d and (k[1] == 1) == decode
                 and (decode or k[1] == k[2])})
    head = "Nk" if decode else "N"
    print(f"\n{'decoding (Nq = 1)' if decode else 'prefill'}, d = {d}, "
          f"total ms")
    print(f"| {head} | " + " | ".join(vs) + " |")
    print("|---" * (len(vs) + 1) + "|")
    for x in xs:
        nq = 1 if decode else x
        cells = [f"{rows[(v, nq, x, d)]['total']:.3f}"
                 if (v, nq, x, d) in rows else "-" for v in vs]
        print(f"| {x} | " + " | ".join(cells) + " |")


def main():
    args = sys.argv[1:]
    out = "figures"
    if "--out" in args:
        i = args.index("--out")
        out = args[i + 1]
        del args[i:i + 2]
    rows, gpu = read(args)
    if not rows:
        sys.exit("no PASS csv lines found")
    os.makedirs(out, exist_ok=True)
    print(gpu)
    ladder(rows, out, gpu)
    panels(rows, out, gpu, "prefill", decode=False)
    panels(rows, out, gpu, "decode", decode=True)
    for d in sorted({k[3] for k in rows}):
        table(rows, d, decode=False)
        table(rows, d, decode=True)
    print(f"\nwrote {out}/ladder.png, prefill.png, decode.png")


if __name__ == "__main__":
    main()
