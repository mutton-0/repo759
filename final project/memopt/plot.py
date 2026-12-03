"""Figures and markdown tables from the output of run_euler.sh.

  python plot.py memopt-<jobid>.out [--out figures]

Reads the "csv,..." lines (format of main.cu) and writes
  ladder.png   time of each stage per version, N = 4096, d = 64
  prefill.png  GFLOP/s vs N (Nq = Nk = N), one panel per d
  decode.png   time vs Nk for Nq = 1, one panel per d
  roofline.png GFLOP/s at N = 4096 against the roofline of the GPU
  regblock.png prefill GFLOP/s of the register-tile sizes of v4
and prints the tables used in README.md. Failed rows are skipped.
"""
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# all versions, in ladder order (bars and tables)
VERSIONS = ["v0", "v1", "v2a", "v2b", "v3", "v4a", "v4b", "v4c", "v4m", "v6"]
# versions of the line charts and the roofline, one fixed color each
LINES = ["v0", "v1", "v2a", "v2b", "v3", "v4m", "v6"]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300",
          "#6250d6"]
# register-tile sizes of v4 (ordered): one blue ramp, darker = larger tile
TILES = {"v4a": "#86b6ef", "v4b": "#2a78d6", "v4c": "#104281"}
STAGES = [("qk", "#2a78d6"), ("softmax", "#eb6834"), ("pv", "#1baf7a")]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 200,
})


def read(files):
    """Best time of every (version, Nq, Nk, d), the GPU name and its limits
    (lines of ./memopt info and the clock summary of run_euler.sh). All
    files must come from the same GPU model (Euler has two, see README)."""
    rows, gpus, hw = {}, set(), {}
    for fn in files:
        for line in open(fn):
            w = line.split()
            if line.startswith("gpu "):
                gpus.add(line.split("  ")[0][4:])
                hw["clock"] = float(w[w.index("clock") + 1])
            elif line.startswith("peak_fp32_gflops"):
                hw["peak"], hw["bw"] = float(w[1]), float(w[3])
            elif line.startswith("busy_samples") and "max" in w:
                mhz = float(w[w.index("max") + 1])
                hw["max_mhz"] = max(hw.get("max_mhz", 0.0), mhz)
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
    return rows, gpus.pop() if gpus else "", hw


def versions_in(rows, order=VERSIONS):
    seen = {k[0] for k in rows}
    return [v for v in order if v in seen]


def color(v):
    return COLORS[LINES.index(v)] if v in LINES else TILES.get(v, MUTED)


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
        for v in versions_in(rows, LINES):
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


def roofline(rows, out, gpu, hw, N=4096):
    """Attention as three kernels must at least write S, read it back for
    softmax, write it again and read it for pv: 16 N^2 bytes, plus Q, K, V
    and O (16 N d). Its arithmetic intensity is 4 N^2 d over that, and the
    roof is min(peak, intensity * DRAM bandwidth)."""
    if "peak" not in hw:
        return
    mhz = hw.get("max_mhz", hw["clock"])
    peak = hw["peak"] * mhz / hw["clock"]  # FP32 peak at the measured clock
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    xs = [2 ** (i / 8) for i in range(0, 8 * 12 + 1)]
    ax.plot(xs, [min(peak, hw["bw"] * x) for x in xs], color=INK, lw=1.5)
    ax.text(1.1, hw["bw"] * 7, f"DRAM {hw['bw']:.0f} GB/s", color=MUTED,
            fontsize=8, ha="left", va="bottom")
    ax.text(N / 4 * 0.85, peak * 1.1, f"FP32 peak {peak / 1000:.1f} TFLOP/s "
            f"({mhz:.0f} MHz)", color=MUTED, fontsize=8, ha="right")
    ax.axvline(N / 4, color=MUTED, ls=":", lw=1)
    ax.text(N / 4 * 0.85, peak / 4, f"fused kernel (part D):\n"
            f"intensity ~ N/4 = {N // 4}", color=MUTED, fontsize=8,
            ha="right")
    print(f"\nroofline, N = {N}: version, d, intensity, GFLOP/s, % of roof")
    for d, marker in [(64, "o"), (128, "s")]:
        ai = 4.0 * N * N * d / (16.0 * N * N + 16.0 * N * d)
        vs = versions_in(rows, LINES)
        for i, v in enumerate(vs):
            if (v, N, N, d) not in rows:
                continue
            g = rows[(v, N, N, d)]["gflops"]
            # spread the versions a little sideways so they do not overlap
            x = ai * 1.06 ** (i - (len(vs) - 1) / 2)
            ax.plot(x, g, marker, color=color(v), ms=8, mec="white",
                    mew=1, label=v if d == 64 else None)
            roof = min(peak, hw["bw"] * ai)
            print(f"{v:4s} {d:4d} {ai:6.1f} {g:9.1f} {100 * g / roof:6.1f}")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("arithmetic intensity (FLOP / DRAM byte)")
    ax.set_ylabel("GFLOP/s")
    ax.set_title(f"Roofline, N = {N} (circles d = 64, squares d = 128)",
                 color=INK)
    ax.text(0.99, 0.02, "versions spread sideways for visibility",
            transform=ax.transAxes, ha="right", fontsize=7, color=MUTED)
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    fig.tight_layout()
    label_gpu(fig, gpu)
    fig.savefig(f"{out}/roofline.png")


def regblock(rows, out, gpu):
    ds = sorted({k[3] for k in rows})
    vs = versions_in(rows, ["v3"] + list(TILES))
    if len(vs) < 2:
        return
    names = {"v3": "v3 (1 output / thread)", "v4a": "v4a (2 x 2)",
             "v4b": "v4b (4 x 4)", "v4c": "v4c (8 x 8)"}
    fig, axes = plt.subplots(1, len(ds), figsize=(5.0 * len(ds), 3.8),
                             squeeze=False)
    for ax, d in zip(axes[0], ds):
        for v in vs:
            pts = sorted((k[2], r["gflops"]) for k, r in rows.items()
                         if k[0] == v and k[3] == d and k[1] == k[2])
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o",
                    color=color(v), lw=2, ms=5, label=names[v],
                    ls="--" if v == "v3" else "-")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("N (Nq = Nk = N)")
        ax.set_ylabel("GFLOP/s")
        ax.set_title(f"Register tile per thread, prefill, d = {d}",
                     color=INK)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels))
    fig.tight_layout(rect=(0, 0.02, 1, 0.92))
    label_gpu(fig, gpu)
    fig.savefig(f"{out}/regblock.png")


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
    rows, gpu, hw = read(args)
    if not rows:
        sys.exit("no PASS csv lines found")
    os.makedirs(out, exist_ok=True)
    print(gpu)
    ladder(rows, out, gpu)
    panels(rows, out, gpu, "prefill", decode=False)
    panels(rows, out, gpu, "decode", decode=True)
    roofline(rows, out, gpu, hw)
    regblock(rows, out, gpu)
    for d in sorted({k[3] for k in rows}):
        table(rows, d, decode=False)
        table(rows, d, decode=True)
    print(f"\nwrote {out}/ladder.png, prefill.png, decode.png, roofline.png,"
          " regblock.png")


if __name__ == "__main__":
    main()
