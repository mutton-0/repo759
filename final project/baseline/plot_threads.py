"""OpenMP thread scaling from the "thread scaling" section of run_compare.sh.

  python plot_threads.py compare-*.out [--out compare]

Takes the best time of the repeated runs for every thread count and writes
<out>_threads.pdf (time and speedup against threads).
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    args = sys.argv[1:]
    out = "compare"
    if "--out" in args:
        i = args.index("--out")
        out = args[i + 1]
        del args[i:i + 2]
    best, size = {}, None  # version -> threads -> ms
    for fn in args:
        on, threads = False, None
        for line in open(fn):
            if line.startswith("## "):
                on = line.startswith("## thread scaling")
            elif on and line.startswith("version cpu_"):
                threads = int(line.split()[-1])
            elif on and line.startswith("csv,cpu_"):
                p = line.strip().split(",")
                if p[11] == "PASS":
                    size = (int(p[3]), int(p[4]))
                    b = best.setdefault(p[1], {})
                    b[threads] = min(float(p[8]), b.get(threads, 1e30))
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.4, 3.6))
    ts = []
    for name, res in best.items():
        ts = sorted(res)
        speedup = [res[ts[0]] / res[t] for t in ts]
        a.plot(ts, [res[t] for t in ts], "o-", label=name)
        b.plot(ts, speedup, "o-", label=name)
        print(name, "threads", ts, "ms", [round(res[t], 2) for t in ts], "speedup", [round(x, 2) for x in speedup])
    b.plot(ts, [t / ts[0] for t in ts], "--", color="gray", label="ideal")
    a.set_ylabel("time (ms)")
    a.set_yscale("log")
    b.set_ylabel("speedup vs 1 thread")
    for ax in (a, b):
        ax.set_xlabel("OpenMP threads")
        ax.set_xticks(ts)
        ax.grid(True, alpha=.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"N = {size[0]}, d = {size[1]}")
    fig.tight_layout()
    fig.savefig(f"{out}_threads.pdf")


if __name__ == "__main__":
    main()
