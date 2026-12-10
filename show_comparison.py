"""Side-by-side comparison of AdaptiveDT and the baselines.
Reads results/summary_adaptive.csv (written by run_experiments_adaptive.py)
and prints a table, saves results/comparison_table.csv and results/comparison_chart.png."""
import pandas as pd
import matplotlib.pyplot as plt

SRC = "results/summary_adaptive.csv"
ORDER = ["AdaptiveDT", "DT", "Threshold", "Greedy"]
REGIMES = ["steady", "diurnal", "bursty"]

def main(show=True):
    d = pd.read_csv(SRC)
    d = d[d["allocator"].isin(ORDER)]
    g = (d.groupby(["regime", "allocator"])
           .agg(sla_pct=("sla_rate", lambda s: 100 * s.mean()),
                completion_pct=("comp_rate", lambda s: 100 * s.mean()),
                avg_rt_s=("avg_rt", "mean"), trials=("seed", "count"))
           .round(1).reset_index())
    g["allocator"] = pd.Categorical(g["allocator"], ORDER, ordered=True)
    g["regime"] = pd.Categorical(g["regime"], REGIMES, ordered=True)
    g = g.sort_values(["regime", "allocator"])
    g.to_csv("results/comparison_table.csv", index=False)

    for reg in REGIMES:
        print(f"\n=== {reg.upper()} (mean over {int(g[g.regime==reg].trials.iloc[0])} seeds) ===")
        print(f"{'Allocator':<12}{'SLA viol %':>12}{'Completed %':>14}{'Avg RT (s)':>12}")
        for _, r in g[g.regime == reg].iterrows():
            print(f"{r.allocator:<12}{r.sla_pct:>12.1f}{r.completion_pct:>14.1f}{r.avg_rt_s:>12.1f}")

    colors = {"AdaptiveDT": "#1f6feb", "DT": "#8b949e", "Threshold": "#d29922", "Greedy": "#bf4b8a"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, col, title in [(axes[0], "sla_pct", "SLA violations (%) - lower is better"),
                           (axes[1], "completion_pct", "Tasks completed (%)")]:
        w = 0.2
        for i, a in enumerate(ORDER):
            vals = [g[(g.regime == r) & (g.allocator == a)][col].iloc[0] for r in REGIMES]
            xs = [j + (i - 1.5) * w for j in range(3)]
            bars = ax.bar(xs, vals, w, label=a, color=colors[a])
            for x, v in zip(xs, vals):
                ax.text(x, v + 0.8, f"{v:.0f}", ha="center", fontsize=8)
        ax.set_xticks(range(3)); ax.set_xticklabels([r.capitalize() for r in REGIMES])
        ax.set_title(title); ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.suptitle("AdaptiveDT vs baselines - Alibaba trace, 5 seeds x 3 regimes", y=1.02)
    fig.tight_layout()
    fig.savefig("results/comparison_chart.png", dpi=160, bbox_inches="tight")
    print("\nSaved results/comparison_table.csv and results/comparison_chart.png")
    if show:
        try:
            plt.show()
        except Exception as e:
            print("(could not open chart window:", e, ")")


if __name__ == "__main__":
    import sys
    main(show="--no-show" not in sys.argv)
