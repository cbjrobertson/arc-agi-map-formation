"""Figures for README.md, from results/learning_rate.json (run src/learning_rate.py first)."""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"); F = f"{R}/figures"
os.makedirs(F, exist_ok=True)
d = json.load(open(f"{R}/learning_rate.json")); C = np.array(d["bin_centres"])
M = [("qwen35_27b", "Qwen3.5-27B", "#257de0"), ("qwen38_27b", "Qwen3.8-27B", "#f47230")]
TXT2, GRID = "#666666", "#e5e5e5"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": TXT2, "xtick.color": TXT2, "ytick.color": TXT2})

# Figure 1: in-context learning curves (KL to the ideal predictor over context)
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9))
for ax, proc in zip(axes, ("Wing", "Arch")):
    k = d["kl"][proc]
    for t, lab, col in M:
        r = k[t]
        ax.fill_between(C, r["binned_min"], r["binned_max"], color=col, alpha=0.15, lw=0)
        ax.plot(C, r["binned_mean"], color=col, lw=2, label=f"{lab} (slope {r['slope']:.2f})")
    ax.plot(C, k["binned_2symbol_memory"], color="#999999", lw=1, ls="--")
    ax.text(C[-1], k["binned_2symbol_memory"][-1] * 1.08, "2-symbol memory", color=TXT2, fontsize=7, ha="right")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_title(f"{proc}", fontsize=10); ax.set_xlabel("token position in context")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
axes[0].set_ylabel("KL to ideal predictor, nats (log)")
fig.suptitle("In-context learning curves: line = mean of 8 sequences, band = range across sequences", fontsize=9, color=TXT2)
fig.tight_layout(); fig.savefig(f"{F}/fig1_learning_curves.png", dpi=200); plt.close(fig)

# Figure 2: belief-map formation and prediction over context (Arch; windows from 300 tokens)
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.7))
for t, lab, col in M:
    ws = d["map"][t]["Arch"][1:]
    x = [np.sqrt(w["window"][0] * w["window"][1]) for w in ws]
    lo = [w["delta_ntp_fold_range"][0] for w in ws]; hi = [w["delta_ntp_fold_range"][1] for w in ws]
    axes[0].fill_between(x, lo, hi, color=col, alpha=0.15, lw=0)
    axes[0].plot(x, [w["delta_ntp"] for w in ws], color=col, lw=2, marker="o", ms=4, label=lab)
    axes[1].plot(x, [w["kl_restr"] for w in ws], color=col, lw=2, marker="o", ms=4, label=lab)
axes[0].axhline(0, color="#999999", lw=0.8)
axes[0].set_ylabel("ΔR²_NTP (belief decoded beyond\nthe exact next-token probabilities)")
axes[0].set_title("a. Belief map in the residual stream", fontsize=10)
axes[1].set_yscale("log"); axes[1].set_ylabel("KL to ideal predictor, nats (log)")
axes[1].set_title("b. Prediction", fontsize=10)
for ax in axes:
    ax.set_xscale("log"); ax.set_xlabel("token position (window centre)"); ax.grid(axis="y", color=GRID, lw=0.6)
axes[0].legend(frameon=False, fontsize=8)
fig.suptitle("Arch process, per context window (band in a = range over 8 held-out sequences)", fontsize=9, color=TXT2)
fig.tight_layout(); fig.savefig(f"{F}/fig2_map_and_prediction.png", dpi=200); plt.close(fig)

# Figure 3: relative learning rate and ARC-AGI-3 levels
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2), gridspec_kw={"width_ratios": [1.3, 1]})
for j, proc in enumerate(("Wing", "Arch")):
    for i, (t, lab, col) in enumerate(M):
        r = d["kl"][proc][t]; y = j * 3 + i
        axes[0].plot(r["slope_ci95"], [y, y], color=col, lw=2)
        axes[0].plot(r["slope"], y, "o", color=col, ms=7)
axes[0].set_yticks([0, 1, 3, 4]); axes[0].set_yticklabels(["Wing · Qwen3.5-27B", "Wing · Qwen3.8-27B", "Arch · Qwen3.5-27B", "Arch · Qwen3.8-27B"])
axes[0].set_xlabel("KL learning rate (−slope of log KL vs log t), 95% CI"); axes[0].invert_yaxis()
axes[0].grid(axis="x", color=GRID, lw=0.6); axes[0].set_title("a. In-context learning rate", fontsize=10)
for i, (t, lab, col) in enumerate(M):
    lv = [int(x["levels_completed"]) for x in d["arc"][t]]
    axes[1].plot(np.full(len(lv), i) + np.array([-0.08, 0, 0.08][:len(lv)]), lv, "o", color=col, ms=8)
    axes[1].plot([i - 0.2, i + 0.2], [np.mean(lv)] * 2, color=col, lw=2)
axes[1].set_xticks([0, 1]); axes[1].set_xticklabels([lab for _, lab, _ in M]); axes[1].set_xlim(-0.6, 1.6)
axes[1].set_ylim(-0.3, 8); axes[1].set_ylabel("levels completed (of 8)")
axes[1].set_title("b. ARC-AGI-3 sb26, levels per seed", fontsize=10); axes[1].grid(axis="y", color=GRID, lw=0.6)
fig.tight_layout(); fig.savefig(f"{F}/fig3_rate_and_arc.png", dpi=200); plt.close(fig)
print("figures written")
