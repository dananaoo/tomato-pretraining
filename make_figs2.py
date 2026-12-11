"""Figure 1 (test learning curves), Figure 4 dynamics (English) and the overfit figure in the team palette.
Usage: python make_figs2.py <logs_dir> <out_dir>"""
import os, sys
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

LOGS, OUT = sys.argv[1:3]
os.makedirs(OUT, exist_ok=True)
COL = {"small_cnn": "#1BAF7A", "resnet_scratch": "#EB6834", "resnet_pre": "#2A78D6"}
NAME = {"small_cnn": "Small CNN", "resnet_scratch": "ResNet18 Scratch", "resnet_pre": "ResNet18 Pretrained"}
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "savefig.dpi": 300})
FR = [1, 5, 10, 25, 100]

# ---- learning curves on test (Table 2)
T2 = {"small_cnn": [None, (0.915, .017), (0.966, .003), (0.975, .002), (0.985, .003)],
      "resnet_scratch": [(0.461, .093), (0.803, .007), (0.869, .010), (0.920, .011), (0.982, .001)],
      "resnet_pre": [(0.626, .109), (0.920, .006), (0.945, .005), (0.968, .003), (0.989, .003)]}
fig, ax = plt.subplots(figsize=(5.2, 3.4))
for m in ["resnet_scratch", "resnet_pre", "small_cnn"]:
    xs = [f for f, v in zip(FR, T2[m]) if v]; mu = np.array([v[0] for v in T2[m] if v]); sd = np.array([v[1] for v in T2[m] if v])
    ax.fill_between(xs, mu - sd, np.minimum(mu + sd, 1), color=COL[m], alpha=0.15, lw=0)
    ax.plot(xs, mu, marker="o", ms=4.5, lw=1.8, color=COL[m], label=NAME[m])
ax.set_xscale("log"); ax.set_xticks(FR); ax.set_xticklabels([f"{f}%" for f in FR]); ax.minorticks_off()
ax.set_xlabel("Training data used (log scale)"); ax.set_ylabel("Test macro-F1")
ax.set_ylim(0.3, 1.0); ax.grid(axis="y", alpha=0.3); ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="lower right", frameon=False)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_learning_curves_test.png", bbox_inches="tight"); plt.close()

# ---- training dynamics: Scratch vs Pretrained at 1/10/100%, 3 seeds
lg = lambda m, f, s: pd.read_csv(os.path.join(LOGS, f"{m}_frac{f}_seed{s}.csv"))
fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4), sharex="col")
for j, f in enumerate([1, 10, 100]):
    for m in ["resnet_scratch", "resnet_pre"]:
        for s in (0, 1, 2):
            d = lg(m, f, s)
            kw = dict(color=COL[m], lw=1.1, alpha=0.85, label=NAME[m] if (s == 0 and j == 0) else None)
            axes[0, j].plot(d.step, d.val_loss, **kw)
            axes[1, j].plot(d.step, d.val_macro_f1, **kw)
    axes[0, j].set_title(f"{f}% of training data")
    axes[1, j].set_xlabel("Training step")
    for a in axes[:, j]:
        a.grid(alpha=0.3); a.spines[["top", "right"]].set_visible(False)
axes[0, 0].set_ylabel("Validation loss"); axes[1, 0].set_ylabel("Validation macro-F1")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01))
plt.tight_layout(rect=(0, 0.04, 1, 1)); plt.savefig(f"{OUT}/fig_dynamics.png", bbox_inches="tight"); plt.close()

# ---- overfitting: train vs val loss at 10% and 25%, seed 0, three models
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
for ax, f in zip(axes, [10, 25]):
    for m in ["small_cnn", "resnet_scratch", "resnet_pre"]:
        d = lg(m, f, 0)
        ax.plot(d.step, d.train_loss, color=COL[m], ls="--", lw=1.0, alpha=0.8)
        ax.plot(d.step, d.val_loss, color=COL[m], lw=1.6, label=NAME[m])
        b = d.loc[d.val_loss.idxmin()]
        ax.plot(b.step, b.val_loss, "o", color=COL[m], ms=5, mec="white", zorder=5)
        off = {("resnet_scratch", 10): (4, 6), ("resnet_scratch", 25): (4, 6), ("resnet_pre", 25): (-14, -15), ("resnet_pre", 10): (4, -13)}.get((m, f), (4, -12))
        ax.annotate(f"{b.val_loss:.3f}", (b.step, b.val_loss), xytext=off, textcoords="offset points",
                    color=COL[m], fontsize=7.5, fontweight="bold")
    ax.set_yscale("log"); ax.set_xlim(0, 6100)
    ax.set_title(f"{f}% of training data ({'1,274' if f == 10 else '3,178'} images), seed 0")
    ax.set_xlabel("Training step"); ax.grid(axis="y", alpha=0.3); ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Weighted cross-entropy (log scale)")
h, l = axes[0].get_legend_handles_labels()
h += [plt.Line2D([], [], color="gray", lw=1.6), plt.Line2D([], [], color="gray", ls="--", lw=1.0),
      plt.Line2D([], [], color="gray", marker="o", ls="", mec="white")]
l += ["validation loss", "training loss", "kept checkpoint"]
fig.legend(h, l, loc="lower center", ncol=6, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.02))
plt.tight_layout(rect=(0, 0.08, 1, 1)); plt.savefig(f"{OUT}/fig_overfit.png", bbox_inches="tight"); plt.close()
print("ok")
