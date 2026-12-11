"""Training vs. validation loss for seed 0 at 10% and 25% of the data (Figure on training dynamics).

    python make_overfit_figure.py    # writes results/figures/overfit_train_vs_val.png
"""
import os, sys
import pandas as pd
import matplotlib.pyplot as plt

LOGS = sys.argv[1] if len(sys.argv) > 1 else "logs"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results/figures/overfit_train_vs_val.png"
MODELS = {"small_cnn": ("Small CNN", "#55A868"),
          "resnet_scratch": ("ResNet18 Scratch", "#C44E52"),
          "resnet_pre": ("ResNet18 Pretrained", "#4C72B0")}
FRACS = [10, 25]

plt.rcParams.update({"font.size": 10})
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, f in zip(axes, FRACS):
    for m, (name, c) in MODELS.items():
        lg = pd.read_csv(os.path.join(LOGS, f"{m}_frac{f}_seed0.csv"))
        ax.plot(lg.step, lg.train_loss, color=c, ls="--", lw=1.2, alpha=0.8)
        ax.plot(lg.step, lg.val_loss, color=c, lw=1.8, label=name)
        b = lg.loc[lg.val_loss.idxmin()]
        ax.plot(b.step, b.val_loss, "o", color=c, ms=6, mec="white", zorder=5)
        ax.annotate(f"{b.val_loss:.3f}", (b.step, b.val_loss), xytext=(5, 6) if (m, f) == ("resnet_pre", 25) else (4, -13),
                    textcoords="offset points", color=c, fontsize=8.5, fontweight="bold")
    ax.set_yscale("log")
    ax.set_xlim(0, 6100)
    ax.set_title(f"{f}% of training data ({'1,274' if f == 10 else '3,178'} images), seed 0")
    ax.set_xlabel("training step")
    ax.grid(axis="y", which="major", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("weighted cross-entropy (log scale)")
h, l = axes[0].get_legend_handles_labels()
h += [plt.Line2D([], [], color="gray", lw=1.8), plt.Line2D([], [], color="gray", ls="--", lw=1.2),
      plt.Line2D([], [], color="gray", marker="o", ls="", mec="white")]
l += ["validation loss", "training loss", "kept checkpoint (lowest val loss)"]
fig.legend(h, l, loc="lower center", ncol=6, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
plt.tight_layout(rect=(0, 0.07, 1, 1))
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
plt.savefig(OUT, dpi=200, bbox_inches="tight")
print("saved", OUT)
