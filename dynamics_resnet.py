"""Validation loss and macro-F1 curves of ResNet18 Scratch and Pretrained from logs/*.csv
(Figure on training dynamics).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

MODELS = [("resnet_scratch", "tab:orange", "scratch"), ("resnet_pre", "tab:blue", "pretrained")]
FRACTIONS = [1, 10, 100]
SEEDS = [0, 1, 2]

os.makedirs("results/figures", exist_ok=True)
os.makedirs("results/stats", exist_ok=True)

fig, axes = plt.subplots(2, 3, figsize=(16, 8), sharex="col")
for col, f in enumerate(FRACTIONS):
    for model, color, name in MODELS:
        for s in SEEDS:
            log = pd.read_csv(f"logs/{model}_frac{f}_seed{s}.csv")
            lab = name if s == 0 else None
            axes[0, col].plot(log.step, log.val_loss, color=color, alpha=0.75, label=lab)
            axes[1, col].plot(log.step, log.val_macro_f1, color=color, alpha=0.75, label=lab)
    axes[0, col].set_title(f"{f}% данных")
    axes[1, col].set_xlabel("шаг")
    axes[0, col].legend()
axes[0, 0].set_ylabel("val loss")
axes[1, 0].set_ylabel("val macro-F1")
for ax in axes.flat:
    ax.grid(alpha=0.3)
fig.suptitle("Динамика обучения: ResNet18 scratch vs pretrained, 3 сида")
fig.tight_layout()
fig.savefig("results/figures/dynamics_scratch_vs_pre.png", dpi=150)
print("-> results/figures/dynamics_scratch_vs_pre.png")

df = pd.read_csv("results/main_results.csv")
df = df[df.model.isin(["resnet_scratch", "resnet_pre", "small_cnn"])]
g = df.groupby(["model", "fraction"])
table = pd.DataFrame({
    "best_step_mean": g.best_step.mean().round(0),
    "best_step_seeds": g.best_step.apply(lambda x: " / ".join(str(int(v)) for v in x)),
    "steps_trained_mean": g.steps_trained.mean().round(0),
    "hit_max_steps": g.steps_trained.apply(lambda x: int((x >= 6000).sum())),
}).reset_index()
table.to_csv("results/stats/best_step_table.csv", index=False)
print(table.to_string(index=False))
print("-> results/stats/best_step_table.csv")
