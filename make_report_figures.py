"""English, report-ready versions of Figures 2 and 5a-5e (same data as the Colab figures).
Usage: python make_report_figures.py <preds_dir> <image_root> <test_csv> <old_gradcam_png> <out_dir>"""
import os, sys
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score

PRED, IMG, TEST, OLD_CAM, OUT = sys.argv[1:6]
os.makedirs(OUT, exist_ok=True)
SHORT = ["Bacterial spot", "Early blight", "Late blight", "Leaf mold", "Septoria", "Spider mites",
         "Target spot", "Yellow Leaf Curl", "Mosaic virus", "Healthy"]
BLUE, RED, GRAY = "#4C72B0", "#C44E52", "#555555"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "savefig.dpi": 300})
load = lambda run, ts="pv_test": np.load(os.path.join(PRED, f"{run}__{ts}.npz"))
BEST = "resnet_pre_frac100_seed2"


def plot_cm(ax, counts, title, rows=None, show_y=True):
    rows = list(range(10)) if rows is None else rows
    cm = counts[rows] / np.maximum(counts[rows].sum(1, keepdims=True), 1)
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(10):
            if cm[i, j] >= 0.005:
                ax.text(j, i, f"{100 * cm[i, j]:.0f}", ha="center", va="center", fontsize=7.5,
                        color="white" if cm[i, j] > 0.5 else "black")
    ax.set_xticks(range(10)); ax.set_xticklabels(SHORT, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([SHORT[r] for r in rows] if show_y else [])
    ax.set_xlabel("Predicted class")
    if show_y: ax.set_ylabel("True class")
    ax.set_title(title)
    ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)


cms = lambda d: confusion_matrix(d["y_true"], d["y_pred"], labels=range(10))
d_best = load(BEST)

# 5a: best model on the PlantVillage test set
f1 = f1_score(d_best["y_true"], d_best["y_pred"], average="macro")
fig, ax = plt.subplots(figsize=(4.6, 4.4))
plot_cm(ax, cms(d_best), f"Pretrained, 100% data, seed 2\nPlantVillage test, macro-F1 {f1:.3f}")
plt.tight_layout(); plt.savefig(f"{OUT}/fig5a_cm_best_test.png", bbox_inches="tight"); plt.close()

# 5b: Scratch vs Pretrained at 5%, 3 seeds pooled
pool = lambda m: sum(cms(load(f"{m}_frac5_seed{s}")) for s in (0, 1, 2))
fig, ax = plt.subplots(1, 2, figsize=(8.0, 4.3), gridspec_kw={"wspace": 0.06})
plot_cm(ax[0], pool("resnet_scratch"), "ResNet18 Scratch (5% data)")
plot_cm(ax[1], pool("resnet_pre"), "ResNet18 Pretrained (5% data)", show_y=False)
plt.savefig(f"{OUT}/fig5b_cm_scratch_vs_pre_5.png", bbox_inches="tight"); plt.close()

# 5e: best model on PlantDoc (8 classes present)
d_pd = load(BEST, "plantdoc"); c_pd = cms(d_pd)
present = [c for c in range(10) if c_pd[c].sum() > 0]
f1_pd = f1_score(d_pd["y_true"], d_pd["y_pred"], labels=present, average="macro")
fig, ax = plt.subplots(figsize=(4.6, 4.0))
plot_cm(ax, c_pd, f"Same model on PlantDoc ({len(d_pd['y_true'])} field photos)\nmacro-F1 {f1_pd:.3f} over 8 classes", rows=present)
plt.tight_layout(); plt.savefig(f"{OUT}/fig5e_cm_best_plantdoc.png", bbox_inches="tight"); plt.close()

# 5c: most confident error per true class
test_df = pd.read_csv(TEST)
y, yhat, prob = d_best["y_true"], d_best["y_pred"], d_best["probs"]
wrong = np.where(y != yhat)[0]
picked = []
for c in range(10):
    w = wrong[y[wrong] == c]
    if len(w): picked.append(w[np.argmax(prob[w, yhat[w]])])
picked = sorted(picked, key=lambda i: -prob[i, yhat[i]])[:8]
cols = 4; rows = int(np.ceil(len(picked) / cols))
fig, axes = plt.subplots(rows, cols, figsize=(7.0, 1.95 * rows + 0.1), gridspec_kw={"wspace": 0.05, "hspace": 0.32})
for a in axes.flat: a.axis("off")
for k, (a, i) in enumerate(zip(axes.flat, picked)):
    a.imshow(Image.open(os.path.join(IMG, test_df.path[i])).convert("RGB"))
    a.set_title(f"{k + 1}. True: {SHORT[y[i]]}\nPred: {SHORT[yhat[i]]} ({prob[i, yhat[i]]:.0%})", fontsize=7.5, loc="left")
plt.savefig(f"{OUT}/fig5c_error_examples.png", bbox_inches="tight"); plt.close()

# 5d: Grad-CAM - re-use the panels of the original figure, new English labels
old = Image.open(OLD_CAM).convert("RGB")
R = [(55, 418), (446, 810)]
C = [(23, 387), (409, 773), (795, 1159), (1181, 1545), (1568, 1932), (1954, 2318)]
true = ["Yellow Leaf Curl", "Spider mites", "Yellow Leaf Curl", "Late blight", "Early blight", "Healthy"]
pred = ["Yellow Leaf Curl", "Spider mites", "Yellow Leaf Curl", "Early blight", "Septoria", "Septoria"]
fig, axes = plt.subplots(2, 6, figsize=(7.2, 2.9), gridspec_kw={"wspace": 0.06, "hspace": 0.03})
for k, (c0, c1) in enumerate(C):
    for r, (r0, r1) in enumerate(R):
        axes[r, k].imshow(old.crop((c0, r0, c1, r1))); axes[r, k].axis("off")
    ok = true[k] == pred[k]
    label = f"Correct\n{true[k]}\n" if ok else f"Error\nTrue: {true[k]}\nPred: {pred[k]}"
    axes[0, k].set_title(label, fontsize=6.8, color=GRAY if ok else RED)
axes[0, 0].text(-0.08, 0.5, "Image", transform=axes[0, 0].transAxes, rotation=90, va="center", ha="right", fontsize=8)
axes[1, 0].text(-0.08, 0.5, "Grad-CAM", transform=axes[1, 0].transAxes, rotation=90, va="center", ha="right", fontsize=8)
plt.savefig(f"{OUT}/fig5d_gradcam.png", bbox_inches="tight"); plt.close()

# Figure 2: pretraining gain with 95% bootstrap CI (values from results/stats/bootstrap_pv_test.csv)
fr = [1, 5, 10, 25, 100]
d = [0.165, 0.1172, 0.0758, 0.0488, 0.0074]
lo = [0.1482, 0.1044, 0.0643, 0.0403, 0.0029]
hi = [0.1803, 0.1318, 0.0883, 0.0579, 0.0123]
fig, ax = plt.subplots(figsize=(5.0, 3.0))
ax.axhline(0, color=GRAY, lw=0.8)
ax.errorbar(fr, d, yerr=[np.subtract(d, lo), np.subtract(hi, d)], color=BLUE, marker="o", ms=5, capsize=3, lw=1.6)
for x, v in zip(fr, d):
    ax.annotate(f"+{v:.3f}", (x, v), xytext=(7, 4), textcoords="offset points", fontsize=8, color=BLUE)
ax.set_xscale("log"); ax.set_xticks(fr); ax.set_xticklabels([f"{f}%" for f in fr]); ax.minorticks_off()
ax.set_xlim(0.8, 160)
ax.set_xlabel("Training data used (log scale)")
ax.set_ylabel("ΔF1 = Pretrained − Scratch")
ax.grid(axis="y", alpha=0.3); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(f"{OUT}/fig2_delta_f1.png", bbox_inches="tight"); plt.close()
print("done:", sorted(os.listdir(OUT)))
