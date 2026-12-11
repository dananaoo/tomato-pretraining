"""Most frequent confusions on the PlantVillage test set: the three largest off-diagonal cells of the
confusion matrix for ResNet18 Scratch and Pretrained at 5% of the data (three seeds pooled) and for the
best model (Pretrained, 100%, seed 2). Shares are relative to the number of test images of the true class.

    python confusions.py --preds preds --out results/top_confusions.csv
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

CLASSES = ["Bacterial spot", "Early blight", "Late blight", "Leaf mold", "Septoria", "Spider mites",
           "Target spot", "Yellow Leaf Curl Virus", "Mosaic virus", "Healthy"]
GROUPS = [("Scratch 5%", [f"resnet_scratch_frac5_seed{s}" for s in range(3)]),
          ("Pretrained 5%", [f"resnet_pre_frac5_seed{s}" for s in range(3)]),
          ("Best (resnet_pre_frac100_seed2)", ["resnet_pre_frac100_seed2"])]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="preds")
    ap.add_argument("--test_set", default="pv_test")
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--out", default="results/top_confusions.csv")
    a = ap.parse_args(argv)

    rows = []
    for name, runs in GROUPS:
        cm = np.zeros((10, 10), dtype=int)
        for r in runs:
            z = np.load(os.path.join(a.preds, f"{r}__{a.test_set}.npz"))
            cm += confusion_matrix(z["y_true"], z["y_pred"], labels=range(10))
        off = cm.copy()
        np.fill_diagonal(off, 0)
        for flat in np.argsort(-off, axis=None)[:a.top]:
            t, p = divmod(int(flat), 10)
            rows.append({"model": name, "true class": CLASSES[t], "predicted as": CLASSES[p],
                         "% of true class": round(100 * cm[t, p] / cm[t].sum(), 1), "images": int(cm[t, p])})
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
