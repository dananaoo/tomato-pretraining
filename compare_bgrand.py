"""Compare models trained normally and with background randomization.

    python compare_bgrand.py --model resnet_pre --fraction 100

Reads the predictions already saved by evaluate.py:
  normal training      -> preds/<model>_frac<f>_seed<s>__<test_set>.npz
  random backgrounds   -> bgrand/preds/<model>_frac<f>_seed<s>__<test_set>.npz
For each test set it prints macro-F1 (mean ± std over seeds), a paired bootstrap of the difference
(probabilities of the three seeds averaged, 1000 resamples of images, as in the report) and the share
of Early/Late blight predictions. Tables are saved to bgrand/results/.
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score

CLASSES = ["Bacterial spot", "Early blight", "Late blight", "Leaf mold", "Septoria leaf spot",
           "Spider mites", "Target spot", "Yellow Leaf Curl Virus", "Mosaic virus", "Healthy"]
BLIGHT = [1, 2]


def load(pred_dir, model, fraction, seeds, test_set, tag=""):
    ys, probs = None, []
    for s in seeds:
        z = np.load(os.path.join(pred_dir, f"{model}_frac{fraction}_seed{s}__{test_set}{tag}.npz"))
        if ys is None:
            ys = z["y_true"]
        assert np.array_equal(ys, z["y_true"]), "seeds have different image order"
        probs.append(z["probs"])
    return ys, np.stack(probs)  # (seeds, N, 10)


def macro_f1(y, p):
    return f1_score(y, p, labels=np.unique(y), average="macro")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet_pre")
    ap.add_argument("--fraction", type=int, default=100)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--test_sets", nargs="+", default=["pv_test", "plantdoc"])
    ap.add_argument("--base_preds", default="preds")
    ap.add_argument("--bg_preds", default="bgrand/preds")
    ap.add_argument("--out", default="bgrand/results")
    ap.add_argument("--n_boot", type=int, default=1000)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)

    summary, per_class = [], []
    for ts in a.test_sets:
        y, P0 = load(a.base_preds, a.model, a.fraction, a.seeds, ts)
        y1, P1 = load(a.bg_preds, a.model, a.fraction, a.seeds, ts)
        assert np.array_equal(y, y1), f"{ts}: the two models have different images or order"
        f0 = [macro_f1(y, p.argmax(1)) for p in P0]
        f1 = [macro_f1(y, p.argmax(1)) for p in P1]
        h0, h1 = P0.mean(0).argmax(1), P1.mean(0).argmax(1)  # average probabilities over seeds

        rng = np.random.default_rng(0)
        diffs = []
        for _ in range(a.n_boot):
            i = rng.integers(0, len(y), len(y))
            diffs.append(macro_f1(y[i], h1[i]) - macro_f1(y[i], h0[i]))
        lo, hi = np.percentile(diffs, [2.5, 97.5])

        row = {"test_set": ts, "n_images": len(y), "n_classes": len(np.unique(y)),
               "F1 normal (mean)": np.mean(f0), "F1 normal (std)": np.std(f0, ddof=1),
               "F1 bg-random (mean)": np.mean(f1), "F1 bg-random (std)": np.std(f1, ddof=1),
               "diff (seed-avg)": macro_f1(y, h1) - macro_f1(y, h0), "CI low": lo, "CI high": hi,
               "significant": not (lo <= 0 <= hi),
               "% pred blight normal": 100 * np.isin(h0, BLIGHT).mean(),
               "% pred blight bg-random": 100 * np.isin(h1, BLIGHT).mean()}
        summary.append(row)

        labels = np.unique(y)
        r0 = recall_score(y, h0, labels=labels, average=None, zero_division=0)
        r1 = recall_score(y, h1, labels=labels, average=None, zero_division=0)
        for c, a0, a1 in zip(labels, r0, r1):
            per_class.append({"test_set": ts, "class": CLASSES[c], "n": int((y == c).sum()),
                              "recall normal": a0, "recall bg-random": a1})

    s = pd.DataFrame(summary)
    pc = pd.DataFrame(per_class)
    tag = f"{a.model}_frac{a.fraction}"
    s.to_csv(os.path.join(a.out, f"compare_{tag}.csv"), index=False)
    pc.to_csv(os.path.join(a.out, f"compare_{tag}_per_class.csv"), index=False)
    pd.set_option("display.width", 200)
    print(s.round(3).T.to_string())
    print()
    print(pc.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
