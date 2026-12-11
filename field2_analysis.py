"""Results on the second field test set (Field-2), reported separately from PlantDoc.

    python field2_analysis.py --test_set field2

Reads predictions saved by evaluate.py:
  preds/<model>_frac<f>_seed<s>__<test_set>.npz          main runs (42 checkpoints)
  long20k/preds/small_cnn_frac100_seed<s>__<test_set>.npz  Small CNN with a 20k-step budget
  bgrand/preds/resnet_pre_frac100_seed<s>__<test_set>.npz  Pretrained with random backgrounds
Statistics follow bootstrap_test.py exactly: macro-F1 over the classes present in the set, averaged over
the three seeds; paired bootstrap over images (1000 resamples, generator seed 42), 95% percentile CI.
"""
import argparse
import importlib.util
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("bootstrap_test", os.path.join(HERE, "bootstrap_test.py"))
_bt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_bt)
macro_f1 = _bt.macro_f1

NAMES = {"resnet_pre": "Pretrained", "resnet_scratch": "Scratch", "small_cnn": "Small CNN",
         "small_cnn_20k": "Small CNN (20k steps)", "resnet_pre_bg": "Pretrained (random backgrounds)"}
CLASSES = ["Bacterial spot", "Early blight", "Late blight", "Leaf mold", "Septoria leaf spot",
           "Spider mites", "Target spot", "Yellow Leaf Curl Virus", "Mosaic virus", "Healthy"]
BLIGHT = [1, 2]
SOURCES = {"small_cnn_20k": ("long20k/preds", "small_cnn"), "resnet_pre_bg": ("bgrand/preds", "resnet_pre")}


def load(key, fraction, test_set, seeds=(0, 1, 2)):
    d, m = SOURCES.get(key, ("preds", key))
    runs = []
    for s in seeds:
        p = os.path.join(HERE, d, f"{m}_frac{fraction}_seed{s}__{test_set}.npz")
        if not os.path.exists(p):
            return None
        z = np.load(p)
        runs.append((z["y_true"].astype(int), z["y_pred"].astype(int), z["probs"]))
    return runs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_set", default="field2")
    ap.add_argument("--compare", default="plantdoc", help="second set shown side by side")
    ap.add_argument("--out", default="results/field2")
    a = ap.parse_args(argv)
    os.makedirs(os.path.join(HERE, a.out), exist_ok=True)

    sets = [a.test_set, a.compare]
    R = {}
    for ts in sets:
        for k in ["resnet_pre", "resnet_scratch", "small_cnn", "small_cnn_20k", "resnet_pre_bg"]:
            for f in [1, 5, 10, 25, 100]:
                r = load(k, f, ts)
                if r is not None:
                    R[(ts, k, f)] = r
    y = {ts: next(v for (t, _, _), v in R.items() if t == ts)[0][0] for ts in sets}
    for (ts, k, f), runs in R.items():
        assert all(np.array_equal(yt, y[ts]) for yt, _, _ in runs), f"{ts} {k} {f}: image order differs"
    labels = {ts: np.unique(y[ts]) for ts in sets}
    print(f"{a.test_set}: {len(y[a.test_set])} images, classes {[CLASSES[c] for c in labels[a.test_set]]}")

    idx = {ts: np.random.default_rng(42).integers(0, len(y[ts]), size=(1000, len(y[ts]))) for ts in sets}
    per_seed = {key: [macro_f1(yt, yp, labels[key[0]]) for yt, yp, _ in runs] for key, runs in R.items()}
    boot = {}

    def B(key):
        if key not in boot:
            ts = key[0]
            boot[key] = np.array([np.mean([macro_f1(yt[i], yp[i], labels[ts]) for yt, yp, _ in R[key]])
                                  for i in idx[ts]])
        return boot[key]

    # 1. models trained on all data, both field sets
    rows = []
    for k in ["small_cnn", "resnet_scratch", "resnet_pre", "small_cnn_20k", "resnet_pre_bg"]:
        row = {"model": NAMES[k]}
        for ts in sets:
            if (ts, k, 100) in R:
                v = per_seed[(ts, k, 100)]
                lo, hi = np.percentile(B((ts, k, 100)), [2.5, 97.5])
                pred = np.concatenate([yp for _, yp, _ in R[(ts, k, 100)]])
                row.update({f"{ts} F1 mean": np.mean(v), f"{ts} F1 std": np.std(v, ddof=1),
                            f"{ts} CI low": lo, f"{ts} CI high": hi,
                            f"{ts} acc": np.mean([(yp == yt).mean() for yt, yp, _ in R[(ts, k, 100)]]),
                            f"{ts} % pred blight": 100 * np.isin(pred, BLIGHT).mean()})
        rows.append(row)
    t100 = pd.DataFrame(rows)

    # 2. paired differences
    pairs = [("resnet_pre", "resnet_scratch"), ("resnet_pre", "small_cnn"), ("small_cnn", "resnet_scratch"),
             ("resnet_pre_bg", "resnet_pre"), ("small_cnn_20k", "small_cnn"), ("resnet_pre", "small_cnn_20k")]
    prow = []
    for ts in sets:
        for k1, k2 in pairs:
            if (ts, k1, 100) in R and (ts, k2, 100) in R:
                d = B((ts, k1, 100)) - B((ts, k2, 100))
                lo, hi = np.percentile(d, [2.5, 97.5])
                prow.append({"test_set": ts, "pair": f"{NAMES[k1]} - {NAMES[k2]}",
                             "delta": np.mean(per_seed[(ts, k1, 100)]) - np.mean(per_seed[(ts, k2, 100)]),
                             "CI low": lo, "CI high": hi, "significant": bool(lo > 0 or hi < 0)})
    tpairs = pd.DataFrame(prow)

    # 3. every fraction
    frows = []
    for k in ["small_cnn", "resnet_scratch", "resnet_pre"]:
        for f in [1, 5, 10, 25, 100]:
            row = {"model": NAMES[k], "fraction": f}
            for ts in sets:
                if (ts, k, f) in R:
                    row[f"{ts} F1"] = np.mean(per_seed[(ts, k, f)])
            frows.append(row)
    tfrac = pd.DataFrame(frows)
    # does the 100% ranking hold at every fraction on test_set?
    rank = []
    for f in [5, 10, 25, 100]:
        res = {}
        for k1, k2 in pairs[:3]:
            if (a.test_set, k1, f) in R and (a.test_set, k2, f) in R:
                d = B((a.test_set, k1, f)) - B((a.test_set, k2, f))
                lo, hi = np.percentile(d, [2.5, 97.5])
                res[f"{NAMES[k1]} - {NAMES[k2]}"] = f"{np.mean(per_seed[(a.test_set, k1, f)]) - np.mean(per_seed[(a.test_set, k2, f)]):+.3f} [{lo:+.3f}, {hi:+.3f}]"
        rank.append({"fraction": f, **res})
    trank = pd.DataFrame(rank)

    # 4. per-class recall and predicted-class distribution (seed-averaged probabilities)
    yy = y[a.test_set]
    crow, drow = [], []
    for k in ["resnet_pre", "resnet_scratch", "small_cnn", "resnet_pre_bg"]:
        if (a.test_set, k, 100) not in R:
            continue
        h = np.mean([p for _, _, p in R[(a.test_set, k, 100)]], 0).argmax(1)
        for c in labels[a.test_set]:
            crow.append({"model": NAMES[k], "class": CLASSES[c], "n": int((yy == c).sum()),
                         "recall": float((h[yy == c] == c).mean())})
        dist = pd.Series(h).value_counts(normalize=True).reindex(range(10), fill_value=0)
        drow.append({"model": NAMES[k], **{CLASSES[c]: round(100 * dist[c], 1) for c in range(10)}})
    tclass = pd.DataFrame(crow).pivot(index="class", columns="model", values="recall")
    tdist = pd.DataFrame(drow)

    for name, df in [("models_100", t100), ("pairwise_100", tpairs), ("by_fraction", tfrac),
                     ("ranking_by_fraction", trank), ("recall_by_class", tclass), ("predicted_class_share", tdist)]:
        df.to_csv(os.path.join(HERE, a.out, f"{name}.csv"), index=(name == "recall_by_class"))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\n== Models trained on 100%\n" + t100.round(3).to_string(index=False))
    print("\n== Paired bootstrap (100%)\n" + tpairs.round(3).to_string(index=False))
    print("\n== Macro-F1 by fraction\n" + tfrac.round(3).to_string(index=False))
    print(f"\n== Pairwise differences by fraction on {a.test_set}\n" + trank.to_string(index=False))
    print(f"\n== Recall by class on {a.test_set} (seed-averaged)\n" + tclass.round(3).to_string())
    print(f"\n== Share of predictions per class on {a.test_set} (%)\n" + tdist.to_string(index=False))


if __name__ == "__main__":
    main()
