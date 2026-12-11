"""Shared errors on a field test set across models (PlantDoc by default).

    python shared_errors.py --preds preds --csv splits/plantdoc_test.csv --out results/shared_errors
    python shared_errors.py --test_set field2 --csv splits/field2_test.csv --out results/shared_errors_field2

Uses the predictions already saved by evaluate.py (preds/<model>_frac100_seed<s>__<test_set>.npz).
For each model the class probabilities of the three seeds are averaged, as in the rest of the report.
Reports:
  * how often each model predicts Early or Late blight, overall and on non-blight leaves;
  * how many non-blight leaves all three models call blight;
  * overlap of error sets (Jaccard) and agreement of predictions (Cohen's kappa) between models;
  * a baseline: agreement between seeds of the same model versus between seeds of different models.
Writes summary CSVs and a per-image table that lists every image with each model's prediction.
"""
import argparse
import itertools
import os

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

MODELS = {"resnet_pre": "Pretrained", "resnet_scratch": "Scratch", "small_cnn": "Small CNN"}
CLASSES = ["Bacterial spot", "Early blight", "Late blight", "Leaf mold", "Septoria leaf spot",
           "Spider mites", "Target spot", "Yellow Leaf Curl Virus", "Mosaic virus", "Healthy"]
BLIGHT = [1, 2]


def jaccard(a, b):
    return len(a & b) / max(1, len(a | b))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="preds")
    ap.add_argument("--test_set", default="plantdoc")
    ap.add_argument("--csv", default="splits/plantdoc_test.csv")
    ap.add_argument("--fraction", type=int, default=100)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="results/shared_errors")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)

    paths = pd.read_csv(a.csv)["path"].to_numpy()
    y, seed_pred, avg_pred = None, {}, {}
    for m in MODELS:
        probs = []
        for s in a.seeds:
            z = np.load(os.path.join(a.preds, f"{m}_frac{a.fraction}_seed{s}__{a.test_set}.npz"))
            y = z["y_true"] if y is None else y
            assert np.array_equal(y, z["y_true"]), "image order differs between runs"
            probs.append(z["probs"])
            seed_pred[(m, s)] = z["probs"].argmax(1)
        avg_pred[m] = np.mean(probs, 0).argmax(1)
    assert len(paths) == len(y)

    non_blight = ~np.isin(y, BLIGHT)
    wrong = {m: set(np.where(avg_pred[m] != y)[0]) for m in MODELS}
    blight_wrong = {m: set(np.where(non_blight & np.isin(avg_pred[m], BLIGHT))[0]) for m in MODELS}

    # ---- per model
    per_model = pd.DataFrame([{
        "model": MODELS[m],
        "accuracy": (avg_pred[m] == y).mean(),
        "errors": len(wrong[m]),
        "% of all images predicted blight": 100 * np.isin(avg_pred[m], BLIGHT).mean(),
        "non-blight leaves called blight": len(blight_wrong[m]),
        "% of non-blight leaves called blight": 100 * len(blight_wrong[m]) / non_blight.sum(),
    } for m in MODELS])

    # ---- overlap across all three models
    all3_wrong = set.intersection(*wrong.values())
    all3_blight = set.intersection(*blight_wrong.values())
    any_blight = set.union(*blight_wrong.values())
    same_wrong_label = [i for i in all3_wrong if len({avg_pred[m][i] for m in MODELS}) == 1]
    overlap = pd.DataFrame([
        {"quantity": "images", "value": len(y)},
        {"quantity": "non-blight images", "value": int(non_blight.sum())},
        {"quantity": "misclassified by all three models", "value": len(all3_wrong)},
        {"quantity": "misclassified by all three with the same wrong class", "value": len(same_wrong_label)},
        {"quantity": "  ...of which that class is Early or Late blight",
         "value": sum(avg_pred["resnet_pre"][i] in BLIGHT for i in same_wrong_label)},
        {"quantity": "non-blight leaves called blight by at least one model", "value": len(any_blight)},
        {"quantity": "non-blight leaves called blight by all three models", "value": len(all3_blight)},
        {"quantity": "  ...as a share of those called blight by at least one model (%)",
         "value": round(100 * len(all3_blight) / max(1, len(any_blight)), 1)},
    ])

    # ---- pairwise between models (seed-averaged predictions)
    pairs = []
    for m1, m2 in itertools.combinations(MODELS, 2):
        pairs.append({"pair": f"{MODELS[m1]} vs {MODELS[m2]}",
                      "same prediction (%)": 100 * (avg_pred[m1] == avg_pred[m2]).mean(),
                      "Cohen kappa": cohen_kappa_score(avg_pred[m1], avg_pred[m2]),
                      "Jaccard of error sets": jaccard(wrong[m1], wrong[m2]),
                      "Jaccard of 'non-blight called blight' sets": jaccard(blight_wrong[m1], blight_wrong[m2])})
    pairs = pd.DataFrame(pairs)

    # ---- baseline: within-model (seed vs seed) vs between-model agreement, per-seed predictions
    within, between = [], []
    for (m1, s1), (m2, s2) in itertools.combinations(seed_pred, 2):
        k = cohen_kappa_score(seed_pred[(m1, s1)], seed_pred[(m2, s2)])
        agree = (seed_pred[(m1, s1)] == seed_pred[(m2, s2)]).mean()
        (within if m1 == m2 else between).append((m1, m2, k, agree))
    base = []
    for m in MODELS:
        w = [(k, g) for m1, m2, k, g in within if m1 == m]
        base.append({"comparison": f"{MODELS[m]}: seed vs seed", "pairs": len(w),
                     "mean kappa": np.mean([k for k, _ in w]), "mean same prediction (%)": 100 * np.mean([g for _, g in w])})
    for m1, m2 in itertools.combinations(MODELS, 2):
        b = [(k, g) for x1, x2, k, g in between if {x1, x2} == {m1, m2}]
        base.append({"comparison": f"{MODELS[m1]} vs {MODELS[m2]}: seed vs seed", "pairs": len(b),
                     "mean kappa": np.mean([k for k, _ in b]), "mean same prediction (%)": 100 * np.mean([g for _, g in b])})
    base = pd.DataFrame(base)

    # ---- per-image table
    img = pd.DataFrame({"path": paths, "true": [CLASSES[c] for c in y]})
    for m in MODELS:
        img[MODELS[m]] = [CLASSES[c] for c in avg_pred[m]]
    img["all three call it blight"] = [i in all3_blight for i in range(len(y))]
    img["non-blight true class"] = non_blight

    for name, df in [("per_model", per_model), ("overlap", overlap), ("pairwise", pairs),
                     ("seed_baseline", base), ("per_image", img)]:
        df.to_csv(os.path.join(a.out, f"{name}.csv"), index=False)
    pd.set_option("display.width", 220)
    for name, df in [("Per model", per_model), ("Overlap", overlap), ("Pairwise", pairs), ("Seed baseline", base)]:
        print(f"\n== {name}\n{df.round(3).to_string(index=False)}")
    by_class = img[img["all three call it blight"]].groupby("true").size()
    print("\n== Non-blight leaves that all three models call blight, by true class\n" + by_class.to_string())
    by_class.to_csv(os.path.join(a.out, "all_three_blight_by_class.csv"))


if __name__ == "__main__":
    main()
