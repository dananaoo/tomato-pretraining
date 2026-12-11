"""Paired bootstrap on the clean test set: macro-F1 per model and fraction (mean over seeds) and
differences between models with 95% CIs (1000 resamples of test images).

    python bootstrap_test.py --project . --test_set pv_test
"""
import argparse
import os

import numpy as np

MODELS = ["resnet_pre", "resnet_scratch", "small_cnn"]
FRACTIONS = [1, 5, 10, 25, 100]
SEEDS = [0, 1, 2]
PAIRS = [("resnet_pre", "resnet_scratch"), ("resnet_pre", "small_cnn"), ("resnet_scratch", "small_cnn")]

def macro_f1(y_true, y_pred, labels):
    k = int(max(labels.max(), y_true.max(), y_pred.max())) + 1
    cm = np.bincount(y_true * k + y_pred, minlength=k * k).reshape(k, k)
    tp = np.diag(cm)[labels].astype(float)
    support = cm.sum(1)[labels]
    predicted = cm.sum(0)[labels]
    denom = support + predicted
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    return f1.mean()

def load_preds(preds_dir, test_set):
    out = {}
    for m in MODELS:
        for f in FRACTIONS:
            runs = []
            for s in SEEDS:
                p = os.path.join(preds_dir, f"{m}_frac{f}_seed{s}__{test_set}.npz")
                if os.path.exists(p):
                    d = np.load(p)
                    runs.append((d["y_true"].astype(int), d["y_pred"].astype(int)))
            if runs:
                if len(runs) != len(SEEDS):
                    raise SystemExit(f"{m} frac{f}: найдено {len(runs)} сидов из {len(SEEDS)}")
                out[(m, f)] = runs
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=".")
    ap.add_argument("--test_set", default="pv_test")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    preds = load_preds(os.path.join(args.project, "preds"), args.test_set)
    if not preds:
        raise SystemExit("В preds/ нет файлов *__%s.npz" % args.test_set)

    y_ref = next(iter(preds.values()))[0][0]
    for key, runs in preds.items():
        for y_true, _ in runs:
            if len(y_true) != len(y_ref) or not np.array_equal(y_true, y_ref):
                raise SystemExit(f"{key}: y_true отличается от других моделей — порядок фото разный")
    n = len(y_ref)
    labels = np.unique(y_ref)
    print(f"{args.test_set}: {n} фото, {len(labels)} классов, {len(preds)} групп модель×доля")

    point = {key: np.mean([macro_f1(yt, yp, labels) for yt, yp in runs]) for key, runs in preds.items()}

    rng = np.random.default_rng(args.seed)
    idx = rng.integers(0, n, size=(args.n_boot, n))
    boot = {}
    for key, runs in preds.items():
        vals = np.empty(args.n_boot)
        for b in range(args.n_boot):
            i = idx[b]
            vals[b] = np.mean([macro_f1(yt[i], yp[i], labels) for yt, yp in runs])
        boot[key] = vals

    rows = []
    for f in FRACTIONS:
        for a, b in PAIRS:
            if (a, f) not in preds or (b, f) not in preds:
                continue
            diff = boot[(a, f)] - boot[(b, f)]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            delta = point[(a, f)] - point[(b, f)]
            rows.append({"fraction": f, "model_a": a, "model_b": b,
                         "f1_a": round(point[(a, f)], 4), "f1_b": round(point[(b, f)], 4),
                         "delta": round(delta, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                         "significant": bool(lo > 0 or hi < 0)})

    import pandas as pd
    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(args.project, "results", "stats"), exist_ok=True)
    out_csv = os.path.join(args.project, "results", "stats", f"bootstrap_{args.test_set}.csv")
    df.to_csv(out_csv, index=False)
    with pd.option_context("display.width", 140, "display.max_columns", 20):
        print(df.to_string(index=False))
    print("->", out_csv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = df[(df.model_a == "resnet_pre") & (df.model_b == "resnet_scratch")].sort_values("fraction")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.axhline(0, color="grey", lw=1)
    ax.errorbar(d.fraction, d.delta, yerr=[d.delta - d.ci_low, d.ci_high - d.delta],
                fmt="o-", color="tab:blue", capsize=4, lw=2)
    for _, r in d.iterrows():
        ax.annotate(f"+{r.delta:.3f}" if r.delta >= 0 else f"{r.delta:.3f}", (r.fraction, r.ci_high),
                    textcoords="offset points", xytext=(6, 4), fontsize=9)
    ax.set_xscale("log")
    ax.set_xticks(FRACTIONS)
    ax.set_xticklabels([f"{f}%" for f in FRACTIONS])
    ax.set_xlabel("доля train-данных (лог. шкала)")
    ax.set_ylabel("ΔF1 = pretrained − scratch")
    ax.set_title(f"Выигрыш от предобучения на {args.test_set}: macro-F1, 95% bootstrap CI")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.join(args.project, "results", "figures"), exist_ok=True)
    out_png = os.path.join(args.project, "results", "figures", "delta_f1_pre_vs_scratch.png")
    fig.savefig(out_png, dpi=150)
    print("->", out_png)

if __name__ == "__main__":
    main()
