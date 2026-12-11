"""Learning-rate selection from results/tuning.csv; writes results/chosen_lr.json.

Rules: for each model and fraction (10%, 100%) take the learning rate with the highest validation
macro-F1; among rates within 0.005 of the best, take the smallest; if the best rate lies at the edge
of the grid, a point beyond the edge must be added and the script run again.

    python select_lr.py --project <project folder>
"""
import argparse
import json
import os

import pandas as pd
import yaml

from train import collect_results

TIE = 0.005
BEYOND = {1e-4: 3e-5, 3e-3: 1e-2}


def select(df, grid):
    chosen, warnings = {}, []
    for model, mdf in df.groupby("model"):
        chosen[model] = {}
        for frac in (10, 100):
            f = mdf[mdf["fraction"] == frac].sort_values("lr")
            missing = [lr for lr in grid if not any(abs(f["lr"] - lr) < 1e-12)]
            if missing:
                warnings.append(f"{model} {frac}%: не хватает прогонов lr={missing}")
                continue
            best_f1 = f["val_macro_f1"].max()
            near = f[f["val_macro_f1"] >= best_f1 - TIE]
            lr = float(near["lr"].min())
            chosen[model][str(frac)] = lr
            tried = set(f["lr"].round(12))
            lo, hi = min(tried), max(tried)
            if lr in (lo, hi) and lr in BEYOND and BEYOND[lr] not in tried:
                warnings.append(f"{model} {frac}%: победил край сетки lr={lr:g} -> "
                                f"добавьте прогон с lr={BEYOND[lr]:g} и запустите select_lr.py ещё раз")
    return chosen, warnings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=os.path.dirname(os.path.abspath(__file__)))
    args = ap.parse_args()
    grid = yaml.safe_load(open(os.path.join(args.project, "configs", "common.yaml")))["tuning"]["lr_grid"]
    df = collect_results(args.project)["tune"]
    print(df.pivot_table(index=["model", "fraction"], columns="lr", values="val_macro_f1").round(4))

    out_path = os.path.join(args.project, "results", "chosen_lr.json")
    old = json.load(open(out_path)) if os.path.exists(out_path) else {}
    chosen, warnings = select(df, grid)
    for m, v in chosen.items():
        old.setdefault(m, {}).update(v)
    json.dump(old, open(out_path, "w"), indent=2)
    print("\nВыбрано:", json.dumps(old, indent=2))
    for w in warnings:
        print("ВНИМАНИЕ:", w)


if __name__ == "__main__":
    main()
