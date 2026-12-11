"""Robustness analysis of all checkpoints on PlantDoc and on the corrupted PlantVillage test set.

Input: results/eval_results.csv and preds/*.npz written by evaluate.py.
Output (results/robustness/): drop_table.csv (macro-F1 and drop relative to the clean test set),
plantdoc_ci.csv (95% bootstrap CI), plantdoc_paired.csv (paired bootstrap between models), table3.md,
fig_severity.png, fig_plantdoc.png.

Bootstrap: 1000 resamples of test images; on each resample macro-F1 of every seed is recomputed and
averaged over seeds; 2.5th and 97.5th percentiles give the 95% CI.

    python robustness.py
    python robustness.py --demo      # synthetic inputs, for testing the script
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = ["small_cnn", "resnet_scratch", "resnet_pre"]
LABEL = {"small_cnn": "Small CNN", "resnet_scratch": "ResNet18 Scratch", "resnet_pre": "ResNet18 Pretrained"}
COLOR = {"resnet_pre": "#2a78d6", "resnet_scratch": "#eb6834", "small_cnn": "#1baf7a"}  # слоты 1–3 палитры
CORR = ["blur", "noise", "brightness", "background"]
CORR_TITLE = {"blur": "Gaussian blur", "noise": "Gaussian noise", "brightness": "Brightness", "background": "Background"}
N_BOOT = 1000
SEED = 0


# ---------------------------------------------------------------- метрики
def macro_f1(y, p, labels):
    """macro-F1 по заданным классам; предсказание отсутствующего класса — ошибка (FP не засчитывается никому, FN — истинному)."""
    f1 = []
    for c in labels:
        tp = np.sum((y == c) & (p == c))
        fp = np.sum((y != c) & (p == c))
        fn = np.sum((y == c) & (p != c))
        f1.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1))


def macro_f1_batch(y, P, idx):
    """macro-F1 для многих bootstrap-выборок сразу. y: (n,), P: (k, n) предсказания k сидов,
    idx: (B, n) индексы выборок. Возвращает (B, k). Классы — присутствующие в каждой выборке."""
    B = idx.shape[0]
    yb = y[idx]                                     # (B, n)
    out = np.zeros((B, P.shape[0]))
    classes = np.unique(y)
    for s in range(P.shape[0]):
        pb = P[s][idx]
        f1s, present = [], []
        for c in classes:
            yt, pt = yb == c, pb == c
            tp = (yt & pt).sum(1)
            fp = (~yt & pt).sum(1)
            fn = (yt & ~pt).sum(1)
            denom = 2 * tp + fp + fn
            f1s.append(np.where(tp > 0, 2 * tp / np.maximum(denom, 1), 0.0))
            present.append(yt.any(1))
        f1s, present = np.array(f1s), np.array(present)          # (C, B)
        out[:, s] = (f1s * present).sum(0) / present.sum(0)
    return out


# ---------------------------------------------------------------- загрузка
def load_results(project):
    for name in ["shift_results.csv", "eval_results.csv"]:
        p = os.path.join(project, "results", name)
        if os.path.exists(p):
            df = pd.read_csv(p, dtype={"corruption": str, "severity": str})
            break
    else:
        raise SystemExit("нет results/shift_results.csv или results/eval_results.csv")
    df["corruption"] = df["corruption"].fillna("")
    df["severity"] = pd.to_numeric(df["severity"], errors="coerce").fillna(0).astype(int)
    df["test"] = np.where(df.test_set == "plantdoc", "plantdoc",
                          np.where(df.corruption == "", "clean", df.corruption))
    return df


def load_preds(project, run, test_set):
    z = np.load(os.path.join(project, "preds", f"{run}__{test_set}.npz"))
    return z["y_true"], z["y_pred"]


# ---------------------------------------------------------------- таблицы
def drop_table(df):
    clean = df[df.test == "clean"][["model", "fraction", "seed", "macro_f1"]].rename(columns={"macro_f1": "clean_f1"})
    d = df.merge(clean, on=["model", "fraction", "seed"], how="left")
    d["drop"] = d["clean_f1"] - d["macro_f1"]
    g = d.groupby(["model", "fraction", "test", "severity"]).agg(
        n_seeds=("seed", "nunique"), f1_mean=("macro_f1", "mean"), f1_std=("macro_f1", "std"),
        acc_mean=("acc", "mean"), drop_mean=("drop", "mean"), drop_std=("drop", "std")).reset_index()
    return g.round(4)


def plantdoc_bootstrap(df, project):
    pdoc = df[df.test == "plantdoc"]
    runs = {}
    for (m, f), g in pdoc.groupby(["model", "fraction"]):
        ys, ps = None, []
        for run in sorted(g.run_name):
            y, p = load_preds(project, run, "plantdoc")
            if ys is not None and not np.array_equal(ys, y):
                raise SystemExit(f"y_true у {run} не совпадает с другими сидами — разный порядок фото?")
            ys = y
            ps.append(p)
        runs[(m, f)] = (ys, np.array(ps))
    if not runs:
        return pd.DataFrame(), pd.DataFrame()
    y0 = next(iter(runs.values()))[0]
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(y0), size=(N_BOOT, len(y0)))       # одни и те же выборки для всех моделей

    boot, rows = {}, []
    for (m, f), (y, P) in sorted(runs.items()):
        b = macro_f1_batch(y, P, idx).mean(1)                    # среднее по сидам на каждой выборке
        boot[(m, f)] = b
        point = np.mean([macro_f1(y, p, np.unique(y)) for p in P])
        rows.append({"model": m, "fraction": f, "n_seeds": len(P), "n_images": len(y),
                     "macro_f1": point, "ci_low": np.percentile(b, 2.5), "ci_high": np.percentile(b, 97.5)})
    ci = pd.DataFrame(rows).round(4)

    pairs = [("resnet_pre", "resnet_scratch"), ("resnet_pre", "small_cnn"), ("resnet_scratch", "small_cnn")]
    prow = []
    for a, b in pairs:
        for f in sorted({k[1] for k in boot}):
            if (a, f) in boot and (b, f) in boot:
                diff = boot[(a, f)] - boot[(b, f)]
                pa = ci[(ci.model == a) & (ci.fraction == f)].macro_f1.item()
                pb = ci[(ci.model == b) & (ci.fraction == f)].macro_f1.item()
                lo, hi = np.percentile(diff, [2.5, 97.5])
                prow.append({"comparison": f"{a} − {b}", "fraction": f, "delta_f1": pa - pb,
                             "ci_low": lo, "ci_high": hi, "significant": bool(lo > 0 or hi < 0)})
    return ci, pd.DataFrame(prow).round(4)


def table3(drop, ci, fraction=100, severity=2):
    lines = ["| Model | Clean | PlantDoc (95% CI) | Blur | Noise | Brightness | Background |",
             "|---|---|---|---|---|---|---|"]
    for m in MODELS:
        d = drop[(drop.model == m) & (drop.fraction == fraction)]
        if d.empty:
            continue

        def cell(test, sev):
            r = d[(d.test == test) & (d.severity == sev)]
            return "—" if r.empty else f"{r.f1_mean.item():.3f} ± {r.f1_std.item():.3f}"

        c = ci[(ci.model == m) & (ci.fraction == fraction)] if not ci.empty else ci
        pdc = "—" if c.empty else f"{c.macro_f1.item():.3f} [{c.ci_low.item():.3f}, {c.ci_high.item():.3f}]"
        lines.append(f"| {LABEL[m]} | {cell('clean', 0)} | {pdc} | " +
                     " | ".join(cell(k, severity) for k in CORR) + " |")
    lines.append(f"\nmacro-F1, mean ± std по 3 сидам; модели на {fraction}% данных; искажения — уровень {severity}. "
                 "PlantDoc: среднее по сидам и 95% bootstrap CI (1000 выборок).")
    return "\n".join(lines)


# ---------------------------------------------------------------- графики
def _style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#b5b4ad")
    ax.tick_params(colors="#52514e", labelsize=9)
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)


def fig_severity(drop, out, fraction=100):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4), sharey=True)
    for ax, k in zip(axes, CORR):
        for m in MODELS:
            d = drop[(drop.model == m) & (drop.fraction == fraction)]
            c = d[d.test == "clean"]
            s = d[d.test == k].sort_values("severity")
            if c.empty or s.empty:
                continue
            x = [0] + list(s.severity)
            y = np.array([c.f1_mean.item()] + list(s.f1_mean))
            e = np.array([c.f1_std.item()] + list(s.f1_std))
            ax.fill_between(x, y - e, y + e, color=COLOR[m], alpha=0.15, linewidth=0)
            ax.plot(x, y, color=COLOR[m], linewidth=2, marker="o", markersize=5, label=LABEL[m])
        ax.set_title(CORR_TITLE[k], fontsize=10, color="#0b0b0b")
        ax.set_xticks([0, 1, 2, 3], ["clean", "1", "2", "3"])
        ax.set_xlabel("severity", fontsize=9, color="#52514e")
        _style(ax)
    axes[0].set_ylabel("test macro-F1", fontsize=9, color="#52514e")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_plantdoc(ci, drop, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for m in MODELS:
        c = ci[ci.model == m].sort_values("fraction")
        if c.empty:
            continue
        x = c.fraction.values
        ax.fill_between(x, c.ci_low, c.ci_high, color=COLOR[m], alpha=0.15, linewidth=0)
        ax.plot(x, c.macro_f1, color=COLOR[m], linewidth=2, marker="o", markersize=5, label=f"{LABEL[m]} — PlantDoc")
        cl = drop[(drop.model == m) & (drop.test == "clean")].sort_values("fraction")
        if not cl.empty:
            ax.plot(cl.fraction, cl.f1_mean, color=COLOR[m], linewidth=1.2, linestyle="--", alpha=0.8)
    ax.set_xscale("log")
    ax.set_xticks([1, 5, 10, 25, 100], ["1%", "5%", "10%", "25%", "100%"])
    ax.minorticks_off()
    ax.set_xlabel("training data (fraction of train set)", fontsize=9, color="#52514e")
    ax.set_ylabel("macro-F1", fontsize=9, color="#52514e")
    ax.plot([], [], color="#52514e", linestyle="--", linewidth=1.2, label="same model, clean PlantVillage test")
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.set_title("Field photos (PlantDoc): mean over 3 seeds, 95% bootstrap CI", fontsize=10, color="#0b0b0b")
    _style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- демо-данные
def make_demo(project):
    """Выдуманные результаты в формате evaluate.py — только чтобы проверить скрипт."""
    rng = np.random.default_rng(1)
    os.makedirs(os.path.join(project, "results"), exist_ok=True)
    os.makedirs(os.path.join(project, "preds"), exist_ok=True)
    pd_labels = np.array([0, 1, 2, 3, 4, 7, 8, 9])
    y_pd = np.repeat(pd_labels, [95, 77, 105, 87, 131, 65, 51, 60])
    rows = []
    for m, base, pd_base in [("small_cnn", 0.93, 0.18), ("resnet_scratch", 0.95, 0.22), ("resnet_pre", 0.985, 0.38)]:
        for f in ([5, 10, 25, 100] if m == "small_cnn" else [1, 5, 10, 25, 100]):
            for s in [0, 1, 2]:
                run = f"{m}_frac{f}_seed{s}"
                clean = base - 0.25 * (1 - np.log10(f) / 2) * (1.3 if m != "resnet_pre" else 0.5) + rng.normal(0, 0.01)
                tests = [("pv_test", "", "", clean)]
                for k, sens in zip(CORR, [0.06, 0.10, 0.04, 0.12]):
                    for sev in [1, 2, 3]:
                        tests.append(("pv_test", k, str(sev), clean - sens * sev * (0.6 if m == "resnet_pre" else 1)))
                acc_pd = pd_base * (0.8 + 0.2 * np.log10(f) / 2)
                pred = np.where(rng.random(len(y_pd)) < acc_pd, y_pd, rng.integers(0, 10, len(y_pd)))
                np.savez_compressed(os.path.join(project, "preds", f"{run}__plantdoc.npz"), y_true=y_pd, y_pred=pred)
                tests.append(("plantdoc", "", "", macro_f1(y_pd, pred, pd_labels)))
                for ts, k, sev, f1 in tests:
                    rows.append({"run_name": run, "model": m, "fraction": f, "seed": s, "test_set": ts,
                                 "corruption": k, "severity": sev, "n_images": 671 if ts == "plantdoc" else 2716,
                                 "n_classes": 8 if ts == "plantdoc" else 10, "acc": f1, "macro_f1": f1})
    pd.DataFrame(rows).to_csv(os.path.join(project, "results", "eval_results.csv"), index=False)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=HERE)
    ap.add_argument("--demo", action="store_true", help="сгенерировать выдуманные данные во временной папке")
    a = ap.parse_args(argv)
    project = a.project
    if a.demo:
        project = os.path.join(HERE, "_demo_robustness")
        make_demo(project)
    out = os.path.join(project, "results", "robustness")
    os.makedirs(out, exist_ok=True)

    df = load_results(project)
    drop = drop_table(df)
    drop.to_csv(os.path.join(out, "drop_table.csv"), index=False)
    ci, paired = plantdoc_bootstrap(df, project)
    ci.to_csv(os.path.join(out, "plantdoc_ci.csv"), index=False)
    paired.to_csv(os.path.join(out, "plantdoc_paired.csv"), index=False)
    with open(os.path.join(out, "table3.md"), "w") as fh:
        fh.write(table3(drop, ci))
    fig_severity(drop, os.path.join(out, "fig_severity.png"))
    if not ci.empty:
        fig_plantdoc(ci, drop, os.path.join(out, "fig_plantdoc.png"))

    print(table3(drop, ci))
    if not paired.empty:
        print("\nПарный bootstrap на PlantDoc:\n" + paired.to_string(index=False))
    n_seeds = drop.groupby(["model", "fraction", "test", "severity"]).n_seeds.max()
    if (n_seeds < 3).any():
        print("\nВНИМАНИЕ: не у всех комбинаций 3 сида:\n", n_seeds[n_seeds < 3])
    print(f"\nфайлы: {out}")


if __name__ == "__main__":
    main()
