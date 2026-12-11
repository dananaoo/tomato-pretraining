"""Non-blight PlantDoc leaves that all three models call blight.

    python shared_errors_figure.py --plantdoc_root /content/PlantDoc --table results/shared_errors/per_image.csv

Two random examples (fixed seed) per true class, with each model's prediction under the image.
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

SHORT = {"Early blight": "EB", "Late blight": "LB"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--plantdoc_root", required=True)
    ap.add_argument("--table", default="results/shared_errors/per_image.csv")
    ap.add_argument("--out", default="results/shared_errors/shared_blight_examples.png")
    ap.add_argument("--per_class", type=int, default=2)
    a = ap.parse_args(argv)

    t = pd.read_csv(a.table)
    t = t[t["all three call it blight"]]
    rng = np.random.default_rng(0)
    classes = sorted(t["true"].unique())
    fig, axes = plt.subplots(a.per_class, len(classes), figsize=(2.1 * len(classes), 2.55 * a.per_class))
    axes = np.atleast_2d(axes)
    for c, cls in enumerate(classes):
        rows = t[t["true"] == cls]
        pick = rows.iloc[rng.choice(len(rows), size=min(a.per_class, len(rows)), replace=False)]
        for r in range(a.per_class):
            ax = axes[r, c]
            ax.axis("off")
            if r >= len(pick):
                continue
            row = pick.iloc[r]
            with Image.open(f"{a.plantdoc_root}/{row['path']}") as im:
                # whole image resized to a square, as eval_tf does (Resize((128, 128)) without cropping)
                ax.imshow(im.convert("RGB").resize((256, 256), Image.BILINEAR))
            preds = f"Pre {SHORT[row['Pretrained']]} · Scr {SHORT[row['Scratch']]} · CNN {SHORT[row['Small CNN']]}"
            ax.set_title(cls if r == 0 else "", fontsize=9, fontweight="bold")
            ax.text(0.5, -0.06, preds, transform=ax.transAxes, ha="center", va="top", fontsize=7.5)
    fig.tight_layout(h_pad=1.6)
    fig.savefig(a.out, dpi=200, bbox_inches="tight")
    print(f"figure -> {a.out}")


if __name__ == "__main__":
    main()
