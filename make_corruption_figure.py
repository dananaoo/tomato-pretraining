"""Figure of one PlantVillage leaf under every corruption and severity, shown at model input size (128x128).

    python make_corruption_figure.py --image_root <raw/color> [--path <image relative to image_root>]
"""
import argparse, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import corruptions

DEFAULT = "Tomato___Bacterial_spot/0f4ce5ef-5ecf-4c5d-b301-3b5a44e3a1c8___UF.GRC_BS_Lab Leaf 0408.JPG"
FMT = {"blur": "σ = {:g} px", "noise": "σ = {:g}", "brightness": "V + {:g}", "background": "α = {:g}"}
TITLES = {"blur": "Blur", "noise": "Gaussian noise", "brightness": "Brightness", "background": "Background"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image_root", required=True)
    ap.add_argument("--path", default=None)
    ap.add_argument("--out", default="results/figures/corruptions_example.png")
    a = ap.parse_args()
    path = a.path
    if path is None and os.path.exists(os.path.join(a.image_root, DEFAULT)):
        path = DEFAULT
    if path is None:  # запасной вариант: первое фото Early blight
        d = os.path.join(a.image_root, "Tomato___Early_blight")
        path = os.path.join("Tomato___Early_blight", sorted(os.listdir(d))[0])
    img = Image.open(os.path.join(a.image_root, path)).convert("RGB")
    show = lambda im: im.resize((128, 128), Image.BILINEAR)
    fig, ax = plt.subplots(4, 4, figsize=(8.6, 9))
    for r, name in enumerate(corruptions.NAMES):
        ax[r, 0].imshow(show(img)); ax[r, 0].set_ylabel(TITLES[name], fontsize=11)
        if r == 0: ax[r, 0].set_title("clean", fontsize=10)
        for s in (1, 2, 3):
            ax[r, s].imshow(show(corruptions.get(name, s)(img)))
            if r == 0: ax[r, s].set_title(f"severity {s}", fontsize=10)
            ax[r, s].set_xlabel(FMT[name].format(corruptions.LEVELS[name][s]), fontsize=9)
    for x in ax.flat:
        x.set_xticks([]); x.set_yticks([])
        for sp in x.spines.values(): sp.set_visible(False)
    fig.suptitle("Synthetic shifts applied to the PlantVillage test set (shown at model input, 128×128)", fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=200)
    print("сохранено:", a.out, "| фото:", path)

if __name__ == "__main__":
    main()
