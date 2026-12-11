"""Grad-CAM for one checkpoint on six test images: the three most confident errors and three
correctly classified images (random, fixed seed), computed on the last convolutional block
(layer4 for ResNet18, the last feature block for the Small CNN) for the predicted class.

    python gradcam.py --checkpoint checkpoints/resnet_pre_frac100_seed2.pt \
        --preds preds/resnet_pre_frac100_seed2__pv_test.npz --csv splits/test.csv \
        --image_root <raw/color> --out results/figures/gradcam.png
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from data import IMG_SIZE, eval_tf  # noqa: E402
from evaluate import load_checkpoint  # noqa: E402

SHORT = ["Bacterial spot", "Early blight", "Late blight", "Leaf mold", "Septoria", "Spider mites",
         "Target spot", "Yellow Leaf Curl", "Mosaic virus", "Healthy"]


def target_layer(model):
    return model.layer4 if hasattr(model, "layer4") else model.features


def grad_cam(model, x, cls):
    """Class activation map in [0, 1] at input resolution for class index cls."""
    store = {}
    layer = target_layer(model)
    h1 = layer.register_forward_hook(lambda m, i, o: store.__setitem__("act", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: store.__setitem__("grad", go[0]))
    try:
        model.zero_grad(set_to_none=True)
        logits = model(x)
        logits[0, cls].backward()
    finally:
        h1.remove()
        h2.remove()
    weights = store["grad"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * store["act"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    return (cam / (cam.max() + 1e-8)).detach().cpu().numpy()


def select(y, yhat, prob, n_err=3, n_ok=3, seed=0):
    wrong = np.where(y != yhat)[0]
    wrong = wrong[np.argsort(-prob[wrong, yhat[wrong]])][:n_err]
    right = np.where(y == yhat)[0]
    right = np.random.default_rng(seed).choice(right, size=min(n_ok, len(right)), replace=False)
    return list(right) + list(wrong)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--preds", required=True, help="evaluate.py output for the same checkpoint and test set")
    ap.add_argument("--csv", default="splits/test.csv")
    ap.add_argument("--image_root", required=True)
    ap.add_argument("--indices", type=int, nargs="*", default=None, help="row indices of --csv to show instead")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/figures/gradcam.png")
    a = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_checkpoint(a.checkpoint, device)
    z = np.load(a.preds)
    y, yhat, prob = z["y_true"], z["y_pred"], z["probs"]
    paths = pd.read_csv(a.csv)["path"].to_numpy()
    assert len(paths) == len(y), "--csv and --preds describe different image lists"
    idx = a.indices if a.indices else select(y, yhat, prob, seed=a.seed)

    fig, axes = plt.subplots(2, len(idx), figsize=(1.6 * len(idx), 3.6))
    axes = np.array(axes).reshape(2, -1)
    for k, i in enumerate(idx):
        with Image.open(os.path.join(a.image_root, paths[i])) as im:
            img = im.convert("RGB")
        x = eval_tf(img).unsqueeze(0).to(device)
        cam = grad_cam(model, x, int(yhat[i]))
        shown = np.asarray(img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=np.float32) / 255.0
        heat = plt.get_cmap("jet")(cam)[..., :3]
        axes[0, k].imshow(shown)
        axes[1, k].imshow(0.55 * shown + 0.45 * heat)
        ok = y[i] == yhat[i]
        title = f"Correct\n{SHORT[y[i]]}" if ok else f"Error\nTrue: {SHORT[y[i]]}\nPred: {SHORT[yhat[i]]}"
        axes[0, k].set_title(title, fontsize=7.5, color="#444444" if ok else "#C44E52")
        for r in range(2):
            axes[r, k].set_xticks([])
            axes[r, k].set_yticks([])
    axes[0, 0].set_ylabel("Image", fontsize=8)
    axes[1, 0].set_ylabel("Grad-CAM", fontsize=8)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(a.out, dpi=250, bbox_inches="tight")
    print(f"Grad-CAM for rows {[int(i) for i in idx]} -> {a.out}")


if __name__ == "__main__":
    main()
