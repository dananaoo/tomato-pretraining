"""Training with background randomization.

Idea. In PlantVillage the background is correlated with the class (acquisition source, backdrop
colour), so a model can guess the disease from the background. If the background around the leaf
is replaced by a random one during training, the background no longer predicts the class and the
model has to look at the leaf itself. If field accuracy (PlantDoc) then improves, the hypothesis
"the model learned the background" is supported.

What changes compared with the main protocol: ONLY the training images. With probability p
(default 0.8) the background of a training image is replaced by a random procedural background.
Validation and test images are unchanged, and the checkpoint is selected on the same clean
validation set as before.

Data safety:
  * Masks are used only for training images (the index is built from train_frac100.csv; every
    smaller fraction is a subset of it). Val/test and PlantDoc images are never opened here.
  * Backgrounds are generated procedurally. No pixel from PlantDoc, a second field set or the
    PlantVillage val/test sets ends up in a background.
  * The background generator is intentionally NOT soil_texture() from corruptions.py, which we use
    to corrupt the test set. Brown noise backgrounds still resemble it, so the "background"
    corruption test is no longer a true distribution shift for these models; the main test is PlantDoc.
  * A mask is looked up by an exact pHash match. If the key occurs more than once in bg_masks.npz
    (near-identical photos) or is not found, the background of that image is left unchanged.

Order: 256x256 image -> resize to 128 (as train_tf does) -> background replacement at 128x128
(masks are stored at 128x128) -> the usual train_tf (its resize is a no-op, then flip, rotation,
colour jitter, normalize). Images whose background is not replaced follow exactly the same path
as in the main protocol.
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFilter
from torch.utils.data import DataLoader

from corruptions import MASK_SIZE, _load_masks, phash64
from data import IMG_SIZE, FRACTIONS, LeafDataset, _seed_worker, eval_tf, train_tf

INDEX_NAME = "bgrand_mask_index.npz"
P_REPLACE = 0.8
assert IMG_SIZE == MASK_SIZE == 128


# ------------------------------------------------------------- index "image -> mask"
def build_index(splits_dir, image_root, out_path):
    """For every image in train_frac100.csv, find its mask in bg_masks.npz by pHash."""
    train = pd.read_csv(os.path.join(splits_dir, "train_frac100.csv"))
    others = set()
    for name in ["val.csv", "test.csv"]:
        others |= set(pd.read_csv(os.path.join(splits_dir, name))["path"])
    assert not (set(train["path"]) & others), "train overlaps val/test: the splits are broken"
    for f in FRACTIONS:
        sub = pd.read_csv(os.path.join(splits_dir, f"train_frac{f}.csv"))
        assert set(sub["path"]) <= set(train["path"]), f"train_frac{f} is not a subset of train_frac100"

    M = _load_masks()
    keys, counts = np.unique(M["keys"], return_counts=True)
    dup_keys = set(int(k) for k in keys[counts > 1])

    idx = np.full(len(train), -1, dtype=np.int64)
    status = []
    for i, p in enumerate(train["path"]):
        with Image.open(os.path.join(image_root, p)) as im:
            h = int(phash64(im.convert("RGB")))
        j = M["index"].get(h)
        if j is None:
            status.append("missing")
        elif h in dup_keys:
            status.append("ambiguous")
        else:
            idx[i] = j
            status.append("ok")
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{len(train)}")
    status = np.array(status)
    np.savez_compressed(out_path, paths=train["path"].to_numpy().astype(str), mask_idx=idx,
                        status=status, labels=train["label"].to_numpy())
    summary = pd.crosstab(train["label"], status)
    print(summary)
    print(f"mask found for {(status == 'ok').sum()} of {len(train)} training images "
          f"({(status == 'ok').mean():.1%}); index -> {out_path}")
    return summary


# ------------------------------------------------------------- random backgrounds
def _random_color(rng, s=(0.15, 0.9), v=(0.15, 0.9)):
    """Random RGB colour in [0,1]: any hue, bounded saturation and value."""
    hsv = np.array([[[rng.random(), rng.uniform(*s), rng.uniform(*v)]]], dtype=np.float32)
    rgb = Image.fromarray((hsv * 255).astype(np.uint8), "HSV").convert("RGB")
    return np.asarray(rgb, dtype=np.float32)[0, 0] / 255.0


def _value_noise(h, w, rng):
    """Multi-scale value noise in 0..1 with a random set of scales."""
    tex = np.zeros((h, w), np.float32)
    octaves = [k for k in (2, 4, 8, 16, 32, 64) if rng.random() < 0.7] or [8]
    for k in octaves:
        small = rng.random((k, k)).astype(np.float32)
        tex += rng.uniform(0.2, 1.0) * np.asarray(Image.fromarray(small, "F").resize((w, h), Image.BICUBIC))
    return (tex - tex.min()) / (np.ptp(tex) + 1e-6)


def _bg_noise(h, w, rng):
    a, b = _random_color(rng), _random_color(rng)
    t = _value_noise(h, w, rng)[..., None]
    return a + t * (b - a)


def _bg_solid(h, w, rng):
    return np.broadcast_to(_random_color(rng), (h, w, 3)) + rng.normal(0, 0.02, (h, w, 3))


def _bg_gradient(h, w, rng):
    a, b = _random_color(rng), _random_color(rng)
    ang = rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = np.cos(ang) * xx / w + np.sin(ang) * yy / h
    t = ((t - t.min()) / (np.ptp(t) + 1e-6))[..., None]
    return a + t * (b - a)


def _bg_blobs(h, w, rng):
    """Blurred blobs: resembles out-of-focus foliage and soil behind a leaf."""
    img = Image.new("RGB", (w, h), tuple(int(255 * c) for c in _random_color(rng)))
    d = ImageDraw.Draw(img)
    for _ in range(int(rng.integers(8, 30))):
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        rx, ry = rng.uniform(4, w / 3), rng.uniform(4, h / 3)
        d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=tuple(int(255 * c) for c in _random_color(rng)))
    img = img.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(1.5, 6.0))))
    return np.asarray(img, dtype=np.float32) / 255.0


_KINDS = [(_bg_noise, 0.35), (_bg_blobs, 0.35), (_bg_gradient, 0.15), (_bg_solid, 0.15)]


def random_background(h, w, rng):
    fns, probs = zip(*_KINDS)
    bg = fns[rng.choice(len(fns), p=probs)](h, w, rng)
    if rng.random() < 0.5:  # uneven illumination (shadow)
        bg = bg * _bg_gradient(h, w, rng).mean(-1, keepdims=True) * rng.uniform(0.8, 1.6)
    return np.clip(bg, 0, 1).astype(np.float32)


def _unpack_mask(packed):
    m = np.unpackbits(packed)[: MASK_SIZE * MASK_SIZE].reshape(MASK_SIZE, MASK_SIZE)
    m = Image.fromarray(m * 255).filter(ImageFilter.GaussianBlur(radius=0.8))  # soft edge
    return np.asarray(m, dtype=np.float32)[..., None] / 255.0


def composite(img128, packed_mask, rng):
    a = np.asarray(img128, dtype=np.float32) / 255.0
    m = _unpack_mask(packed_mask)
    out = m * a + (1 - m) * random_background(a.shape[0], a.shape[1], rng)
    return Image.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8))


# ------------------------------------------------------------- dataset and loaders
class BgRandomDataset(LeafDataset):
    def __init__(self, csv_path, image_root, transform, index_path, p=P_REPLACE):
        super().__init__(csv_path, image_root, transform)
        z = np.load(index_path)
        path2idx = dict(zip(z["paths"].tolist(), z["mask_idx"].tolist()))
        missing = [p_ for p_ in self.df["path"] if p_ not in path2idx]
        if missing:
            raise KeyError(f"{len(missing)} images from {csv_path} are not in the mask index, e.g. {missing[:2]}; "
                           "rebuild the index")
        self.mask_idx = np.array([path2idx[p_] for p_ in self.df["path"]], dtype=np.int64)
        self.masks = _load_masks()["masks"]
        self.p = p

    def __getitem__(self, i):
        row = self.df.iloc[i]
        with Image.open(os.path.join(self.image_root, row["path"])) as im:
            img = im.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        k = self.mask_idx[i]
        # np.random is seeded in each worker by data._seed_worker -> reproducible for the same seed
        if k >= 0 and np.random.random() < self.p:
            rng = np.random.default_rng(np.random.randint(0, 2**31 - 1))
            img = composite(img, self.masks[k], rng)
        return self.transform(img), int(row["label"])


def get_loaders_bgrand(fraction, image_root, splits_dir="splits", batch_size=64, num_workers=2, seed=0,
                       index_path=None, p=P_REPLACE):
    """Same as data.get_loaders, but the training set uses random backgrounds. Val/test unchanged."""
    assert fraction in FRACTIONS
    g = torch.Generator().manual_seed(seed)
    common = dict(batch_size=batch_size, num_workers=num_workers, worker_init_fn=_seed_worker,
                  pin_memory=torch.cuda.is_available())
    train_ds = BgRandomDataset(os.path.join(splits_dir, f"train_frac{fraction}.csv"), image_root, train_tf,
                               index_path, p)
    val_ds = LeafDataset(os.path.join(splits_dir, "val.csv"), image_root, eval_tf)
    test_ds = LeafDataset(os.path.join(splits_dir, "test.csv"), image_root, eval_tf)
    return (DataLoader(train_ds, shuffle=True, generator=g, **common),
            DataLoader(val_ds, shuffle=False, **common),
            DataLoader(test_ds, shuffle=False, **common))


# ------------------------------------------------------------- preview for visual inspection
def save_preview(splits_dir, image_root, index_path, out_png, n=24, seed=0):
    """Grid: in each pair of rows the top is the original, the bottom the same leaf on a random background."""
    ds = BgRandomDataset(os.path.join(splits_dir, "train_frac100.csv"), image_root, None, index_path, p=1.0)
    rng = np.random.default_rng(seed)
    ok = np.where(ds.mask_idx >= 0)[0]
    pick = rng.choice(ok, size=min(n, len(ok)), replace=False)
    cols = 8
    rows = int(np.ceil(len(pick) / cols))
    sheet = Image.new("RGB", (cols * IMG_SIZE, rows * 2 * IMG_SIZE), "white")
    for t, i in enumerate(pick):
        with Image.open(os.path.join(image_root, ds.df.iloc[i]["path"])) as im:
            img = im.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        r, c = divmod(t, cols)
        sheet.paste(img, (c * IMG_SIZE, 2 * r * IMG_SIZE))
        sheet.paste(composite(img, ds.masks[ds.mask_idx[i]], rng), (c * IMG_SIZE, (2 * r + 1) * IMG_SIZE))
    sheet.save(out_png)
    print(f"preview -> {out_png}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["index", "preview"])
    ap.add_argument("--project", default="bgrand", help="folder for the index and results")
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--image_root", required=True)
    a = ap.parse_args()
    os.makedirs(a.project, exist_ok=True)
    index = os.path.join(a.project, INDEX_NAME)
    if a.cmd == "index":
        build_index(a.splits, a.image_root, index)
    else:
        save_preview(a.splits, a.image_root, index, os.path.join(a.project, "preview.png"))
