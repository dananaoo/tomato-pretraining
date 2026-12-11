"""Leaf/background masks used by the background corruption and by background randomization.

Masks are derived from the segmented PlantVillage release (raw/segmented), stored at 128x128 and keyed
by the 64-bit pHash of the colour image, because evaluate.py passes images without file paths.

    python build_bg_masks.py --color_root <raw/color> --segmented_root <raw/segmented>
"""
import argparse
import glob
import os

import numpy as np
from PIL import Image
from scipy import ndimage

from corruptions import MASK_SIZE, phash64

HERE = os.path.dirname(os.path.abspath(__file__))


def mask_from_segmented(path):
    a = np.asarray(Image.open(path).convert("RGB")).astype(np.int32)
    m = a.sum(-1) > 40                                   # не чёрный пиксель = лист
    m = ndimage.binary_opening(m, iterations=1)          # убрать одиночные шумовые точки
    lbl, n = ndimage.label(m)
    if n > 1:                                            # оставить крупные куски (лист может быть разорван)
        sizes = ndimage.sum(m, lbl, range(1, n + 1))
        m = np.isin(lbl, 1 + np.where(sizes >= 0.02 * sizes.max())[0])
    m = ndimage.binary_closing(m, iterations=2)
    m = ndimage.binary_fill_holes(m)                     # тёмные пятна болезни внутри листа -> лист
    return m


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--color_root", required=True)
    ap.add_argument("--segmented_root", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "bg_masks.npz"))
    args = ap.parse_args(argv)

    color = sorted(glob.glob(os.path.join(args.color_root, "Tomato___*", "*")))
    keys, masks, bad = [], [], []
    for p in color:
        rel = os.path.relpath(p, args.color_root)
        seg = os.path.join(args.segmented_root, os.path.splitext(rel)[0] + "_final_masked.jpg")
        if not os.path.exists(seg):
            bad.append((rel, "no_segmented_file"))
            continue
        with Image.open(p) as im:
            img = im.convert("RGB")
        m = mask_from_segmented(seg)
        if m.shape != (img.height, img.width):
            bad.append((rel, "size_mismatch"))
            continue
        frac = m.mean()
        if not 0.03 <= frac <= 0.95:                    # маска пустая или «всё лист» — не годится
            bad.append((rel, f"mask_fraction_{frac:.2f}"))
            continue
        small = Image.fromarray(m.astype(np.uint8) * 255).resize((MASK_SIZE, MASK_SIZE), Image.BILINEAR)
        keys.append(phash64(img))
        masks.append(np.packbits(np.asarray(small) >= 128))
    keys = np.array(keys, dtype=np.uint64)
    np.savez_compressed(args.out, keys=keys, masks=np.stack(masks), mask_size=MASK_SIZE)
    print(f"масок: {len(keys)} из {len(color)}; без маски: {len(bad)} -> {args.out} "
          f"({os.path.getsize(args.out) / 1e6:.1f} MB)")
    print(f"уникальных ключей: {len(np.unique(keys))}")
    with open(os.path.splitext(args.out)[0] + "_skipped.csv", "w") as fh:
        fh.write("path,reason\n")
        for r in bad:
            fh.write(f'"{r[0]}",{r[1]}\n')


if __name__ == "__main__":
    main()
