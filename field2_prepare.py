"""Second field test set (Field-2): Tomato Leaf Disease Classification Dataset in Pakistan
(Mendeley Data, DOI 10.17632/3mbnb82mxd.2, CC BY 4.0). Used ONLY as an external test set.

    python field2_prepare.py --raw /content/field2_raw --pv_root /content/PlantVillage/raw/color \
        --plantdoc_root /content/PlantDoc --out field2

Steps (no randomness except the fixed-seed spot-check sample):
  1. Find every image under --raw and map its class folder to the PlantVillage label by name.
  2. Drop unreadable files.
  3. Near-duplicates inside the set: pHash over the 8 flips/rotations of each image, so that
     augmented copies (flipped or rotated versions of one photo) are also caught. Same label ->
     keep one image per group; different labels -> drop the whole group (true label unknown).
  4. Overlap with PlantVillage (all 18,160 tomato images) and with the cleaned PlantDoc test set:
     any image within the pHash threshold of one of them is dropped, so the test set cannot
     contain training images or repeat PlantDoc.
  5. Writes splits/field2_test.csv (path relative to --raw, label in PlantVillage numbering),
     a log of every removed image with its reason, class counts, and contact sheets of a random
     spot-check sample for visual inspection.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from corruptions import phash64  # noqa: E402  (same pHash as the rest of the project)

# folder-name keywords -> PlantVillage label (0..9)
KEYWORDS = {1: ["early"], 2: ["late"], 4: ["septoria"], 3: ["mold", "mould"],
            7: ["curl", "ylcv", "yellow"], 9: ["healthy"]}
CLASSES = ["Bacterial spot", "Early blight", "Late blight", "Leaf mold", "Septoria leaf spot",
           "Spider mites", "Target spot", "Yellow Leaf Curl Virus", "Mosaic virus", "Healthy"]
EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
DIHEDRAL = [None, Image.FLIP_LEFT_RIGHT, Image.FLIP_TOP_BOTTOM, Image.ROTATE_90, Image.ROTATE_180,
            Image.ROTATE_270, Image.TRANSPOSE, Image.TRANSVERSE]
_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def hamming(a, b):
    """Pairwise Hamming distances between uint64 arrays a (n,) and b (m,) -> (n, m) uint8."""
    x = (a[:, None] ^ b[None, :]).view(np.uint8).reshape(len(a), len(b), 8)
    return _POP[x].sum(-1)


def label_of(rel):
    """Label from the deepest folder whose name matches exactly one class keyword."""
    for part in reversed(os.path.dirname(rel).split(os.sep)):
        name = part.lower()
        hits = {lab for lab, kws in KEYWORDS.items() for k in kws if k in name}
        if len(hits) == 1:
            return hits.pop()
        if len(hits) > 1:
            raise ValueError(f"folder {part!r} matches several classes: {hits}")
    return None


def hashes(path):
    """pHash of the image and of its 7 flips/rotations, plus the original size."""
    with Image.open(path) as im:
        size = im.size
        im.draft("RGB", (512, 512))  # fast JPEG decode at reduced size; pHash works on 32x32 anyway
        im = im.convert("RGB")
        return [int(phash64(im if t is None else im.transpose(t))) for t in DIHEDRAL], size


def make_cache(csv_path, raw, cache, max_side=512):
    """Downscaled copies (longer side <= max_side, aspect kept) for fast evaluation; same relative paths."""
    paths = pd.read_csv(csv_path)["path"]
    for i, p in enumerate(paths):
        dst = os.path.join(cache, p)
        if os.path.exists(dst):
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with Image.open(os.path.join(raw, p)) as im:
            im.draft("RGB", (max_side, max_side))
            im = im.convert("RGB")
            im.thumbnail((max_side, max_side), Image.LANCZOS)
            im.save(dst, quality=95)
        if (i + 1) % 1000 == 0:
            print(f"  cached {i + 1}/{len(paths)}")
    print(f"cache: {len(paths)} images -> {cache}")


def pair_sheet(pairs, out_png, size=150):
    """Side-by-side pairs (removed image | the image it matched) for visual confirmation."""
    if not pairs:
        return
    pairs = pairs[:60]
    sheet = Image.new("RGB", (4 * size + 30, int(np.ceil(len(pairs) / 2)) * (size + 14)), "white")
    d = ImageDraw.Draw(sheet)
    for k, (pa, pb, text) in enumerate(pairs):
        x, y = (k % 2) * (2 * size + 30), (k // 2) * (size + 14)
        for j, p in enumerate([pa, pb]):
            with Image.open(p) as im:
                im.draft("RGB", (size * 2, size * 2))
                sheet.paste(im.convert("RGB").resize((size, size)), (x + j * size, y))
        d.text((x + 2, y + size), text[:46], fill="black")
    sheet.save(out_png, quality=85)


def groups_from_pairs(n, pairs):
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in pairs:
        parent[find(i)] = find(j)
    out = {}
    for i in range(n):
        out.setdefault(find(i), []).append(i)
    return [g for g in out.values() if len(g) > 1]


def contact_sheet(rows, root, out_png, cols=10, size=160):
    n = len(rows)
    sheet = Image.new("RGB", (cols * size, int(np.ceil(n / cols)) * (size + 16)), "white")
    d = ImageDraw.Draw(sheet)
    for k, (_, r) in enumerate(rows.iterrows()):
        with Image.open(os.path.join(root, r["path"])) as im:
            im.draft("RGB", (size * 2, size * 2))
            im = im.convert("RGB").resize((size, size))
        x, y = (k % cols) * size, (k // cols) * (size + 16)
        sheet.paste(im, (x, y))
        d.text((x + 3, y + size + 1), f"#{r['id']}", fill="black")
    sheet.save(out_png, quality=85)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="extracted Mendeley archive")
    ap.add_argument("--pv_root", required=True, help="PlantVillage raw/color")
    ap.add_argument("--plantdoc_root", default=None)
    ap.add_argument("--plantdoc_csv", default="splits/plantdoc_test.csv")
    ap.add_argument("--out", default="field2")
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--thr", type=int, default=4, help="pHash Hamming threshold (same as PlantDoc)")
    ap.add_argument("--spot_per_class", type=int, default=30)
    ap.add_argument("--cache", default=None, help="write downscaled copies here for evaluation")
    ap.add_argument("--cache_only", action="store_true", help="only (re)build the cache from splits/field2_test.csv")
    a = ap.parse_args(argv)
    if a.cache_only:
        return make_cache(os.path.join(a.splits, "field2_test.csv"), a.raw, a.cache)
    os.makedirs(a.out, exist_ok=True)

    # 1. find images and labels
    files = sorted(p for p in glob.glob(os.path.join(a.raw, "**", "*"), recursive=True)
                   if p.lower().endswith(EXTS) and "__MACOSX" not in p)
    rel = [os.path.relpath(p, a.raw) for p in files]
    labels = [label_of(r) for r in rel]
    folders = pd.Series([os.path.dirname(r) for r in rel]).value_counts().sort_index()
    print("folders:\n" + folders.to_string())
    unlabeled = [r for r, l in zip(rel, labels) if l is None]
    if unlabeled:
        raise SystemExit(f"{len(unlabeled)} images with no recognised class folder, e.g. {unlabeled[:3]}; "
                         "extend KEYWORDS")
    df = pd.DataFrame({"path": rel, "label": labels})
    removed = []

    # 2. unreadable files + hashes
    H, ok, sizes = [], [], []
    for i, p in enumerate(files):
        try:
            h, size = hashes(p)
            H.append(h)
            sizes.append(size)
            ok.append(True)
        except Exception as e:  # noqa: BLE001
            removed.append((rel[i], labels[i], f"unreadable: {e}"))
            ok.append(False)
            sizes.append(None)
        if (i + 1) % 1000 == 0:
            print(f"  hashed {i + 1}/{len(files)}")
    df = df[ok].reset_index(drop=True)
    sizes = [s for s, o in zip(sizes, ok) if o]
    H = np.array(H, dtype=np.uint64)  # (n, 8): original + 7 flips/rotations
    print("image sizes (most common):", pd.Series([f"{w}x{h}" for w, h in sizes]).value_counts().head(5).to_dict())

    # 3. near-duplicates inside the set (any flip/rotation of one vs the original of the other)
    n = len(df)
    pairs = set()
    for s in range(0, n, 500):
        d = np.min(np.stack([hamming(H[s:s + 500, t], H[:, 0]) for t in range(8)]), axis=0)
        ii, jj = np.where(d <= a.thr)
        for i, j in zip(ii + s, jj):
            if i < j:
                pairs.add((int(i), int(j)))
    drop = set()
    n_same = n_cross = 0
    check_pairs = []
    for g in groups_from_pairs(n, pairs):
        labs = set(df.loc[g, "label"])
        if len(labs) == 1:
            for i in g[1:]:
                drop.add(i)
                check_pairs.append((os.path.join(a.raw, df.loc[i, "path"]), os.path.join(a.raw, df.loc[g[0], "path"]), "same label"))
                removed.append((df.loc[i, "path"], df.loc[i, "label"], f"duplicate of {df.loc[g[0], 'path']}"))
            n_same += len(g) - 1
        else:
            for i in g:
                drop.add(i)
                if i != g[0]:
                    check_pairs.append((os.path.join(a.raw, df.loc[i, "path"]), os.path.join(a.raw, df.loc[g[0], "path"]), "conflicting labels"))
                removed.append((df.loc[i, "path"], df.loc[i, "label"], "duplicate with a different label"))
            n_cross += len(g)
    print(f"within-set duplicates: {len(pairs)} pairs; removed {n_same} same-label copies, "
          f"{n_cross} images in conflicting-label groups")

    # 4. overlap with PlantVillage and PlantDoc
    pv_files = sorted(glob.glob(os.path.join(a.pv_root, "Tomato___*", "*")))
    pv_h = []
    for i, p in enumerate(pv_files):
        with Image.open(p) as im:
            pv_h.append(int(phash64(im.convert("RGB"))))
        if (i + 1) % 5000 == 0:
            print(f"  PlantVillage hashed {i + 1}/{len(pv_files)}")
    pv_h = np.array(pv_h, dtype=np.uint64)
    ref = [("PlantVillage", pv_h, pv_files, a.pv_root)]
    if a.plantdoc_root:
        pd_paths = pd.read_csv(a.plantdoc_csv)["path"].tolist()
        pd_h = []
        for p in pd_paths:
            with Image.open(os.path.join(a.plantdoc_root, p)) as im:
                pd_h.append(int(phash64(im.convert("RGB"))))
        ref.append(("PlantDoc", np.array(pd_h, dtype=np.uint64), pd_paths, a.plantdoc_root))
    overlap_log = []
    for name, rh, rpaths, _ in ref:
        best = np.full(n, 64)
        arg = np.zeros(n, dtype=int)
        for s in range(0, n, 500):
            d = np.min(np.stack([hamming(H[s:s + 500, t], rh) for t in range(8)]), axis=0)
            best[s:s + 500] = d.min(1)
            arg[s:s + 500] = d.argmin(1)
        hit = np.where(best <= a.thr)[0]
        for i in hit:
            check_pairs.append((os.path.join(a.raw, df.loc[i, "path"]),
                                rpaths[arg[i]] if name == "PlantVillage" else os.path.join(ref[1][3], rpaths[arg[i]]),
                                f"{name}, dist {best[i]}"))
            if i not in drop:
                drop.add(i)
                removed.append((df.loc[i, "path"], df.loc[i, "label"],
                                f"matches {name} image {os.path.relpath(rpaths[arg[i]], a.pv_root) if name == 'PlantVillage' else rpaths[arg[i]]} (dist {best[i]})"))
        overlap_log.append({"reference": name, "reference_images": len(rh), "min_distance": int(best.min()),
                            "images_within_threshold": int(len(hit))})
        print(f"overlap with {name}: min pHash distance {best.min()}, {len(hit)} images within {a.thr}")

    keep = df.drop(index=sorted(drop)).reset_index(drop=True)
    keep.insert(0, "id", range(len(keep)))

    # 5. outputs
    os.makedirs(a.splits, exist_ok=True)
    keep[["path", "label"]].to_csv(os.path.join(a.splits, "field2_test.csv"), index=False)
    keep.to_csv(os.path.join(a.out, "field2_with_ids.csv"), index=False)
    pd.DataFrame(removed, columns=["path", "label", "reason"]).to_csv(os.path.join(a.out, "field2_removed.csv"), index=False)
    pd.DataFrame(overlap_log).to_csv(os.path.join(a.out, "field2_overlap.csv"), index=False)
    counts = pd.DataFrame({"raw": df["label"].value_counts(), "final": keep["label"].value_counts()}).fillna(0).astype(int)
    counts.index = [CLASSES[i] for i in counts.index]
    counts.to_csv(os.path.join(a.out, "field2_class_counts.csv"))
    print("\nclass counts:\n" + counts.to_string())
    print(f"\nfinal: {len(keep)} of {len(df) + sum(not o for o in ok)} images -> {a.splits}/field2_test.csv")

    rng = np.random.default_rng(42)
    for lab in sorted(keep["label"].unique()):
        rows = keep[keep["label"] == lab]
        pick = rows.iloc[np.sort(rng.choice(len(rows), size=min(a.spot_per_class, len(rows)), replace=False))]
        contact_sheet(pick, a.raw, os.path.join(a.out, f"spotcheck_{lab}_{CLASSES[lab].replace(' ', '_')}.jpg"))
    print(f"spot-check sheets -> {a.out}/spotcheck_*.jpg")
    pair_sheet(check_pairs, os.path.join(a.out, "removed_pairs.jpg"))
    print(f"{len(check_pairs)} removed pairs to confirm by eye -> {a.out}/removed_pairs.jpg")
    if a.cache:
        make_cache(os.path.join(a.splits, "field2_test.csv"), a.raw, a.cache)


if __name__ == "__main__":
    main()
