"""Construction of the external PlantDoc test set (used only for testing).

    python build_plantdoc.py --plantdoc_root <PlantDoc-Dataset> --pv_root <PlantVillage raw/color>

Steps: map the tomato folders of PlantDoc train/ and test/ to PlantVillage labels; drop images listed in
plantdoc/excluded_manual.csv (slides, collages, drawings); remove near-duplicates by pHash (Hamming
distance <= 4; same label: keep one, different labels: drop the group); check overlap with PlantVillage;
write splits/plantdoc_test.csv and the removal log to results/plantdoc/.
"""
import argparse
import csv
import glob
import os
from collections import Counter, defaultdict

import imagehash
import numpy as np
from PIL import Image

# Нумерация PlantVillage = алфавитный порядок папок Tomato___* (как в splits/*.csv).
PV_CLASSES = [
    "Bacterial spot",          # 0  Tomato___Bacterial_spot
    "Early blight",            # 1  Tomato___Early_blight
    "Late blight",             # 2  Tomato___Late_blight
    "Leaf mold",               # 3  Tomato___Leaf_Mold
    "Septoria leaf spot",      # 4  Tomato___Septoria_leaf_spot
    "Spider mites",            # 5  Tomato___Spider_mites Two-spotted_spider_mite
    "Target spot",             # 6  Tomato___Target_Spot
    "Yellow Leaf Curl Virus",  # 7  Tomato___Tomato_Yellow_Leaf_Curl_Virus
    "Mosaic virus",            # 8  Tomato___Tomato_mosaic_virus
    "Healthy",                 # 9  Tomato___healthy
]

# Папка PlantDoc -> метка PlantVillage. Target Spot (6) в PlantDoc нет.
PLANTDOC_TO_PV = {
    "Tomato leaf bacterial spot": 0,
    "Tomato Early blight leaf": 1,
    "Tomato leaf late blight": 2,
    "Tomato mold leaf": 3,
    "Tomato Septoria leaf spot": 4,
    "Tomato two spotted spider mites leaf": 5,
    "Tomato leaf yellow virus": 7,
    "Tomato leaf mosaic virus": 8,
    "Tomato leaf": 9,
}

DUP_THRESHOLD = 4      # внутри PlantDoc: <= 4 бита из 64 — то же фото (пересжатое, отражённое, с подписью)
PV_DUP_THRESHOLD = 2   # PlantDoc vs PlantVillage: тот же порог, что у Dana при дедупликации PlantVillage
HERE = os.path.dirname(os.path.abspath(__file__))


def phash_bits(path):
    with Image.open(path) as im:
        return imagehash.phash(im.convert("RGB")).hash.flatten()


def hamming(a, b):
    return (a[:, None, :] != b[None, :, :]).sum(-1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--plantdoc_root", required=True, help="папка с клоном PlantDoc-Dataset (внутри train/ и test/)")
    ap.add_argument("--pv_root", default=None, help="raw/color PlantVillage — для проверки пересечений (необязательно)")
    ap.add_argument("--out_dir", default=os.path.join(HERE, "splits"))
    ap.add_argument("--report_dir", default=os.path.join(HERE, "results", "plantdoc"))
    ap.add_argument("--excluded", default=os.path.join(HERE, "plantdoc", "excluded_manual.csv"))
    args = ap.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.report_dir, exist_ok=True)

    # 1. все томатные фото PlantDoc
    items = []
    for split in ["train", "test"]:
        for folder, label in sorted(PLANTDOC_TO_PV.items()):
            d = os.path.join(args.plantdoc_root, split, folder)
            if not os.path.isdir(d):
                if split == "train":
                    raise SystemExit(f"нет папки {d}: проверьте --plantdoc_root")
                continue  # в test/ PlantDoc нет папки spider mites — это нормально
            for f in sorted(os.listdir(d)):
                items.append({"path": f"{split}/{folder}/{f}", "folder": folder, "label": label})
    n_raw = Counter(it["label"] for it in items)
    log = []  # (path, label, reason)

    # 2. ручное исключение
    with open(args.excluded) as fh:
        manual = {r["path"]: r["reason"] for r in csv.DictReader(fh)}
    missing = set(manual) - {it["path"] for it in items}
    if missing:
        raise SystemExit(f"в excluded_manual.csv есть пути, которых нет в PlantDoc: {sorted(missing)[:3]}")
    kept = []
    for it in items:
        if it["path"] in manual:
            log.append((it["path"], it["label"], manual[it["path"]]))
        else:
            kept.append(it)
    n_after_manual = Counter(it["label"] for it in kept)

    # 3. дубли внутри PlantDoc
    H = np.array([phash_bits(os.path.join(args.plantdoc_root, it["path"])) for it in kept])
    D = hamming(H, H)
    parent = list(range(len(kept)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in zip(*np.where(np.triu(D <= DUP_THRESHOLD, 1))):
        parent[find(i)] = find(j)
    groups = defaultdict(list)
    for i in range(len(kept)):
        groups[find(i)].append(i)
    keep_idx = []
    for g in groups.values():
        g = sorted(g)
        labels = {kept[i]["label"] for i in g}
        if len(g) == 1:
            keep_idx.append(g[0])
        elif len(labels) > 1:
            for i in g:
                log.append((kept[i]["path"], kept[i]["label"], "duplicate_conflicting_labels"))
        else:
            # одинаковая метка: оставляем одно фото (из test/ PlantDoc, если есть, иначе первое по алфавиту)
            best = sorted(g, key=lambda i: (not kept[i]["path"].startswith("test/"), kept[i]["path"]))[0]
            keep_idx.append(best)
            for i in g:
                if i != best:
                    log.append((kept[i]["path"], kept[i]["label"], "duplicate_same_label"))
    keep_idx.sort()
    final = [kept[i] for i in keep_idx]
    Hf = H[keep_idx]

    # 4. пересечение с PlantVillage
    pv_note = "не проверялось (нет --pv_root)"
    if args.pv_root:
        pv_paths = sorted(glob.glob(os.path.join(args.pv_root, "Tomato___*", "*")))
        Hpv = np.array([phash_bits(p) for p in pv_paths])
        dmin = hamming(Hf, Hpv).min(1)
        hits = np.where(dmin <= PV_DUP_THRESHOLD)[0]
        for i in hits:
            log.append((final[i]["path"], final[i]["label"], "same_photo_as_plantvillage"))
        final = [it for k, it in enumerate(final) if k not in set(hits)]
        pv_note = f"проверено на {len(pv_paths)} фото PlantVillage: совпадений {len(hits)} (min pHash-расстояние {int(dmin.min())})"

    # 5. запись
    out_csv = os.path.join(args.out_dir, "plantdoc_test.csv")
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "label"])
        for it in final:
            w.writerow([it["path"], it["label"]])

    n_final = Counter(it["label"] for it in final)
    folder_of = {v: k for k, v in PLANTDOC_TO_PV.items()}
    with open(os.path.join(args.report_dir, "plantdoc_class_counts.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["label", "pv_class", "plantdoc_folder", "raw", "after_manual", "final"])
        for lab, name in enumerate(PV_CLASSES):
            w.writerow([lab, name, folder_of.get(lab, "— (нет в PlantDoc)"),
                        n_raw.get(lab, 0), n_after_manual.get(lab, 0), n_final.get(lab, 0)])
    with open(os.path.join(args.report_dir, "plantdoc_removed.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "label", "reason"])
        w.writerows(sorted(log))

    print(f"PlantDoc томат: {len(items)} фото -> {len(final)} в {out_csv}")
    print("удалено:", dict(Counter(r[2] for r in log)))
    print("PlantVillage:", pv_note)
    print(f"{'класс':24s} {'было':>5s} {'после ручного':>14s} {'итог':>5s}")
    for lab, name in enumerate(PV_CLASSES):
        print(f"{lab} {name:22s} {n_raw.get(lab, 0):5d} {n_after_manual.get(lab, 0):14d} {n_final.get(lab, 0):5d}")
    present = sorted(n_final)
    print(f"классов в наборе: {len(present)} -> macro-F1 в evaluate.py считается по ним: {present}")


if __name__ == "__main__":
    main()
