"""Evaluation of saved checkpoints on any image list (CSV with columns path, label).

    python evaluate.py --csv splits/test.csv --test_set pv_test --image_root <raw/color>
    python evaluate.py --csv splits/plantdoc_test.csv --test_set plantdoc --image_root <PlantDoc>
    python evaluate.py --csv splits/test.csv --test_set pv_test --corruption blur --severity 2 --image_root <raw/color>

Metrics are appended to results/eval_results.csv; per-image predictions are saved to preds/ for bootstrap.
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from torchvision import transforms

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from data import LeafDataset, eval_tf  # noqa: E402
from models import get_model  # noqa: E402

FIELDS = ["run_name", "model", "fraction", "seed", "test_set", "corruption", "severity",
          "n_images", "n_classes", "acc", "macro_f1"]


def load_checkpoint(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    # для resnet_pre веса ImageNet не нужны: сразу грузим свои обученные
    name = "resnet_scratch" if ck["model"] == "resnet_pre" else ck["model"]
    model = get_model(name).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


@torch.no_grad()
def predict(model, loader, device):
    ys, ps, probs = [], [], []
    for x, y in loader:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(x.to(device))
        p = logits.float().softmax(1).cpu()
        ys.append(y)
        ps.append(p.argmax(1))
        probs.append(p)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy(), torch.cat(probs).numpy()


def metrics(y_true, y_pred):
    """macro-F1 считается по классам, которые есть в наборе (у PlantDoc их 9, Target Spot нет).
    Предсказание отсутствующего класса всё равно засчитывается как ошибка."""
    labels = np.unique(y_true)
    return {"acc": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro")),
            "n_classes": len(labels)}


def make_loader(csv_path, image_root, corruption=None, severity=None, batch_size=128, num_workers=2):
    tf = eval_tf
    if corruption:
        import corruptions  # файл Роли 5
        tf = transforms.Compose([transforms.Lambda(corruptions.get(corruption, severity)), eval_tf])
    ds = LeafDataset(csv_path, image_root, tf)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)


def done_keys(path):
    if not os.path.exists(path):
        return set()
    with open(path) as fh:
        return {(r["run_name"], r["test_set"], r["corruption"], r["severity"]) for r in csv.DictReader(fh)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--test_set", required=True, help="имя набора: pv_test, plantdoc, ...")
    ap.add_argument("--image_root", required=True)
    ap.add_argument("--project", default=HERE)
    ap.add_argument("--checkpoints", default=None, help="glob; по умолчанию все финальные checkpoints/*.pt")
    ap.add_argument("--corruption", default="")
    ap.add_argument("--severity", default="")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    pattern = args.checkpoints or os.path.join(args.project, "checkpoints", "*.pt")
    paths = sorted(p for p in glob.glob(pattern)
                   if not os.path.basename(p).startswith(("tune_", "debug_")) or args.checkpoints)
    if not paths:
        sys.exit(f"нет чекпоинтов по шаблону {pattern}")
    out = args.out or os.path.join(args.project, "results", "eval_results.csv")
    pred_dir = os.path.join(args.project, "preds")
    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    done = done_keys(out)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = make_loader(args.csv, args.image_root, args.corruption or None,
                         int(args.severity) if args.severity else None)
    for p in paths:
        run = os.path.basename(p)[:-3]
        key = (run, args.test_set, args.corruption, str(args.severity))
        if key in done:
            print(f"[skip] {run} / {args.test_set} {args.corruption}{args.severity}")
            continue
        model, ck = load_checkpoint(p, device)
        y, yhat, prob = predict(model, loader, device)
        m = metrics(y, yhat)
        tag = f"{run}__{args.test_set}" + (f"__{args.corruption}{args.severity}" if args.corruption else "")
        np.savez_compressed(os.path.join(pred_dir, f"{tag}.npz"), y_true=y, y_pred=yhat, probs=prob)
        row = {"run_name": run, "model": ck["model"], "fraction": ck["fraction"], "seed": ck["seed"],
               "test_set": args.test_set, "corruption": args.corruption, "severity": args.severity,
               "n_images": len(y), "n_classes": m["n_classes"],
               "acc": round(m["acc"], 5), "macro_f1": round(m["macro_f1"], 5)}
        new = not os.path.exists(out)
        with open(out, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
        print(f"{run:35s} {args.test_set} {args.corruption}{args.severity}: "
              f"acc {m['acc']:.4f}  macro-F1 {m['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
