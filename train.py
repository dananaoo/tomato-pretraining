"""Training script shared by all models.

Protocol (configs/common.yaml): AdamW with class-weighted cross-entropy, step budget with linear
warmup and cosine decay, validation every 100 steps, early stopping on validation loss; the
checkpoint with the lowest validation loss is kept. The test set is not used here.

Examples:
    python train.py --model resnet_scratch --fraction 10 --lr 3e-4 --mode tune --image_root <raw/color>
    python train.py --model resnet_scratch --fraction 5 --seed 1 --mode final --image_root <raw/color>
    python train.py collect          # merge per-run JSON files into results/*.csv
"""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from data import get_loaders, load_class_weights  # noqa: E402
from models import get_model  # noqa: E402

RESULT_FIELDS = ["run_name", "mode", "model", "fraction", "seed", "lr", "best_step", "steps_trained",
                 "best_val_loss", "val_acc", "val_macro_f1", "time_min", "gpu", "code_version"]


# ---------------------------------------------------------------- утилиты
def load_config(project, model_name):
    with open(os.path.join(project, "configs", "common.yaml")) as fh:
        cfg = yaml.safe_load(fh)
    with open(os.path.join(project, "configs", f"{model_name}.yaml")) as fh:
        cfg.update(yaml.safe_load(fh))
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def code_version():
    """Короткий хэш кода. Одинаковый хэш = прогоны сделаны одним и тем же кодом."""
    h = hashlib.md5()
    for f in ["train.py", "models.py", "data.py", "configs/common.yaml"]:
        p = os.path.join(HERE, f)
        if os.path.exists(p):
            h.update(open(p, "rb").read())
    return h.hexdigest()[:8]


def lr_lambda(warmup, max_steps):
    """Множитель к lr: линейный разогрев 0 -> 1 за warmup шагов, потом cosine 1 -> 0 к max_steps."""
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, max_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return f


def auto_lr(project, model_name, fraction):
    """Протокол: lr, выбранный на 10%, -> для 1/5/10%; lr, выбранный на 100%, -> для 25/100%."""
    path = os.path.join(project, "results", "chosen_lr.json")
    if not os.path.exists(path):
        sys.exit("Нет results/chosen_lr.json — сначала подбор lr и select_lr.py, или укажите --lr явно")
    chosen = json.load(open(path))[model_name]
    return chosen["10"] if fraction <= 10 else chosen["100"]


def run_file(project, mode, run_name):
    """Каждый прогон пишет СВОЙ файл results/runs/<mode>/<run_name>.json.
    Общую таблицу из них собирает collect_results() — так одновременные прогоны
    разных людей на одном Google Drive не затирают строки друг друга."""
    return os.path.join(project, "results", "runs", mode, f"{run_name}.json")


def collect_results(project):
    """Собирает results/tuning.csv и results/main_results.csv из файлов results/runs/."""
    import glob
    import pandas as pd
    out = {}
    for mode, name in [("tune", "tuning.csv"), ("final", "main_results.csv")]:
        files = sorted(glob.glob(os.path.join(project, "results", "runs", mode, "*.json")))
        if files:
            df = pd.DataFrame([json.load(open(f)) for f in files])[RESULT_FIELDS]
            df = df.sort_values(["model", "fraction", "seed", "lr"]).reset_index(drop=True)
            df.to_csv(os.path.join(project, "results", name), index=False)
            out[mode] = df
    return out


# ---------------------------------------------------------------- валидация
@torch.no_grad()
def evaluate(model, loader, criterion, device, amp):
    model.eval()
    total_loss, n, preds, labels = 0.0, 0, [], []
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            logits = model(x)
        total_loss += criterion(logits.float(), y).item() * len(y)
        n += len(y)
        preds.append(logits.argmax(1).cpu())
        labels.append(y.cpu())
    preds, labels = torch.cat(preds).numpy(), torch.cat(labels).numpy()
    model.train()
    return {"loss": total_loss / n,
            "acc": float((preds == labels).mean()),
            "macro_f1": float(f1_score(labels, preds, average="macro"))}


# ---------------------------------------------------------------- обучение
def train(args):
    cfg = load_config(args.project, args.model)
    tr = cfg["train"]
    if args.max_steps:  # только для быстрой отладки
        tr["max_steps"] = args.max_steps
    if args.eval_every:
        tr["eval_every_steps"] = args.eval_every
    if args.min_steps is not None:
        tr["min_steps"] = args.min_steps

    if args.mode == "tune":
        seed = cfg["tuning"]["seed"]
        run_name = f"tune_{args.model}_frac{args.fraction}_lr{args.lr:g}"
    elif args.mode == "final":
        seed = args.seed
        run_name = f"{args.model}_frac{args.fraction}_seed{seed}"
    else:  # debug: ничего не пишет в общие таблицы
        seed = args.seed
        run_name = f"debug_{args.model}_frac{args.fraction}_seed{seed}"
    out_file = run_file(args.project, args.mode, run_name)
    lr = args.lr if args.lr is not None else auto_lr(args.project, args.model, args.fraction)

    for d in ["logs", "checkpoints", os.path.join("results", "runs", args.mode)]:
        os.makedirs(os.path.join(args.project, d), exist_ok=True)
    if args.skip_existing and os.path.exists(out_file):
        print(f"[skip] {run_name} уже сделан")
        return None

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(tr["amp"]) and device.type == "cuda"
    splits_dir = os.path.join(args.project, "splits")
    train_dl, val_dl, _ = get_loaders(args.fraction, args.image_root, splits_dir=splits_dir,
                                      batch_size=cfg["data"]["batch_size"],
                                      num_workers=cfg["data"]["num_workers"], seed=seed)

    model = get_model(args.model, cfg["model"]["num_classes"]).to(device)
    criterion = nn.CrossEntropyLoss(weight=load_class_weights(splits_dir).to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg["optim"]["weight_decay"],
                            betas=tuple(cfg["optim"]["betas"]))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(cfg["schedule"]["warmup_steps"], tr["max_steps"]))
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    ckpt_path = os.path.join(args.project, "checkpoints", f"{run_name}.pt")
    log_path = os.path.join(args.project, "logs", f"{run_name}.csv")
    log = open(log_path, "w", newline="")
    log_w = csv.writer(log)
    log_w.writerow(["step", "epoch", "lr", "train_loss", "val_loss", "val_acc", "val_macro_f1"])

    print(f"{run_name}: {len(train_dl.dataset)} фото train, lr={lr:g}, seed={seed}, device={device}")
    best = {"loss": float("inf")}
    best_step, bad_evals, step, epoch, running, t0 = 0, 0, 0, 0, [], time.time()
    model.train()
    stop = False
    while not stop:
        epoch += 1
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                loss = criterion(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            running.append(loss.item())

            if step % tr["eval_every_steps"] == 0 or step == tr["max_steps"]:
                v = evaluate(model, val_dl, criterion, device, amp)
                log_w.writerow([step, epoch, f"{sched.get_last_lr()[0]:.3e}", f"{np.mean(running):.4f}",
                                f"{v['loss']:.4f}", f"{v['acc']:.4f}", f"{v['macro_f1']:.4f}"])
                log.flush()
                running = []
                if v["loss"] < best["loss"]:
                    best, best_step, bad_evals = v, step, 0
                    torch.save({"model": args.model, "state_dict": model.state_dict(), "step": step,
                                "lr": lr, "seed": seed, "fraction": args.fraction, "val": v}, ckpt_path)
                else:
                    bad_evals += 1
                if args.verbose:
                    print(f"  step {step:5d} | val loss {v['loss']:.4f} acc {v['acc']:.4f} "
                          f"F1 {v['macro_f1']:.4f}{'  *' if best_step == step else ''}")
                if step >= tr["min_steps"] and bad_evals >= tr["patience_evals"]:
                    stop = True
            if step >= tr["max_steps"]:
                stop = True
            if stop:
                break
    log.close()

    row = {"run_name": run_name, "mode": args.mode, "model": args.model, "fraction": args.fraction,
           "seed": seed, "lr": lr, "best_step": best_step, "steps_trained": step,
           "best_val_loss": round(best["loss"], 5), "val_acc": round(best["acc"], 5),
           "val_macro_f1": round(best["macro_f1"], 5), "time_min": round((time.time() - t0) / 60, 2),
           "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
           "code_version": code_version()}
    with open(out_file, "w") as fh:
        json.dump(row, fh, indent=1)
    print(f"готово: лучший шаг {best_step}/{step}, val F1 {best['macro_f1']:.4f}, {row['time_min']} мин")
    return row


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["small_cnn", "resnet_scratch", "resnet_pre"])
    ap.add_argument("--fraction", type=int, required=True, choices=[1, 5, 10, 25, 100])
    ap.add_argument("--mode", default="final", choices=["tune", "final", "debug"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=None, help="по умолчанию — из results/chosen_lr.json")
    ap.add_argument("--project", default=HERE, help="папка со splits/, configs/, results/")
    ap.add_argument("--image_root", required=True, help="папка raw/color с фото")
    ap.add_argument("--skip_existing", action="store_true", help="не повторять уже записанные прогоны")
    ap.add_argument("--verbose", action="store_true")
    # только для отладки (mode=debug):
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--eval_every", type=int, default=None)
    ap.add_argument("--min_steps", type=int, default=None)
    args = ap.parse_args(argv)
    if args.mode == "tune" and args.lr is None:
        ap.error("в режиме tune укажите --lr")
    if args.mode != "debug" and (args.max_steps or args.eval_every or args.min_steps is not None):
        ap.error("--max_steps/--eval_every/--min_steps разрешены только в --mode debug (протокол)")
    return args


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "collect":   # python train.py collect [--project P]
        proj = sys.argv[sys.argv.index("--project") + 1] if "--project" in sys.argv else HERE
        for mode, df in collect_results(proj).items():
            print(f"{mode}: {len(df)} прогонов")
    else:
        train(parse_args())
