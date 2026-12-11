"""Data loading shared by all models.

    from data import get_loaders
    train_dl, val_dl, test_dl = get_loaders(fraction=10, image_root=IMAGE_ROOT, splits_dir="splits", seed=0)

Settings follow configs/common.yaml.
"""
import json
import os

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMG_SIZE = 128
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
FRACTIONS = [1, 5, 10, 25, 100]

train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


class LeafDataset(Dataset):
    """Читает csv с колонками path, label. path — относительно image_root (папка raw/color)."""

    def __init__(self, csv_path, image_root, transform):
        self.df = pd.read_csv(csv_path)
        self.image_root = image_root
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        with Image.open(os.path.join(self.image_root, row["path"])) as im:
            img = im.convert("RGB")
        return self.transform(img), int(row["label"])


def load_class_weights(splits_dir="splits"):
    with open(os.path.join(splits_dir, "class_weights.json")) as fh:
        return torch.tensor(json.load(fh)["weights"], dtype=torch.float32)


def _seed_worker(worker_id):
    import random

    import numpy as np
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def get_loaders(fraction, image_root, splits_dir="splits", batch_size=64, num_workers=2, seed=0):
    assert fraction in FRACTIONS, f"fraction должна быть из {FRACTIONS}"
    g = torch.Generator().manual_seed(seed)
    common = dict(batch_size=batch_size, num_workers=num_workers, worker_init_fn=_seed_worker,
                  pin_memory=torch.cuda.is_available())
    train_ds = LeafDataset(os.path.join(splits_dir, f"train_frac{fraction}.csv"), image_root, train_tf)
    val_ds = LeafDataset(os.path.join(splits_dir, "val.csv"), image_root, eval_tf)
    test_ds = LeafDataset(os.path.join(splits_dir, "test.csv"), image_root, eval_tf)
    return (DataLoader(train_ds, shuffle=True, generator=g, **common),
            DataLoader(val_ds, shuffle=False, **common),
            DataLoader(test_ds, shuffle=False, **common))


def get_eval_loader(csv_path, image_root, batch_size=64, num_workers=2):
    """Для любого списка фото (PlantDoc, искажённый test) — без аугментаций. Нужен Роли 5 и evaluate.py."""
    ds = LeafDataset(csv_path, image_root, eval_tf)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
