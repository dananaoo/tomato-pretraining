"""Три модели проекта. Все возвращают логиты на 10 классов."""
import torch.nn as nn
from torchvision import models as tvm

MODEL_NAMES = ["small_cnn", "resnet_scratch", "resnet_pre"]


class SmallCNN(nn.Module):
    """Baseline: 4 блока Conv3x3 -> BatchNorm -> ReLU -> MaxPool (32/64/128/256 каналов),
    затем Global Average Pooling -> Dropout(0.3) -> Linear(256, 10).
    Вход 128x128 -> после 4 MaxPool карта 8x8 -> GAP -> вектор из 256 чисел."""

    def __init__(self, num_classes=10, channels=(32, 64, 128, 256), dropout=0.3):
        super().__init__()
        blocks, c_in = [], 3
        for c_out in channels:
            blocks += [
                nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            c_in = c_out
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(c_in, num_classes))

    def forward(self, x):
        return self.head(self.pool(self.features(x)))


def resnet18(weights, num_classes=10):
    """ResNet18 из torchvision. weights=None -> случайная инициализация,
    weights='IMAGENET1K_V1' -> веса, обученные на ImageNet.
    Последний слой (1000 классов ImageNet) заменяем на Linear(512, 10)."""
    m = tvm.resnet18(weights=weights)
    m.fc = nn.Linear(m.fc.in_features, num_classes)  # стандартная инициализация PyTorch
    return m


def get_model(name, num_classes=10):
    if name == "small_cnn":
        return SmallCNN(num_classes)
    if name == "resnet_scratch":
        return resnet18(weights=None, num_classes=num_classes)
    if name == "resnet_pre":
        return resnet18(weights="IMAGENET1K_V1", num_classes=num_classes)
    raise ValueError(f"Неизвестная модель {name}. Есть: {MODEL_NAMES}")


def count_params(model):
    return sum(p.numel() for p in model.parameters())
