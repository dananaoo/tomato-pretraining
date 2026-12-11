"""Synthetic corruptions of the PlantVillage test set.

Interface used by evaluate.py: corruptions.get(name, severity) returns a function PIL.Image -> PIL.Image,
applied to the original 256x256 image before the evaluation transform (resize to 128, normalize).

    name        severity 1 / 2 / 3          operation
    blur        sigma = 2 / 4 / 6 px         Gaussian blur
    noise       sigma = 0.08 / 0.16 / 0.24   Gaussian noise, pixels in [0, 1]
    brightness  +0.20 / +0.35 / +0.50        added to V in HSV (Hendrycks and Dietterich, 2019)
    background  alpha = 0.4 / 0.7 / 1.0      background blended with a procedural soil texture

Random draws (noise, texture) are seeded from the image pHash and the corruption name, so every model
sees identical corrupted images. Leaf masks for background replacement come from the segmented
PlantVillage release (see build_bg_masks.py) and are looked up by pHash in bg_masks.npz.
"""
import os
import zlib

import numpy as np
from PIL import Image, ImageFilter

LEVELS = {
    "blur": {1: 2.0, 2: 4.0, 3: 6.0},
    "noise": {1: 0.08, 2: 0.16, 3: 0.24},
    "brightness": {1: 0.20, 2: 0.35, 3: 0.50},
    "background": {1: 0.4, 2: 0.7, 3: 1.0},
}
NAMES = list(LEVELS)
MASK_SIZE = 128
MASK_FILE = os.environ.get("BG_MASKS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "bg_masks.npz"))
MAX_HASH_DIST = 6   # если точного совпадения pHash нет, берём ближайшую маску не дальше 6 бит


# ---------- pHash (то же, что imagehash.phash, но без лишней зависимости) ----------
def phash64(img):
    from scipy.fftpack import dct
    g = np.asarray(img.convert("L").resize((32, 32), Image.LANCZOS), dtype=np.float64)
    d = dct(dct(g, axis=0), axis=1)[:8, :8]
    bits = (d > np.median(d)).flatten()
    return np.uint64(int.from_bytes(np.packbits(bits).tobytes(), "big"))


def _rng(img, name, severity):
    seed = (int(phash64(img)) ^ zlib.crc32(f"{name}{severity}".encode())) % (2**63)
    return np.random.default_rng(seed)


def _to01(img):
    return np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0


def _toimg(a):
    return Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))


# ---------- искажения ----------
def blur(img, sigma):
    return img.convert("RGB").filter(ImageFilter.GaussianBlur(radius=sigma))


def noise(img, std, rng):
    a = _to01(img)
    return _toimg(a + rng.normal(0.0, std, a.shape).astype(np.float32))


def brightness(img, c):
    hsv = np.asarray(img.convert("RGB").convert("HSV"), dtype=np.float32) / 255.0
    hsv[..., 2] = np.clip(hsv[..., 2] + c, 0, 1)
    return Image.fromarray((hsv * 255 + 0.5).astype(np.uint8), "HSV").convert("RGB")


def soil_texture(h, w, rng):
    """Процедурная текстура «земли»: многомасштабный шум в коричневой гамме + мелкие камешки."""
    tex = np.zeros((h, w), np.float32)
    for k, amp in [(4, 1.0), (8, 0.6), (16, 0.4), (32, 0.25), (64, 0.15), (128, 0.1)]:
        small = rng.random((k, k)).astype(np.float32)
        tex += amp * np.asarray(Image.fromarray(small, "F").resize((w, h), Image.BICUBIC))
    tex = (tex - tex.min()) / (np.ptp(tex) + 1e-6)
    dark = np.array([0.20, 0.14, 0.09]) * rng.uniform(0.85, 1.15)
    light = np.array([0.58, 0.45, 0.32]) * rng.uniform(0.85, 1.15)
    rgb = dark + tex[..., None] * (light - dark)
    pebbles = rng.random((h, w)) > 0.995                      # ~0.5% пикселей — светлые крупинки
    pebbles = np.asarray(Image.fromarray(pebbles.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(3))) > 0
    rgb[pebbles] = rgb[pebbles] * 0.65 + 0.35 * np.array([0.70, 0.66, 0.60])
    return rgb.astype(np.float32)


_MASKS = None


def _load_masks():
    global _MASKS
    if _MASKS is None:
        if not os.path.exists(MASK_FILE):
            raise FileNotFoundError(f"нет {MASK_FILE}: положите bg_masks.npz рядом с corruptions.py "
                                    "или задайте путь в переменной окружения BG_MASKS")
        z = np.load(MASK_FILE)
        keys = z["keys"].astype(np.uint64)
        _MASKS = {"keys": keys, "masks": z["masks"], "index": {int(k): i for i, k in enumerate(keys)}}
    return _MASKS


_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def leaf_mask(img):
    """Маска листа (float 0..1, размер как у img) или None, если маска для фото не найдена."""
    M = _load_masks()
    h = phash64(img)
    i = M["index"].get(int(h))
    if i is None:
        dist = _POP[(M["keys"] ^ h).view(np.uint8).reshape(-1, 8)].sum(1)
        j = int(dist.argmin())
        if dist[j] > MAX_HASH_DIST:
            return None
        i = j
    m = np.unpackbits(M["masks"][i])[: MASK_SIZE * MASK_SIZE].reshape(MASK_SIZE, MASK_SIZE)
    m = Image.fromarray(m * 255).resize(img.size, Image.BILINEAR)   # мягкий край ~2 px
    return np.asarray(m, dtype=np.float32)[..., None] / 255.0


_warned = [0]


def background(img, alpha, rng):
    img = img.convert("RGB")
    m = leaf_mask(img)
    if m is None:
        if _warned[0] < 5:
            print("[corruptions] маска не найдена — фото оставлено без замены фона")
            _warned[0] += 1
        return img
    a = _to01(img)
    tex = soil_texture(a.shape[0], a.shape[1], rng)
    bg = (1 - alpha) * a + alpha * tex
    return _toimg(m * a + (1 - m) * bg)


# ---------- интерфейс для evaluate.py ----------
def get(name, severity):
    severity = int(severity)
    if name not in LEVELS:
        raise ValueError(f"неизвестное искажение {name!r}; есть: {NAMES}")
    if severity not in LEVELS[name]:
        raise ValueError(f"severity должна быть 1, 2 или 3, а не {severity}")
    p = LEVELS[name][severity]

    def apply(img):
        if name == "blur":
            return blur(img, p)
        if name == "noise":
            return noise(img, p, _rng(img, name, severity))
        if name == "brightness":
            return brightness(img, p)
        return background(img, p, _rng(img, name, severity))

    apply.__name__ = f"{name}{severity}"
    return apply
