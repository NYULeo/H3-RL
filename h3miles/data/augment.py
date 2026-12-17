"""Reference augmentation (RefAlign/Saber-style) to break the 2D copy-paste shortcut during SFT.

Applied only to the appearance references (scene, object, panorama), never to the white-model render, whose pixels
must stay aligned with the target.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageEnhance


@dataclass
class AugmentConfig:
    """Saber-style reference augmentation for the augmented SFT rows (variant 0 is always clean)."""

    ref_drop_prob: float = 0.3  # per scene/object reference
    min_scene_refs: int = 1
    min_object_refs: int = 1
    panorama_drop_prob: float = 0.3
    crop_scale_min: float = 0.75
    rotate_degrees: float = 8.0
    brightness: float = 0.1
    contrast: float = 0.1
    saturation: float = 0.1
    hue: float = 0.0
    mask_prob: float = 0.3
    mask_max_fraction: float = 0.2
    shuffle_within_role: bool = True


def drop_references(items: list, rng: np.random.Generator, drop_prob: float, keep_min: int) -> list:
    """Drop each item with ``drop_prob`` while keeping at least ``keep_min`` (when there are that many)."""
    if not items:
        return items
    keep = [rng.random() >= drop_prob for _ in items]
    need = min(keep_min, len(items)) - sum(keep)
    if need > 0:
        dropped = [i for i, k in enumerate(keep) if not k]
        for i in rng.choice(dropped, size=need, replace=False):
            keep[int(i)] = True
    return [item for item, k in zip(items, keep, strict=True) if k]


def augment_image(image: Image.Image, cfg: AugmentConfig, rng: np.random.Generator) -> Image.Image:
    image = _random_resized_crop(image, cfg.crop_scale_min, rng)
    if cfg.rotate_degrees > 0:
        angle = float(rng.uniform(-cfg.rotate_degrees, cfg.rotate_degrees))
        image = image.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(127, 127, 127))
    image = _color_jitter(image, cfg, rng)
    if cfg.mask_prob > 0 and rng.random() < cfg.mask_prob:
        image = _random_mask(image, cfg.mask_max_fraction, rng)
    return image


def _random_resized_crop(image: Image.Image, scale_min: float, rng: np.random.Generator) -> Image.Image:
    if scale_min >= 1.0:
        return image
    width, height = image.size
    scale = float(rng.uniform(scale_min, 1.0))
    crop_w, crop_h = max(1, int(width * scale)), max(1, int(height * scale))
    left = int(rng.integers(0, width - crop_w + 1))
    top = int(rng.integers(0, height - crop_h + 1))
    return image.crop((left, top, left + crop_w, top + crop_h)).resize((width, height), Image.Resampling.BICUBIC)


def _color_jitter(image: Image.Image, cfg: AugmentConfig, rng: np.random.Generator) -> Image.Image:
    for amount, enhancer in (
        (cfg.brightness, ImageEnhance.Brightness),
        (cfg.contrast, ImageEnhance.Contrast),
        (cfg.saturation, ImageEnhance.Color),
    ):
        if amount > 0:
            image = enhancer(image).enhance(float(rng.uniform(1 - amount, 1 + amount)))
    if cfg.hue > 0:
        hsv = np.asarray(image.convert("HSV")).copy()
        shift = int(rng.uniform(-cfg.hue, cfg.hue) * 255)
        hsv[..., 0] = (hsv[..., 0].astype(np.int16) + shift) % 256
        image = Image.fromarray(hsv, mode="HSV").convert("RGB")
    return image


def _random_mask(image: Image.Image, max_fraction: float, rng: np.random.Generator) -> Image.Image:
    arr = np.asarray(image).copy()
    height, width = arr.shape[:2]
    area = float(rng.uniform(0.02, max_fraction)) * height * width
    aspect = float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
    mh = int(min(height, max(1, round((area / aspect) ** 0.5))))
    mw = int(min(width, max(1, round((area * aspect) ** 0.5))))
    top = int(rng.integers(0, height - mh + 1))
    left = int(rng.integers(0, width - mw + 1))
    arr[top : top + mh, left : left + mw] = 127
    return Image.fromarray(arr)
