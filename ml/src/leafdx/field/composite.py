"""Lab leaves on real field backgrounds (Phase 8, method DB; docs/field3.md §4).

Lab (PlantVillage) photos show one leaf on a plain background. ``leaf_mask`` separates the
leaf from that background by its colour distance from the image border; ``backgrounds`` cuts
224 x 224 crops out of FieldPlant *training* photos away from every annotated leaf box, so the
pasted background never contains a labelled leaf; ``composite`` pastes each lab image's leaf
onto a random background with probability ``p``. Labels are unchanged.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy import ndimage

from leafdx.field.data import SIZE, ImageSet

FIELDPLANT_ARCHIVE = Path("data/downloads/fieldplant/fieldplant.zip")


def leaf_mask(img: np.ndarray, thresh: float = 45.0) -> np.ndarray | None:
    """Soft (H, W) mask in [0, 1] of the leaf in a plain-background lab image, or None when
    the separation is unreliable (leaf under 8% or over 85% of the image)."""
    x = img.astype(np.float32)
    border = np.concatenate(
        [
            x[:6].reshape(-1, 3),
            x[-6:].reshape(-1, 3),
            x[:, :6].reshape(-1, 3),
            x[:, -6:].reshape(-1, 3),
        ]
    )
    bg = np.median(border, axis=0)
    fg = np.linalg.norm(x - bg, axis=2) > thresh
    fg = ndimage.binary_opening(fg, iterations=2)
    lab, n = ndimage.label(fg)
    if n == 0:
        return None
    sizes = ndimage.sum(fg, lab, range(1, n + 1))
    fg = ndimage.binary_fill_holes(lab == (int(np.argmax(sizes)) + 1))
    share = fg.mean()
    if share < 0.08 or share > 0.85:
        return None
    soft = ndimage.gaussian_filter(fg.astype(np.float32), 1.5)
    return np.clip(soft, 0.0, 1.0)


def backgrounds(
    data_root: Path, n: int, seed: int, train_csv: Path = Path("manifests/fieldplant/train.csv")
) -> np.ndarray:
    """``n`` crops (224 x 224 uint8) from FieldPlant-train photos that overlap no annotated
    box of their photo (any class, mapped or not)."""
    photos = sorted(pd.read_csv(train_csv)["source_image"].unique())
    with zipfile.ZipFile(FIELDPLANT_ARCHIVE) as z:
        ann = pd.read_csv(z.open("train/_annotations.csv"))
    boxes = {f: g[["xmin", "ymin", "xmax", "ymax"]].to_numpy() for f, g in ann.groupby("filename")}
    rng = np.random.default_rng(seed)
    out: list[np.ndarray] = []
    src = data_root / "raw" / "fieldplant" / "photos"
    tries = 0
    while len(out) < n and tries < 50 * n:
        tries += 1
        f = photos[int(rng.integers(len(photos)))]
        img = ImageOps.exif_transpose(Image.open(src / f)).convert("RGB")
        w, h = img.size
        side = int(rng.uniform(0.2, 0.5) * min(w, h))
        x0, y0 = int(rng.integers(0, w - side + 1)), int(rng.integers(0, h - side + 1))
        b = boxes.get(f, np.empty((0, 4)))
        hit = (b[:, 0] < x0 + side) & (b[:, 2] > x0) & (b[:, 1] < y0 + side) & (b[:, 3] > y0)
        if hit.any():
            continue
        crop = img.crop((x0, y0, x0 + side, y0 + side)).resize((SIZE, SIZE), Image.BILINEAR)
        out.append(np.asarray(crop, dtype=np.uint8))
    if len(out) < n:
        raise SystemExit(f"found only {len(out)} leaf-free background crops of {n}")
    return np.stack(out)


def composite(s: ImageSet, bgs: np.ndarray, p: float, seed: int) -> tuple[ImageSet, int]:
    """Copy of ``s`` in which each image is, with probability ``p`` and when its leaf can be
    separated, pasted onto a random background. Returns the set and the number pasted."""
    rng = np.random.default_rng(seed)
    x = s.x.copy()
    pasted = 0
    for i in range(len(x)):
        if rng.random() >= p:
            continue
        m = leaf_mask(x[i])
        if m is None:
            continue
        bg = bgs[int(rng.integers(len(bgs)))].astype(np.float32)
        if rng.random() < 0.5:
            bg = bg[:, ::-1]
        x[i] = np.clip(m[..., None] * x[i] + (1 - m[..., None]) * bg, 0, 255).astype(np.uint8)
        pasted += 1
    return ImageSet(s.name + f"_bg{seed}", x, s.y, s.paths), pasted
