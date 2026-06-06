# -*- coding: utf-8 -*-
"""生成少量占位图，用来验证训练和推理流程"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter

PROJECT_DIR = Path(__file__).parent

INK_CAPTIONS = [
    "misty mountains and pine trees, ink wash technique",
    "lone boat on calm river, minimalist white space",
    "waterfall plunging from cliff, bold brush strokes",
    "bamboo grove in fog, delicate ink lines",
    "small pavilion on hilltop, horizontal scroll composition",
    "snow-covered peaks, fisherman in straw cloak",
    "lotus pond with leaves, light ink on rice paper",
    "crane flying over pine trees, Song dynasty style",
    "rocky stream with moss, wet ink texture",
    "distant temple in clouds, ethereal atmosphere",
    "willow trees by lake shore, gentle ripples",
    "steep cliff and pine, vertical scroll composition",
    "moon over quiet courtyard, silver ink tones",
    "autumn maple leaves by river, melancholy mood",
    "layered green mountains, swift boat in gorge",
    "empty mountains after rain, serene landscape",
    "desert horizon with lone smoke, frontier scene",
    "plum blossom branch, sparse composition",
    "fishing village at dusk, soft ink gradients",
    "ancient pine on cliff edge, dramatic contrast",
]

REAL_CAPTIONS = [
    "photorealistic mountain landscape at sunset",
    "detailed portrait of a young woman, studio lighting",
    "city street at night with neon reflections",
    "close-up of a red rose with water droplets",
    "aerial view of coastline and ocean waves",
    "medieval castle on green hillside, realistic painting",
    "forest path with sunlight filtering through trees",
    "snowy village with warm window lights",
    "macro photo of butterfly on flower",
    "dramatic storm clouds over wheat field",
    "realistic oil painting of harbor at dawn",
    "modern architecture glass building reflection",
    "wild horses running across prairie",
    "underwater coral reef with colorful fish",
    "autumn forest with vivid orange leaves",
]


def gen_ink_image(size=512, seed=0):
    rng = random.Random(seed)
    img = Image.new("RGB", (size, size), (245, 242, 235))
    draw = ImageDraw.Draw(img, "RGBA")
    for _ in range(rng.randint(2, 4)):
        y = rng.randint(size // 4, size // 2)
        pts = [(0, y)]
        for x in range(0, size + 1, size // 8):
            pts.append((x, y + rng.randint(-30, 30)))
        pts += [(size, size), (0, size)]
        gray = rng.randint(160, 210)
        draw.polygon(pts, fill=(gray, gray, gray, rng.randint(60, 120)))
    for _ in range(rng.randint(3, 8)):
        cx, cy = rng.randint(50, size - 50), rng.randint(size // 2, size - 80)
        for i in range(5, 0, -1):
            rx, ry = rng.randint(20, 60), rng.randint(30, 90)
            a = int(rng.randint(100, 220) * (i / 5) * 0.3)
            draw.ellipse([cx - rx * i / 5, cy - ry * i / 5, cx + rx * i / 5, cy + ry * i / 5], fill=(a, a, a))
    arr = np.array(img.filter(ImageFilter.GaussianBlur(1.2)), dtype=np.float32) * 0.95 + 12
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def gen_real_image(size=512, seed=0):
    rng = random.Random(seed)
    c1 = np.array([rng.randint(0, 255) for _ in range(3)])
    c2 = np.array([rng.randint(0, 255) for _ in range(3)])
    arr = np.zeros((size, size, 3), dtype=np.float32)
    for y in range(size):
        arr[y, :] = c1 * (1 - y / size) + c2 * (y / size)
    img = Image.fromarray(arr.astype(np.uint8))
    draw = ImageDraw.Draw(img)
    for _ in range(rng.randint(5, 12)):
        x, y, r = rng.randint(0, size), rng.randint(0, size), rng.randint(10, 80)
        draw.ellipse([x - r, y - r, x + r, y + r], fill=tuple(rng.randint(0, 255) for _ in range(3)))
    return img.filter(ImageFilter.GaussianBlur(0.8))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ink-count", type=int, default=20)
    p.add_argument("--real-count", type=int, default=15)
    args = p.parse_args()

    ink_dir = PROJECT_DIR / "data" / "ink_wash" / "images"
    ink_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(args.ink_count):
        fn = f"ink_{i:03d}.jpg"
        gen_ink_image(seed=i * 17 + 3).save(ink_dir / fn, quality=92)
        rows.append({"image_path": fn, "caption": INK_CAPTIONS[i % len(INK_CAPTIONS)]})
    pd.DataFrame(rows).to_csv(PROJECT_DIR / "data" / "ink_wash" / "metadata.csv", index=False)
    print(f"水墨: {args.ink_count} 张 -> data/ink_wash")

    real_dir = PROJECT_DIR / "data" / "realistic" / "images"
    real_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(args.real_count):
        fn = f"real_{i:03d}.jpg"
        gen_real_image(seed=i * 23 + 7).save(real_dir / fn, quality=92)
        rows.append({"image_path": fn, "caption": REAL_CAPTIONS[i % len(REAL_CAPTIONS)]})
    pd.DataFrame(rows).to_parquet(PROJECT_DIR / "data" / "realistic" / "metadata.parquet", index=False)
    print(f"写实: {args.real_count} 张 -> data/realistic")


if __name__ == "__main__":
    main()
