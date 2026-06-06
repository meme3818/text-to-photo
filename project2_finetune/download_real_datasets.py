# -*- coding: utf-8 -*-
"""从 Hugging Face 拉取训练数据，整理成项目需要的 csv/parquet 格式"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

PROJECT_DIR = Path(__file__).parent

INK_HF = "zqman/Text2image-ChinesePainting"
REAL_HF = "ethz/food101"

INK_PREFIX = "Chinese ink wash painting, traditional shuimo landscape"
REAL_PREFIX = "photorealistic food photography"


def shorten_caption(text: str, max_len: int = 180) -> str:
    # 原始描述偏长，截一下避免超过 CLIP 长度限制
    text = re.sub(r"\s+", " ", str(text).strip())
    if len(text) <= max_len:
        return text
    cut = text[:max_len]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut + "..."


def label_to_caption(label: str) -> str:
    name = str(label).replace("_", " ").strip()
    return f"{REAL_PREFIX}, {name}, studio lighting, high detail, sharp focus"


def backup_demo_data(data_root: Path):
    demo = data_root.parent / f"{data_root.name}_demo_backup"
    if data_root.exists() and not demo.exists():
        shutil.copytree(data_root, demo)
        print(f"已备份演示数据 -> {demo}")


def save_image(img, path: Path, min_size: int = 512):
    if not isinstance(img, Image.Image):
        img = Image.open(img)
    img = img.convert("RGB")
    w, h = img.size
    if min(w, h) < min_size:
        scale = min_size / min(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, quality=92)


def load_hf_dataset(name: str, config: str | None = None, split: str = "train", streaming: bool = False):
    # 直连失败就换 hf-mirror
    from datasets import load_dataset

    endpoints = [None, "https://hf-mirror.com"]
    last_err = None
    for ep in endpoints:
        if ep:
            import os
            os.environ["HF_ENDPOINT"] = ep
            print(f"  重试镜像: {ep}")
        else:
            import os
            os.environ.pop("HF_ENDPOINT", None)
        try:
            kwargs = {"split": split, "streaming": streaming}
            if config:
                return load_dataset(name, config, **kwargs)
            return load_dataset(name, **kwargs)
        except Exception as e:
            last_err = e
    raise last_err


def download_ink_wash(out_dir: Path, max_samples: int | None = None, backup: bool = True):
    if backup:
        backup_demo_data(out_dir)

    print(f"下载水墨数据集: {INK_HF}")
    ds = load_hf_dataset(INK_HF, split="train")
    n = len(ds) if max_samples is None else min(max_samples, len(ds))

    img_dir = out_dir / "images"
    if img_dir.exists():
        shutil.rmtree(img_dir)
    img_dir.mkdir(parents=True)

    rows = []
    for i in tqdm(range(n), desc="水墨画"):
        item = ds[i]
        fname = f"painting_{i:04d}.jpg"
        save_image(item["image"], img_dir / fname)
        cap = shorten_caption(item["text"])
        rows.append({
            "image_path": fname,
            "caption": f"{INK_PREFIX}, {cap}",
        })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "metadata.csv", index=False)
    print(f"水墨数据集: {len(df)} 条 -> {out_dir}")
    return len(df)


def download_realistic(out_dir: Path, max_samples: int = 300, backup: bool = True):
    if backup:
        backup_demo_data(out_dir)

    print(f"下载写实数据集: {REAL_HF}（流式，仅取 {max_samples} 张）")
    stream = load_hf_dataset(REAL_HF, split="train", streaming=True)

    img_dir = out_dir / "images"
    if img_dir.exists():
        shutil.rmtree(img_dir)
    img_dir.mkdir(parents=True)

    rows = []
    for i, item in enumerate(tqdm(stream, total=max_samples, desc="写实摄影")):
        if i >= max_samples:
            break
        fname = f"food_{i:04d}.jpg"
        save_image(item["image"], img_dir / fname)
        rows.append({
            "image_path": fname,
            "caption": label_to_caption(item["label"]),
        })

    df = pd.DataFrame(rows)
    df.to_parquet(out_dir / "metadata.parquet", index=False)
    print(f"写实数据集: {len(df)} 条 -> {out_dir}")
    return len(df)


def main():
    p = argparse.ArgumentParser(description="下载正式实验真实数据集")
    p.add_argument("--dataset", choices=["ink_wash", "realistic", "all"], default="all")
    p.add_argument("--ink-max", type=int, default=None, help="水墨画样本上限，默认全部 2192 张")
    p.add_argument("--real-max", type=int, default=300, help="写实摄影样本数")
    p.add_argument("--no-backup", action="store_true", help="不备份现有演示数据")
    args = p.parse_args()

    backup = not args.no_backup
    ink_dir = PROJECT_DIR / "data" / "ink_wash"
    real_dir = PROJECT_DIR / "data" / "realistic"

    if args.dataset in ("ink_wash", "all"):
        download_ink_wash(ink_dir, max_samples=args.ink_max, backup=backup)
    if args.dataset in ("realistic", "all"):
        download_realistic(real_dir, max_samples=args.real_max, backup=backup)

    print("\n完成。下一步:")
    print("  python train_lora.py")
    print("  python compare.py --seed 42")


if __name__ == "__main__":
    main()
