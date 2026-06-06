# -*- coding: utf-8 -*-
"""加载训练用的图文对（csv 或 parquet）"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


def load_metadata(metadata_path, fmt, image_root, image_column="image_path", caption_column="caption"):
    metadata_path = Path(metadata_path)
    image_root = Path(image_root).resolve()

    if fmt == "csv":
        df = pd.read_csv(metadata_path)
    elif fmt == "parquet":
        df = pd.read_parquet(metadata_path)
    else:
        raise ValueError(f"不支持 {fmt}，用 csv 或 parquet")

    records = []
    for _, row in df.iterrows():
        caption = str(row[caption_column]).strip()
        if not caption:
            continue
        p = Path(str(row[image_column]).strip())
        if not p.is_absolute():
            p = image_root / p
        p = p.resolve()
        if not p.exists():
            raise FileNotFoundError(f"找不到图: {p}")
        records.append({"image_path": str(p), "caption": caption})

    if not records:
        raise ValueError("数据集为空")
    return pd.DataFrame(records)


def build_image_transform(resolution: int):
    return transforms.Compose([
        transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(resolution),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])


class ImageCaptionDataset(Dataset):
    def __init__(self, metadata_path, fmt, image_root, resolution=512,
                 image_column="image_path", caption_column="caption", instance_prompt=""):
        self.df = load_metadata(metadata_path, fmt, image_root, image_column, caption_column)
        self.transform = build_image_transform(resolution)
        self.instance_prompt = instance_prompt.strip()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["image_path"]).convert("RGB")
        caption = row["caption"]
        if self.instance_prompt:
            caption = f"{self.instance_prompt}, {caption}"
        return {"pixel_values": self.transform(img), "caption": caption}


def collate_fn(batch):
    return {
        "pixel_values": torch.stack([b["pixel_values"] for b in batch]),
        "captions": [b["caption"] for b in batch],
    }
