# -*- coding: utf-8 -*-
"""把本地图片目录整理成训练用的 metadata 文件"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--format", choices=["csv", "parquet"], default="csv")
    p.add_argument("--captions", type=Path, help="每行一条 caption，顺序与文件名一致")
    args = p.parse_args()

    exts = {".jpg", ".jpeg", ".png", ".webp"}
    files = sorted(f for f in args.images.iterdir() if f.suffix.lower() in exts)
    if not files:
        raise SystemExit(f"目录里没有图片: {args.images}")

    if args.captions:
        caps = [ln.strip() for ln in args.captions.read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        caps = ["Chinese ink wash painting"] * len(files)
    while len(caps) < len(files):
        caps.append("Chinese ink wash painting")

    out = args.output.resolve()
    img_out = out / "images"
    img_out.mkdir(parents=True, exist_ok=True)

    rows = []
    for i, f in enumerate(files):
        dest = img_out / f.name
        if f.resolve() != dest.resolve():
            dest.write_bytes(f.read_bytes())
        rows.append({"image_path": f.name, "caption": caps[i]})

    df = pd.DataFrame(rows)
    if args.format == "csv":
        df.to_csv(out / "metadata.csv", index=False)
    else:
        df.to_parquet(out / "metadata.parquet", index=False)
    print(f"完成 {len(df)} 条 -> {out}")


if __name__ == "__main__":
    main()
