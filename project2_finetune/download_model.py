# -*- coding: utf-8 -*-
"""检查 SD 模型是否就绪，权重复用项目一"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).parent.resolve()
P1_MODEL = PROJECT_DIR.parent / "project1_reproduce" / "models" / "sd-v1-5"


def ok(d: Path) -> bool:
    need = [
        "model_index.json",
        "unet/diffusion_pytorch_model.safetensors",
        "vae/diffusion_pytorch_model.safetensors",
        "text_encoder/model.safetensors",
    ]
    return d.exists() and all((d / p).exists() for p in need)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()

    if ok(P1_MODEL):
        print(f"可用: {P1_MODEL}")
        return
    if args.check:
        print("模型未就绪，请先在 project1_reproduce 运行 download_model.py")
        sys.exit(1)
    print("请先在 project1_reproduce 下载模型")


if __name__ == "__main__":
    main()
