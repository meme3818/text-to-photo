# -*- coding: utf-8 -*-
"""下载 SD v1.5 权重，国内建议用 ModelScope"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).parent.resolve()
MODEL_DIR = PROJECT_DIR / "models" / "sd-v1-5"
CONFIG = PROJECT_DIR / "config.yaml"

# 不下载 .bin 和 safety_checker，体积更小
SKIP = ["*.bin", "safety_checker/*"]


def files_ok(d: Path) -> bool:
    need = [
        "model_index.json",
        "unet/diffusion_pytorch_model.safetensors",
        "vae/diffusion_pytorch_model.safetensors",
        "text_encoder/model.safetensors",
        "tokenizer/vocab.json",
    ]
    return all((d / p).exists() for p in need)


def write_config_path():
    import yaml
    with open(CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("model", {})["local_path"] = "./models/sd-v1-5"
    with open(CONFIG, "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, allow_unicode=True, sort_keys=False)
    print("已写入 config.yaml: local_path = ./models/sd-v1-5")


def download_modelscope(target: Path):
    try:
        from modelscope import snapshot_download
    except ImportError:
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "modelscope", "-q"])
        from modelscope import snapshot_download

    print("从 ModelScope 下载，约 4GB，请等待...")
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download("AI-ModelScope/stable-diffusion-v1-5", local_dir=str(target), ignore_patterns=SKIP)


def download_hf(target: Path):
    from huggingface_hub import snapshot_download
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    print(f"从 HF 镜像下载: {os.environ['HF_ENDPOINT']}")
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        local_dir=str(target),
        ignore_patterns=SKIP,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["modelscope", "huggingface"], default="modelscope")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    if args.check:
        if files_ok(MODEL_DIR):
            print(f"模型就绪: {MODEL_DIR}")
        else:
            print("模型未下载，运行: python download_model.py")
            sys.exit(1)
        return

    if files_ok(MODEL_DIR):
        print(f"模型已存在: {MODEL_DIR}")
        write_config_path()
        return

    if args.source == "modelscope":
        download_modelscope(MODEL_DIR)
    else:
        download_hf(MODEL_DIR)

    if not files_ok(MODEL_DIR):
        print("下载后仍缺文件，请重试或换 --source")
        sys.exit(1)

    print(f"完成: {MODEL_DIR}")
    write_config_path()


if __name__ == "__main__":
    main()
