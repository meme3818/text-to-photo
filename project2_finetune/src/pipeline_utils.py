# -*- coding: utf-8 -*-
"""加载 SD Pipeline，和项目一共用一套逻辑"""

from __future__ import annotations

from pathlib import Path

import torch
import yaml
from diffusers import DDIMScheduler, StableDiffusionPipeline

PROJECT_DIR = Path(__file__).resolve().parent.parent


def load_config(path=None):
    cfg_path = path or PROJECT_DIR / "config.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_model_path(cfg):
    for key in ("local_path", "fallback_local_path"):
        local = cfg.get("model", {}).get(key)
        if local:
            p = PROJECT_DIR / local if not Path(local).is_absolute() else Path(local)
            if p.exists():
                return str(p.resolve())
    return cfg["model"]["id"]


def build_pipeline(model_path, device, low_vram, scheduler="ddim"):
    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(
        model_path, torch_dtype=dtype,
        safety_checker=None, requires_safety_checker=False,
    )
    if scheduler == "ddim":
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)

    if device == "cuda":
        pipe.enable_attention_slicing()
        if low_vram:
            pipe.enable_vae_slicing()
            pipe.enable_model_cpu_offload()
        else:
            pipe.to(device)
    else:
        pipe.to(device)
    return pipe


def make_generator(seed, device, use_cpu_offload):
    if seed < 0:
        return None
    dev = "cpu" if (device == "cuda" and use_cpu_offload) else device
    return torch.Generator(device=dev).manual_seed(seed)
