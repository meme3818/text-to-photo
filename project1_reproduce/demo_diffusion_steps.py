# -*- coding: utf-8 -*-
"""
分步演示扩散过程（实验报告用）
不调用 Pipeline，而是分别加载 CLIP / UNet / VAE / Scheduler
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml
from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
from PIL import Image
from transformers import CLIPTextModel, CLIPTokenizer


def get_model_path(config_file: Path) -> str:
    with open(config_file, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    local = cfg.get("model", {}).get("local_path")
    if local and Path(local).exists():
        return local
    return cfg["model"]["id"]


def load_parts(model_path, device, dtype):
    print("[1/4] CLIP 文本编码器")
    tok = CLIPTokenizer.from_pretrained(model_path, subfolder="tokenizer")
    txt = CLIPTextModel.from_pretrained(model_path, subfolder="text_encoder").to(device, dtype=dtype)

    print("[2/4] UNet")
    unet = UNet2DConditionModel.from_pretrained(model_path, subfolder="unet").to(device, dtype=dtype)

    print("[3/4] VAE")
    vae = AutoencoderKL.from_pretrained(model_path, subfolder="vae").to(device, dtype=dtype)

    print("[4/4] Scheduler")
    sched = DDIMScheduler.from_pretrained(model_path, subfolder="scheduler")
    return tok, txt, unet, vae, sched


@torch.no_grad()
def text_to_embed(tok, txt, prompt, device, dtype):
    ids = tok(prompt, padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids
    ids = ids.to(device)
    emb = txt(ids)[0].to(dtype)
    print(f"  embedding shape: {emb.shape}")
    return emb


@torch.no_grad()
def denoise(unet, sched, latents, emb, steps, cfg_scale):
    sched.set_timesteps(steps)
    uncond = torch.zeros_like(emb)
    emb_cfg = torch.cat([uncond, emb])

    for i, t in enumerate(sched.timesteps):
        x = torch.cat([latents] * 2)
        x = sched.scale_model_input(x, t)
        eps = unet(x, t, encoder_hidden_states=emb_cfg).sample
        eps_u, eps_c = eps.chunk(2)
        eps = eps_u + cfg_scale * (eps_c - eps_u)
        latents = sched.step(eps, t, latents).prev_sample
        if i % max(1, steps // 4) == 0:
            print(f"  step {i+1}/{steps}")
    return latents


@torch.no_grad()
def decode(vae, latents):
    latents = latents / vae.config.scaling_factor
    img = vae.decode(latents).sample
    img = (img / 2 + 0.5).clamp(0, 1)
    return img.cpu().permute(0, 2, 3, 1).numpy()[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="Chinese ink wash painting, misty mountains")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance", type=float, default=7.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("outputs/demo_stepwise.png"))
    parser.add_argument("--config", type=Path, default=Path(__file__).parent / "config.yaml")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model_path = get_model_path(args.config)
    print(f"device={device}, model={model_path}\n")

    tok, txt, unet, vae, sched = load_parts(model_path, device, dtype)

    print("\n开始推理")
    emb = text_to_embed(tok, txt, args.prompt, device, dtype)

    g = torch.Generator(device=device).manual_seed(args.seed)
    latents = torch.randn((1, 4, 64, 64), generator=g, device=device, dtype=dtype)

    latents = denoise(unet, sched, latents, emb, args.steps, args.guidance)
    arr = decode(vae, latents)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((arr * 255).astype(np.uint8)).save(args.output)
    print(f"保存: {args.output}")


if __name__ == "__main__":
    main()
