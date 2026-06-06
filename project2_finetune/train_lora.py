# -*- coding: utf-8 -*-
"""用 LoRA 微调 SD v1.5 的 UNet（实验项目二）"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from diffusers.optimization import get_scheduler
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import CLIPTextModel, CLIPTokenizer

from src.dataset import ImageCaptionDataset, collate_fn
from src.lora_utils import (
    count_trainable_params,
    inject_lora_into_text_encoder,
    inject_lora_into_unet,
    save_lora_weights,
)
from src.pipeline_utils import PROJECT_DIR, load_config, resolve_model_path


def parse_args():
    p = argparse.ArgumentParser(description="LoRA 微调")
    p.add_argument("--config", type=Path, default=PROJECT_DIR / "config.yaml")
    p.add_argument("--dataset", choices=["ink_wash", "realistic"])
    p.add_argument("--train-text-encoder", action="store_true")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--output-dir", type=Path)
    return p.parse_args()


def encode_prompts(tokenizer, text_encoder, captions, device, grad=False):
    tokens = tokenizer(
        captions, padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True, return_tensors="pt",
    )
    input_ids = tokens.input_ids.to(device)
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        return text_encoder(input_ids)[0]


@torch.no_grad()
def run_validation(vae, unet, text_encoder, tokenizer, noise_scheduler,
                   prompt, output_path, device, dtype, num_steps=30):
    # 每隔若干 step 存一张验证图
    unet.eval()
    vae_dtype = next(vae.parameters()).dtype
    latents = torch.randn(1, 4, 64, 64, device=device, dtype=dtype)
    cond = encode_prompts(tokenizer, text_encoder, [prompt], device).to(dtype=dtype)

    scheduler = DDPMScheduler.from_config(noise_scheduler.config)
    scheduler.set_timesteps(num_steps, device=device)

    for t in scheduler.timesteps:
        pred = unet(latents, t, encoder_hidden_states=cond).sample
        latents = scheduler.step(pred, t, latents).prev_sample.to(dtype=dtype)

    latents = (latents / vae.config.scaling_factor).to(dtype=vae_dtype)
    image = vae.decode(latents).sample
    image = (image / 2 + 0.5).clamp(0, 1)
    image = (image.float().cpu().permute(0, 2, 3, 1).numpy()[0] * 255).astype("uint8")
    Image.fromarray(image).save(output_path)
    unet.train()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    train_cfg = cfg["training"]
    ds_name = args.dataset or train_cfg["dataset"]
    ds_cfg = cfg["datasets"][ds_name]

    output_dir = Path(args.output_dir or train_cfg["output_dir"])
    if not output_dir.is_absolute():
        output_dir = PROJECT_DIR / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    train_te = args.train_text_encoder or train_cfg.get("train_text_encoder", False)
    max_steps = args.max_steps or train_cfg["max_train_steps"]
    model_path = resolve_model_path(cfg)

    print(f"模型: {model_path}")
    print(f"数据: {ds_name}, 输出: {output_dir}")

    dtype = torch.float16 if train_cfg.get("mixed_precision") == "fp16" else torch.float32
    tokenizer = CLIPTokenizer.from_pretrained(model_path, subfolder="tokenizer")
    noise_scheduler = DDPMScheduler.from_pretrained(model_path, subfolder="scheduler")
    vae = AutoencoderKL.from_pretrained(model_path, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(model_path, subfolder="unet")
    text_encoder = CLIPTextModel.from_pretrained(model_path, subfolder="text_encoder")

    vae.requires_grad_(False)
    vae.to(dtype=dtype)

    unet = inject_lora_into_unet(
        unet, rank=train_cfg["lora_rank"],
        alpha=train_cfg["lora_alpha"],
        dropout=train_cfg.get("lora_dropout", 0.0),
    )
    if train_te:
        text_encoder = inject_lora_into_text_encoder(
            text_encoder, rank=train_cfg["lora_rank"],
            alpha=train_cfg["lora_alpha"],
            dropout=train_cfg.get("lora_dropout", 0.0),
        )
    else:
        text_encoder.requires_grad_(False)

    if train_cfg.get("gradient_checkpointing"):
        unet.enable_gradient_checkpointing()
        if train_te:
            text_encoder.gradient_checkpointing_enable()

    print(f"UNet 可训练参数: {count_trainable_params(unet):,}")

    metadata_path = PROJECT_DIR / ds_cfg["metadata"]
    image_root = PROJECT_DIR / ds_cfg["image_root"]
    dataset = ImageCaptionDataset(
        metadata_path=metadata_path, fmt=ds_cfg["format"],
        image_root=image_root, resolution=train_cfg["resolution"],
        image_column=ds_cfg.get("image_column", "image_path"),
        caption_column=ds_cfg.get("caption_column", "caption"),
        instance_prompt=train_cfg.get("instance_prompt", ""),
    )
    print(f"样本数: {len(dataset)}")

    loader = DataLoader(
        dataset, batch_size=train_cfg["train_batch_size"],
        shuffle=True, collate_fn=collate_fn, num_workers=0,
    )

    params = list(unet.parameters())
    if train_te:
        params += list(text_encoder.parameters())
    optimizer = torch.optim.AdamW(params, lr=train_cfg["learning_rate"])

    accelerator = Accelerator(
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        mixed_precision=train_cfg.get("mixed_precision", "no"),
    )
    lr_scheduler = get_scheduler(
        train_cfg.get("lr_scheduler", "cosine"),
        optimizer=optimizer,
        num_warmup_steps=train_cfg.get("lr_warmup_steps", 0),
        num_training_steps=max_steps,
    )

    unet, text_encoder, optimizer, loader, lr_scheduler = accelerator.prepare(
        unet, text_encoder, optimizer, loader, lr_scheduler,
    )
    vae.to(accelerator.device, dtype=dtype)

    global_step = 0
    progress = tqdm(total=max_steps, desc="训练")
    unet.train()
    if train_te:
        text_encoder.train()

    for _ in range(math.ceil(max_steps / len(loader))):
        for batch in loader:
            with accelerator.accumulate(unet):
                pixels = batch["pixel_values"].to(accelerator.device, dtype=dtype)
                latents = vae.encode(pixels).latent_dist.sample() * vae.config.scaling_factor

                noise = torch.randn_like(latents)
                ts = torch.randint(
                    0, noise_scheduler.config.num_train_timesteps,
                    (latents.shape[0],), device=latents.device, dtype=torch.long,
                )
                noisy = noise_scheduler.add_noise(latents, noise, ts)
                cond = encode_prompts(tokenizer, text_encoder, batch["captions"], latents.device, grad=train_te)

                pred = unet(noisy, ts, encoder_hidden_states=cond).sample
                loss = F.mse_loss(pred.float(), noise.float())
                accelerator.backward(loss)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            global_step += 1
            progress.update(1)
            progress.set_postfix(loss=f"{loss.item():.4f}")

            val_steps = train_cfg.get("validation_steps", 0)
            if val_steps and global_step % val_steps == 0:
                u_net = accelerator.unwrap_model(unet)
                u_te = accelerator.unwrap_model(text_encoder)
                try:
                    p = output_dir / f"validation_step_{global_step:05d}.png"
                    run_validation(
                        vae, u_net, u_te, tokenizer, noise_scheduler,
                        train_cfg["validation_prompt"], p, accelerator.device, dtype,
                    )
                    print(f"\n  样图: {p}")
                except Exception as e:
                    print(f"\n  样图生成失败: {e}")
                ckpt = output_dir / f"lora_step_{global_step:05d}"
                save_lora_weights(u_net, u_te if train_te else None, ckpt, train_te)
                print(f"  checkpoint: {ckpt}")

            if global_step >= max_steps:
                break
        if global_step >= max_steps:
            break

    progress.close()

    final = output_dir / "lora_final"
    save_lora_weights(
        accelerator.unwrap_model(unet),
        accelerator.unwrap_model(text_encoder) if train_te else None,
        final, train_te,
    )
    print(f"\n完成，权重保存在: {final}")


if __name__ == "__main__":
    main()
