# -*- coding: utf-8 -*-
"""LoRA 注入、保存、加载"""

from __future__ import annotations

from pathlib import Path

from diffusers import StableDiffusionPipeline
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import CLIPTextModel

UNET_LORA_TARGETS = ["to_q", "to_k", "to_v", "to_out.0"]
TE_LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "out_proj"]


def inject_lora_into_unet(unet, rank, alpha, dropout=0.0):
    cfg = LoraConfig(
        r=rank, lora_alpha=alpha, target_modules=UNET_LORA_TARGETS,
        lora_dropout=dropout, init_lora_weights="gaussian",
    )
    return get_peft_model(unet, cfg)


def inject_lora_into_text_encoder(text_encoder: CLIPTextModel, rank, alpha, dropout=0.0):
    cfg = LoraConfig(
        r=rank, lora_alpha=alpha, target_modules=TE_LORA_TARGETS,
        lora_dropout=dropout, init_lora_weights="gaussian",
    )
    return get_peft_model(text_encoder, cfg)


def save_lora_weights(unet, text_encoder, output_dir, train_text_encoder):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    unet.save_pretrained(output_dir / "unet")
    if train_text_encoder and text_encoder is not None:
        text_encoder.save_pretrained(output_dir / "text_encoder")


def load_lora_into_pipeline(pipe: StableDiffusionPipeline, lora_path, scale=1.0):
    lora_path = Path(lora_path)
    if not lora_path.exists():
        raise FileNotFoundError(f"LoRA 不存在: {lora_path}")

    if (lora_path / "unet").exists():
        pipe.unet = PeftModel.from_pretrained(pipe.unet, str(lora_path / "unet"))
        print(f"  UNet LoRA: {lora_path / 'unet'}")
    if (lora_path / "text_encoder").exists():
        pipe.text_encoder = PeftModel.from_pretrained(pipe.text_encoder, str(lora_path / "text_encoder"))
        print(f"  Text Encoder LoRA: {lora_path / 'text_encoder'}")
    return pipe


def count_trainable_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
