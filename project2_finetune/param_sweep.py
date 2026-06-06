# -*- coding: utf-8 -*-
"""扫描 steps 和 guidance 组合"""

from __future__ import annotations

import argparse
import itertools
import json
from datetime import datetime
from pathlib import Path

import torch

from src.lora_utils import load_lora_into_pipeline
from src.pipeline_utils import PROJECT_DIR, build_pipeline, load_config, make_generator, resolve_model_path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=PROJECT_DIR / "config.yaml")
    p.add_argument("--prompt", type=str,
                   default="Chinese ink wash painting, misty mountains, rice paper texture")
    p.add_argument("--steps", type=int, nargs="+", default=[20, 30, 40, 50])
    p.add_argument("--guidance", type=float, nargs="+", default=[5.0, 7.5, 9.0, 12.0])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lora", type=Path)
    p.add_argument("--low-vram", action="store_true")
    args = p.parse_args()

    cfg = load_config(args.config)
    gen = cfg["generation"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    low_vram = args.low_vram or cfg.get("low_vram", False)

    lora_path = args.lora
    if lora_path is None and gen.get("lora_path"):
        lora_path = PROJECT_DIR / gen["lora_path"]
    has_lora = lora_path and Path(lora_path).exists()
    use_offload = low_vram and device == "cuda" and not has_lora

    pipe = build_pipeline(resolve_model_path(cfg), device, use_offload)
    if has_lora:
        pipe = load_lora_into_pipeline(pipe, lora_path, gen.get("lora_scale", 1.0))
        if device == "cuda":
            pipe.to(device)

    out = PROJECT_DIR / cfg["output"]["sweep_dir"] / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    records = []

    for i, (steps, guidance) in enumerate(itertools.product(args.steps, args.guidance)):
        print(f"[{i+1}] steps={steps} guidance={guidance}")
        img = pipe(
            prompt=args.prompt, negative_prompt=gen["negative_prompt"],
            num_inference_steps=steps, guidance_scale=guidance,
            width=gen["width"], height=gen["height"],
            generator=make_generator(args.seed, device, use_offload),
        ).images[0]
        path = out / f"steps{steps}_cfg{guidance}.png"
        img.save(path)
        records.append({"steps": steps, "guidance": guidance, "image": str(path)})

    with open(out / "sweep_manifest.json", "w", encoding="utf-8") as f:
        json.dump({"prompt": args.prompt, "seed": args.seed, "results": records}, f, indent=2)
    print(f"完成: {out}")


if __name__ == "__main__":
    main()
