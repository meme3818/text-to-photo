# -*- coding: utf-8 -*-
"""文生图推理，可加载 LoRA 权重（实验项目二）"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import torch

from src.lora_utils import load_lora_into_pipeline
from src.pipeline_utils import PROJECT_DIR, build_pipeline, load_config, make_generator, resolve_model_path

DEFAULT_CSV = PROJECT_DIR / "prompts" / "poetry_prompts.csv"


def load_poetry_rows(csv_path: Path) -> list[dict]:
    with open(csv_path, encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r.get("prompt", "").strip()]


def find_poem(rows: list[dict], title: str | None = None, index: int | None = None) -> dict:
    if index is not None:
        if 0 <= index < len(rows):
            return rows[index]
        raise ValueError(f"序号超出范围，共 {len(rows)} 条")
    if title:
        key = title.strip().strip("《》")
        for row in rows:
            if row.get("title", "").strip() == key:
                return row
        raise ValueError(f"未找到「{key}」")
    raise ValueError("请指定诗名或序号")


def book_title(name: str) -> str:
    name = name.strip().strip("《》")
    return f"《{name}》" if name else ""


def save_result(image, out_dir, title=None, poem=None, prompt=None, seed=None, extra=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"{title.strip().strip('《》')}_{ts}.png" if title else f"output_{ts}.png"
    img_path = out_dir / fname
    image.save(img_path)
    meta = {
        "title": book_title(title) if title else None,
        "poem": poem, "prompt": prompt,
        "seed": seed if seed is not None and seed >= 0 else "random",
        "image": str(img_path),
    }
    if extra:
        meta.update(extra)
    meta_path = img_path.with_suffix(".json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return img_path, meta_path


def run_inference(pipe, prompt, negative, steps, guidance, width, height, seed, device, use_cpu_offload):
    result = pipe(
        prompt=prompt, negative_prompt=negative or None,
        num_inference_steps=steps, guidance_scale=guidance,
        width=width, height=height,
        generator=make_generator(seed, device, use_cpu_offload),
    )
    return result.images[0]


def resolve_lora_path(args, cfg) -> Path | None:
    lora_path = args.lora
    if lora_path is None:
        lp = cfg["generation"].get("lora_path")
        if lp:
            lora_path = PROJECT_DIR / lp if not Path(lp).is_absolute() else Path(lp)
    return Path(lora_path) if lora_path else None


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=PROJECT_DIR / "config.yaml")
    p.add_argument("--poem", type=str)
    p.add_argument("--index", type=int)
    p.add_argument("--prompt", type=str)
    p.add_argument("--title", type=str)
    p.add_argument("--seed", type=int)
    p.add_argument("--random", action="store_true")
    p.add_argument("--steps", type=int)
    p.add_argument("--guidance", type=float)
    p.add_argument("--lora", type=Path)
    p.add_argument("--lora-scale", type=float)
    p.add_argument("--scheduler", choices=["ddim", "default"], default="ddim")
    p.add_argument("--batch", type=Path)
    p.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--tag", type=str, default="")
    p.add_argument("--low-vram", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    gen = cfg["generation"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    low_vram = args.low_vram or cfg.get("low_vram", False)

    print(f"设备: {device}" + (f"  {torch.cuda.get_device_name(0)}" if device == "cuda" else ""))

    lora_path = resolve_lora_path(args, cfg)
    has_lora = lora_path is not None and lora_path.exists()
    # LoRA 和 cpu_offload 不能同时开
    use_cpu_offload = low_vram and device == "cuda" and not has_lora
    if has_lora and low_vram:
        print("有 LoRA，关闭 cpu_offload")

    pipe = build_pipeline(resolve_model_path(cfg), device, use_cpu_offload, scheduler=args.scheduler)

    if has_lora:
        print(f"LoRA: {lora_path}")
        pipe = load_lora_into_pipeline(pipe, lora_path, gen.get("lora_scale", 1.0))
        if device == "cuda":
            pipe.to(device)
    elif lora_path:
        print(f"LoRA 不存在，用 base 模型: {lora_path}")

    out_dir = Path(args.output_dir or cfg["output"]["dir"])
    if not out_dir.is_absolute():
        out_dir = PROJECT_DIR / out_dir

    if args.batch:
        rows = load_poetry_rows(args.batch)
        batch_dir = out_dir / "batch"
        base_seed = gen.get("seed", 42)
        for i, row in enumerate(rows):
            seed = base_seed + i if base_seed >= 0 else -1
            image = run_inference(
                pipe, row["prompt"], gen["negative_prompt"],
                args.steps or gen["num_inference_steps"],
                args.guidance or gen["guidance_scale"],
                gen["width"], gen["height"], seed, device, use_cpu_offload,
            )
            title = f"{row['title']}_{args.tag}" if args.tag else row["title"]
            save_result(image, batch_dir, title, row.get("poem"), row["prompt"], seed,
                        extra={"lora": str(lora_path) if has_lora else None, "tag": args.tag})
            print(f"[{i+1}/{len(rows)}] {book_title(row['title'])} 完成")
        return

    rows = load_poetry_rows(args.csv)
    if args.poem or args.index is not None:
        row = find_poem(rows, title=args.poem, index=args.index)
        title, poem, prompt = row["title"], row.get("poem", ""), row["prompt"]
    elif args.prompt:
        title, poem, prompt = args.title or "", "", args.prompt
    elif gen.get("poem"):
        row = find_poem(rows, title=str(gen["poem"]))
        title, poem, prompt = row["title"], row.get("poem", ""), row["prompt"]
    elif gen.get("prompt"):
        title, poem, prompt = "", "", str(gen["prompt"])
    else:
        raise SystemExit("请在 config.yaml 设 poem，或用 --poem")

    steps = args.steps or gen["num_inference_steps"]
    guidance = args.guidance or gen["guidance_scale"]
    seed = -1 if args.random else (args.seed if args.seed is not None else gen.get("seed", 42))

    print(f"生成 {book_title(title) if title else '自定义'}  steps={steps} cfg={guidance} seed={seed}")
    image = run_inference(
        pipe, prompt, gen["negative_prompt"],
        steps, guidance, gen["width"], gen["height"], seed, device, use_cpu_offload,
    )
    if args.tag and title:
        title = f"{title}_{args.tag}"
    path, _ = save_result(image, out_dir, title or None, poem, prompt, seed,
                          extra={"lora": str(lora_path) if has_lora else None})
    print(f"保存: {path}")


if __name__ == "__main__":
    main()
