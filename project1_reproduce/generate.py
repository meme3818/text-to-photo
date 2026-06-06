# -*- coding: utf-8 -*-
"""Stable Diffusion v1.5 文生图脚本（实验项目一）"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import torch
import yaml
from diffusers import StableDiffusionPipeline
from PIL import Image

PROJECT_DIR = Path(__file__).parent
DEFAULT_CSV = PROJECT_DIR / "prompts" / "poetry_prompts.csv"


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_poetry_rows(csv_path: Path) -> list[dict]:
    with open(csv_path, encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r.get("prompt", "").strip()]


def find_poem(rows: list[dict], title: str | None = None, index: int | None = None) -> dict:
    if index is not None:
        if 0 <= index < len(rows):
            return rows[index]
        raise ValueError(f"poem_index 超出范围，当前 CSV 共 {len(rows)} 条（0~{len(rows)-1}）")
    if title:
        key = title.strip().strip("《》")
        for row in rows:
            if row.get("title", "").strip() == key:
                return row
        names = "、".join(r.get("title", "") for r in rows)
        raise ValueError(f"CSV 中未找到诗名「{key}」，可选：{names}")
    raise ValueError("未指定诗名或序号")


def resolve_model_path(cfg: dict) -> str:
    local = cfg.get("model", {}).get("local_path")
    if local and Path(local).exists():
        return local
    return cfg["model"]["id"]


def build_pipeline(model_path: str, device: str, low_vram: bool) -> StableDiffusionPipeline:
    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(
        model_path,
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    )
    if device == "cuda":
        pipe.enable_attention_slicing()
        if low_vram:
            # 显存不足时分块加载，generator 需用 cpu
            pipe.enable_vae_slicing()
            pipe.enable_model_cpu_offload()
        else:
            pipe.to(device)
    else:
        pipe.to(device)
    return pipe


def make_generator(seed: int, device: str, low_vram: bool):
    """seed>=0 时固定随机性； seed=-1 时不传 generator，每次结果不同"""
    if seed < 0:
        return None
    gen_device = "cpu" if (device == "cuda" and low_vram) else device
    return torch.Generator(device=gen_device).manual_seed(seed)


def run_inference(pipe, prompt, negative, steps, guidance, width, height, seed, device, low_vram):
    result = pipe(
        prompt=prompt,
        negative_prompt=negative or None,
        num_inference_steps=steps,
        guidance_scale=guidance,
        width=width,
        height=height,
        generator=make_generator(seed, device, low_vram),
    )
    return result.images[0]


def book_title(name: str) -> str:
    name = name.strip().strip("《》")
    return f"《{name}》" if name else ""


def save_result(image, out_dir, title=None, poem=None, prompt=None, seed=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"{title.strip().strip('《》')}_{ts}.png" if title else f"output_{ts}.png"
    img_path = out_dir / fname
    image.save(img_path)

    meta = {
        "title": book_title(title) if title else None,
        "poem": poem,
        "prompt": prompt,
        "seed": seed if seed is not None and seed >= 0 else "random",
        "image": str(img_path),
    }
    meta_path = img_path.with_suffix(".json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return img_path, meta_path


def resolve_single_task(args, cfg, csv_path: Path):
    """确定本次单张生成的诗名、原诗、prompt"""
    gen = cfg.get("generation", {})
    rows = load_poetry_rows(csv_path)

    # 优先级：命令行 > config.yaml > 自定义 prompt
    if args.poem or args.index is not None:
        row = find_poem(rows, title=args.poem, index=args.index)
        return row["title"], row.get("poem", ""), row["prompt"], "命令行 --poem/--index"

    if gen.get("poem_index") is not None and str(gen.get("poem_index")).strip() != "":
        row = find_poem(rows, index=int(gen["poem_index"]))
        return row["title"], row.get("poem", ""), row["prompt"], "config.yaml poem_index"

    if gen.get("poem") and str(gen["poem"]).strip():
        row = find_poem(rows, title=str(gen["poem"]))
        return row["title"], row.get("poem", ""), row["prompt"], "config.yaml poem"

    if args.prompt:
        title = args.title or ""
        return title, "", args.prompt.strip(), "命令行 --prompt"

    if gen.get("prompt") and str(gen["prompt"]).strip():
        title = args.title or gen.get("title") or ""
        return title, "", str(gen["prompt"]).strip(), "config.yaml prompt"

    raise SystemExit(
        "未指定生成内容。请在 config.yaml 设置 poem: 静夜思，"
        "或使用 --poem 静夜思 / --batch prompts/poetry_prompts.csv"
    )


def run_batch(pipe, csv_path, cfg, device, low_vram):
    gen = cfg["generation"]
    out_dir = Path(cfg["output"]["dir"]) / "batch"
    base_seed = gen.get("seed", 42)
    records = []

    rows = load_poetry_rows(csv_path)
    print(f"批量模式：共 {len(rows)} 首\n")

    for i, row in enumerate(rows):
        title = row["title"]
        poem = row.get("poem", "")
        prompt = row["prompt"]
        seed = base_seed + i if base_seed >= 0 else -1

        print(f"[{i+1}/{len(rows)}] {book_title(title)}")
        print(f"  原诗: {poem[:36]}..." if len(poem) > 36 else f"  原诗: {poem}")
        print(f"  seed: {seed if seed >= 0 else '随机'}")

        image = run_inference(
            pipe, prompt, gen["negative_prompt"],
            gen["num_inference_steps"], gen["guidance_scale"],
            gen["width"], gen["height"], seed, device, low_vram,
        )
        img_path, meta_path = save_result(image, out_dir, title, poem, prompt, seed)
        records.append({"title": book_title(title), "path": str(img_path)})
        print(f"  保存: {img_path}\n")

    manifest = out_dir / f"manifest_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(manifest, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f"清单: {manifest}")
    return records


def parse_args():
    p = argparse.ArgumentParser(description="SD v1.5 文生图")
    p.add_argument("--config", type=Path, default=PROJECT_DIR / "config.yaml")
    p.add_argument("--poem", type=str, help="诗名，如 静夜思（从 CSV 读取 prompt）")
    p.add_argument("--index", type=int, help="CSV 序号 0~9")
    p.add_argument("--prompt", type=str, help="自定义英文 prompt")
    p.add_argument("--title", type=str, help="自定义标题（配合 --prompt 使用）")
    p.add_argument("--seed", type=int, default=None, help="随机种子，42=固定，-1=随机")
    p.add_argument("--random", action="store_true", help="等同 --seed -1")
    p.add_argument("--steps", type=int)
    p.add_argument("--guidance", type=float)
    p.add_argument("--batch", type=Path, help="批量 CSV 路径")
    p.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    p.add_argument("--low-vram", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    gen = cfg["generation"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    low_vram = args.low_vram or cfg.get("low_vram", False)
    print(f"设备: {device}" + (f"  GPU: {torch.cuda.get_device_name(0)}" if device == "cuda" else ""))

    model_path = resolve_model_path(cfg)
    print(f"加载模型: {model_path}")
    pipe = build_pipeline(model_path, device, low_vram)

    if args.batch:
        records = run_batch(pipe, args.batch, cfg, device, low_vram)
        print("批量完成:")
        for r in records:
            print(f"  {r['title']} -> {r['path']}")
        return

    title, poem, prompt, source = resolve_single_task(args, cfg, args.csv)

    steps = args.steps or gen["num_inference_steps"]
    guidance = args.guidance or gen["guidance_scale"]
    if args.random:
        seed = -1
    elif args.seed is not None:
        seed = args.seed
    else:
        seed = gen.get("seed", 42)

    print("开始生成")
    if title:
        print(f"  诗名: {book_title(title)}")
    if poem:
        print(f"  原诗: {poem}")
    print(f"  来源: {source}")
    print(f"  prompt: {prompt[:90]}{'...' if len(prompt) > 90 else ''}")
    print(f"  steps={steps}, cfg={guidance}, seed={'随机' if seed < 0 else seed}")

    image = run_inference(
        pipe, prompt, gen["negative_prompt"],
        steps, guidance, gen["width"], gen["height"],
        seed, device, low_vram,
    )
    img_path, meta_path = save_result(
        image, Path(cfg["output"]["dir"]), title or None, poem, prompt, seed,
    )

    label = book_title(title) if title else "生成结果"
    print(f"\n完成 {label}")
    print(f"  图像: {img_path}")
    print(f"  记录: {meta_path}")


if __name__ == "__main__":
    main()
