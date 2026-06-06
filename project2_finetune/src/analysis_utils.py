# -*- coding: utf-8 -*-
"""对比图的一些统计指标，compare.py 用来生成 ANALYSIS.md"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image


def _poem_name_from_json(path: Path, data: dict) -> str:
    title = data.get("title") or ""
    title = title.strip().strip("《》")
    title = re.sub(r"_(baseline|finetuned)$", "", title, flags=re.I)
    if title:
        return title
    stem = path.stem
    stem = re.sub(r"_(baseline|finetuned)_\d{8}_\d{6}$", "", stem, flags=re.I)
    return stem


def analyze_image(image_path: Path) -> dict:
    # 用灰度、饱和度、留白等简单统计量估个"水墨感"分数
    img = np.array(Image.open(image_path).convert("RGB"), dtype=np.float32)
    gray = img.mean(axis=2)

    whitespace = float((gray > 210).mean())
    channel_std = img.std(axis=2).mean()
    mono = float(1.0 - min(channel_std / 80.0, 1.0))

    cmax = img.max(axis=2)
    cmin = img.min(axis=2)
    saturation = float(((cmax - cmin) / (cmax + 1e-6)).mean())
    low_sat = float(1.0 - min(saturation / 0.5, 1.0))

    contrast = float(gray.std() / 128.0)
    edge = float((np.abs(np.diff(gray, axis=1)).mean() + np.abs(np.diff(gray, axis=0)).mean()) / 2 / 255)

    ink_score = (mono * 0.35 + whitespace * 0.25 + low_sat * 0.25 + min(contrast, 1.0) * 0.15) * 100

    return {
        "whitespace_pct": round(whitespace * 100, 1),
        "mono_score": round(mono * 100, 1),
        "saturation": round(saturation, 3),
        "contrast": round(contrast, 3),
        "edge_density": round(edge, 4),
        "ink_score": round(ink_score, 1),
        "style_grade": score_to_grade(ink_score),
    }


def score_to_grade(ink_score: float) -> float:
    # 0~100 映射到 1~5，方便写报告
    return round(min(5.0, max(1.0, ink_score / 20.0)), 1)


def compare_pair(baseline_path: Path, finetuned_path: Path) -> dict:
    base = analyze_image(baseline_path)
    fine = analyze_image(finetuned_path)

    b_arr = np.array(Image.open(baseline_path).convert("RGB"), dtype=np.float32)
    f_arr = np.array(Image.open(finetuned_path).convert("RGB"), dtype=np.float32)
    pixel_diff = float(np.abs(b_arr - f_arr).mean() / 255.0)

    delta_ink = fine["ink_score"] - base["ink_score"]
    delta_white = fine["whitespace_pct"] - base["whitespace_pct"]

    if delta_ink >= 8:
        verdict = "明显改善"
    elif delta_ink >= 2:
        verdict = "略有改善"
    elif delta_ink > -2:
        verdict = "基本持平"
    else:
        verdict = "风格下降"

    return {
        "baseline": base,
        "finetuned": fine,
        "delta_ink_score": round(delta_ink, 1),
        "delta_whitespace_pct": round(delta_white, 1),
        "pixel_diff": round(pixel_diff, 3),
        "verdict": verdict,
    }


def collect_json_records(batch_dir: Path) -> dict[str, dict]:
    records = {}
    if not batch_dir.exists():
        return records
    for jf in sorted(batch_dir.glob("*.json")):
        data = json.loads(jf.read_text(encoding="utf-8"))
        name = _poem_name_from_json(jf, data)
        img = Path(data.get("image", ""))
        if not img.exists():
            # 同名 png
            img = jf.with_suffix(".png")
        records[name] = {"json": jf, "image": img, "data": data}
    return records


def run_comparison_analysis(baseline_dir: Path, finetuned_dir: Path) -> dict:
    base_map = collect_json_records(baseline_dir / "batch")
    fine_map = collect_json_records(finetuned_dir / "batch")

    poems = sorted(set(base_map) | set(fine_map))
    rows = []
    for name in poems:
        if name not in base_map or name not in fine_map:
            continue
        b_img = base_map[name]["image"]
        f_img = fine_map[name]["image"]
        if not b_img.exists() or not f_img.exists():
            continue
        cmp = compare_pair(b_img, f_img)
        rows.append({
            "poem": name,
            "baseline_image": str(b_img),
            "finetuned_image": str(f_img),
            **cmp,
        })

    if not rows:
        return {"rows": [], "summary": {}}

    deltas = [r["delta_ink_score"] for r in rows]
    improved = sum(1 for r in rows if r["delta_ink_score"] >= 2)
    summary = {
        "count": len(rows),
        "avg_baseline_ink": round(sum(r["baseline"]["ink_score"] for r in rows) / len(rows), 1),
        "avg_finetuned_ink": round(sum(r["finetuned"]["ink_score"] for r in rows) / len(rows), 1),
        "avg_delta_ink": round(sum(deltas) / len(deltas), 1),
        "improved_count": improved,
        "best_poem": max(rows, key=lambda x: x["delta_ink_score"])["poem"],
        "best_delta": max(deltas),
        "worst_poem": min(rows, key=lambda x: x["delta_ink_score"])["poem"],
        "worst_delta": min(deltas),
    }
    return {"rows": rows, "summary": summary}


def _fmt_row(r: dict) -> str:
    b, f = r["baseline"], r["finetuned"]
    return (
        f"| {r['poem']} | {b['style_grade']} | {f['style_grade']} | "
        f"{b['ink_score']} | {f['ink_score']} | {r['delta_ink_score']:+.1f} | "
        f"{b['whitespace_pct']}% | {f['whitespace_pct']}% | {r['verdict']} |"
    )


def _build_suggestions(summary: dict) -> list[str]:
    if not summary:
        return ["未能读取对比图片，请确认 compare.py 已完整运行。"]

    lines = []
    avg_d = summary["avg_delta_ink"]
    avg_b = summary["avg_baseline_ink"]
    avg_f = summary["avg_finetuned_ink"]

    if abs(avg_d) < 0.1:
        lines.append(
            "自动指标几乎没变化（Δ≈0），需要直接看图对比。"
            "指标只统计灰度和留白，看不出笔意变化；也可能是 lora_scale 偏小、"
            "或训练数据 caption 和古诗 prompt 风格不一致。"
        )
    elif avg_d >= 5:
        lines.append(f"{summary['improved_count']} 首诗指标有提升，微调有一定效果。")
    elif avg_d >= 0:
        lines.append("指标小幅上升，改善不明显，建议肉眼看图。")
    else:
        lines.append("部分诗作指标下降，检查训练数据或调低 lora_scale。")

    lines.append(f"平均 ink_score：{avg_b} → {avg_f}（Δ{avg_d:+.1f}）。")

    if avg_f < 50:
        lines.append("分数整体偏低，base 模型对国画理解有限，报告里应附截图说明。")
    lines.append("可试 param_sweep.py 调 steps 和 guidance。")
    return lines


def write_analysis_report(
    report_path: Path,
    baseline_dir: Path,
    finetuned_dir: Path,
    lora_path: Path | str,
    seed: int,
) -> dict:
    result = run_comparison_analysis(baseline_dir, finetuned_dir)
    rows = result["rows"]
    summary = result["summary"]
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = [
        "# 微调前后效果对比分析",
        "",
        f"生成时间: {now}",
        "",
        "## 1. 实验设置",
        "",
        "| 项目 | 值 |",
        "|------|-----|",
        "| 基础模型 | Stable Diffusion v1.5 |",
        f"| LoRA 权重 | `{lora_path}` |",
        f"| 固定 seed | {seed} |",
        "| 评测集 | poetry_prompts.csv（10 首古诗） |",
        "",
        "## 2. 指标说明",
        "",
        "以下指标由程序自动算，仅供参考，不能代替人工看图：",
        "",
        "| 指标 | 含义 |",
        "|------|------|",
        "| ink_score | 0~100，综合灰度、留白、低饱和 |",
        "| style_grade | ink_score 换算成 1~5 分 |",
        "| whitespace_pct | 亮区占比，国画一般留白多 |",
        "| delta_ink | 微调后减微调前 |",
        "",
        "## 3. 逐诗对比（自动计算）",
        "",
        "| 诗名 | 微调前(1~5) | 微调后(1~5) | ink前 | ink后 | Δink | 留白前 | 留白后 | 结论 |",
        "|------|------------|------------|-------|-------|------|--------|--------|------|",
    ]

    for r in rows:
        lines.append(_fmt_row(r))

    lines.extend([
        "",
        "## 4. 汇总",
        "",
    ])

    if summary:
        lines.extend([
            f"- 有效对比样本：{summary['count']} 首",
            f"- 平均 ink_score：{summary['avg_baseline_ink']} → {summary['avg_finetuned_ink']}（Δ{summary['avg_delta_ink']:+.1f}）",
            f"- 明显改善（Δ≥2）：{summary['improved_count']} 首",
            f"- 最佳：《{summary['best_poem']}》（+{summary['best_delta']:.1f}）",
            f"- 待优化：《{summary['worst_poem']}》（{summary['worst_delta']:+.1f}）",
            "",
        ])
    else:
        lines.append("- 未找到可分析的 PNG 文件，请检查 baseline/finetuned 目录。\n")

    lines.extend([
        "## 5. 分析结论",
        "",
    ])
    for s in _build_suggestions(summary):
        lines.append(f"- {s}")

    lines.extend([
        "",
        "## 6. 输出路径",
        "",
        f"- 微调前：`{baseline_dir}`",
        f"- 微调后：`{finetuned_dir}`",
        "",
        "## 7. LoRA 与显存（要求 6）",
        "",
        "| 方式 | 可训练参数 | 训练显存（本机） | 说明 |",
        "|------|-----------|----------------|------|",
        "| Base 推理 | 0 | ~4GB | 项目一 baseline |",
        "| UNet LoRA (rank=16) | ~3.2M | ~6-8GB | 本项目默认 |",
        "| + Text Encoder LoRA | 更多 | 更高 | `--train-text-encoder` |",
        "",
        "> 报告请附 comparison 目录下的 PNG 对比截图。",
    ])

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")

    stats_path = report_path.with_name("analysis_stats.json")
    stats_path.write_text(
        json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result
