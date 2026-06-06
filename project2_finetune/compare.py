# -*- coding: utf-8 -*-
"""同一批古诗，分别用 base 和 LoRA 出图，写对比报告"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml

from src.analysis_utils import write_analysis_report

PROJECT_DIR = Path(__file__).parent
DEFAULT_CSV = PROJECT_DIR / "prompts" / "poetry_prompts.csv"


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_generate(lora: Path | None, tag: str, out_dir: Path, seed: int, csv_path: Path):
    cmd = [
        sys.executable, str(PROJECT_DIR / "generate.py"),
        "--batch", str(csv_path),
        "--output-dir", str(out_dir),
        "--tag", tag,
        "--seed", str(seed),
    ]
    if lora:
        cmd.extend(["--lora", str(lora)])
    print(f"\n>>> {' '.join(cmd)}\n")
    subprocess.check_call(cmd, cwd=str(PROJECT_DIR))


def main():
    p = argparse.ArgumentParser(description="微调前后对比")
    p.add_argument("--config", type=Path, default=PROJECT_DIR / "config.yaml")
    p.add_argument("--lora", type=Path, help="LoRA 目录，默认读 config")
    p.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--analyze-only", type=Path, help="仅对已有对比目录重新生成分析")
    args = p.parse_args()

    cfg = load_config(args.config)

    if args.analyze_only:
        run_dir = args.analyze_only.resolve()
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        write_analysis_report(
            run_dir / "ANALYSIS.md",
            Path(manifest["baseline_dir"]),
            Path(manifest["finetuned_dir"]),
            manifest.get("lora") or "N/A",
            manifest.get("seed", 42),
        )
        print(f"分析已更新: {run_dir / 'ANALYSIS.md'}")
        return

    comp_dir = PROJECT_DIR / cfg["output"]["comparison_dir"]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = comp_dir / ts
    baseline_dir = run_dir / "baseline"
    finetuned_dir = run_dir / "finetuned"

    lora_path = args.lora
    if lora_path is None:
        lp = cfg["generation"].get("lora_path")
        lora_path = PROJECT_DIR / lp if lp else None

    print("=" * 50)
    print("步骤 1/2: baseline（无 LoRA）")
    run_generate(None, "baseline", baseline_dir, args.seed, args.csv)

    if lora_path and lora_path.exists():
        print("=" * 50)
        print("步骤 2/2: finetuned（加载 LoRA）")
        run_generate(lora_path, "finetuned", finetuned_dir, args.seed, args.csv)
    else:
        print(f"\n警告: LoRA 不存在 ({lora_path})，跳过 finetuned")
        finetuned_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "timestamp": ts,
        "seed": args.seed,
        "lora": str(lora_path) if lora_path else None,
        "baseline_dir": str(baseline_dir),
        "finetuned_dir": str(finetuned_dir),
    }
    with open(run_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    write_analysis_report(
        run_dir / "ANALYSIS.md",
        baseline_dir,
        finetuned_dir,
        lora_path or "N/A",
        args.seed,
    )
    print(f"\n对比完成: {run_dir}")
    print(f"分析报告: {run_dir / 'ANALYSIS.md'}")


if __name__ == "__main__":
    main()
