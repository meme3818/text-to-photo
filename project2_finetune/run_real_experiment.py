# -*- coding: utf-8 -*-
"""正式实验入口：下载数据、训练、对比，按顺序跑一遍"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).parent


def run(cmd: list[str]):
    print(f"\n>>> {' '.join(cmd)}\n")
    subprocess.check_call(cmd, cwd=str(PROJECT_DIR))


def main():
    p = argparse.ArgumentParser(description="正式实验全流程")
    p.add_argument("--skip-download", action="store_true")
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--skip-compare", action="store_true")
    p.add_argument("--ink-max", type=int, default=None)
    p.add_argument("--real-max", type=int, default=300)
    p.add_argument("--max-steps", type=int, default=1500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dataset-only", choices=["ink_wash", "realistic", "all"], default="ink_wash",
                   help="训练主数据集，默认水墨画")
    args = p.parse_args()

    py = sys.executable

    if not args.skip_download:
        dl_cmd = [py, "download_real_datasets.py", "--dataset", args.dataset_only]
        if args.ink_max is not None:
            dl_cmd.extend(["--ink-max", str(args.ink_max)])
        if args.dataset_only in ("realistic", "all"):
            dl_cmd.extend(["--real-max", str(args.real_max)])
        run(dl_cmd)

    if not args.skip_train:
        train_cmd = [py, "train_lora.py", "--max-steps", str(args.max_steps)]
        if args.dataset_only == "realistic":
            train_cmd.extend(["--dataset", "realistic",
                              "--output-dir", "outputs/checkpoints/realistic_lora"])
        else:
            train_cmd.extend(["--output-dir", "outputs/checkpoints/ink_wash_lora_real"])
        run(train_cmd)

    if not args.skip_compare and args.dataset_only != "realistic":
        run([py, "compare.py", "--seed", str(args.seed),
             "--lora", "outputs/checkpoints/ink_wash_lora_real/lora_final"])

    print("\n正式实验流程完成。")


if __name__ == "__main__":
    main()
