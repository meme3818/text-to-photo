# -*- coding: utf-8 -*-
"""批量生成 10 首古诗，PyCharm 右键运行"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent

if __name__ == "__main__":
    cmd = [
        sys.executable,
        str(ROOT / "generate.py"),
        "--batch", str(ROOT / "prompts" / "poetry_prompts.csv"),
        "--low-vram",
    ]
    sys.exit(subprocess.call(cmd))
