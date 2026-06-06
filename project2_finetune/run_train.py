# -*- coding: utf-8 -*-
"""PyCharm 右键运行，等价于 python train_lora.py"""

import subprocess, sys
from pathlib import Path
subprocess.check_call([sys.executable, str(Path(__file__).parent / "train_lora.py")])
