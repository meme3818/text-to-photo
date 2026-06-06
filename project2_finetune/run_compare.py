# -*- coding: utf-8 -*-
"""PyCharm 右键运行，等价于 python compare.py --seed 42"""

import subprocess, sys
from pathlib import Path
subprocess.check_call([sys.executable, str(Path(__file__).parent / "compare.py"), "--seed", "42"])
