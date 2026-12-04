"""Kept for compatibility: same as `generate.py ... --model sdxl` (see generate.py).

usage: sdxl_fill.py <image> <init.png> <mask.png> <out_dir> --prompt "..." [generate.py options]
"""
import runpy
import sys
from pathlib import Path

sys.argv = [sys.argv[0], *sys.argv[1:], "--model", "sdxl"]
runpy.run_path(str(Path(__file__).resolve().parent / "generate.py"), run_name="__main__")
