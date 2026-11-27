"""Render a saved SAPIEN scene for visual inspection."""

import argparse
from pathlib import Path
import subprocess
import sys


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene_info_path", type=Path, required=True)
    args = parser.parse_args()
    loader = Path(__file__).resolve().parents[1] / "our_method_test" / "load_sapien_scene.py"
    subprocess.run([sys.executable, str(loader), "--scene_info_path", str(args.scene_info_path)], check=True)
