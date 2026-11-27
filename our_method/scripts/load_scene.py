"""Reload and render a generated SAPIEN scene from its scene_info.json."""

import argparse
from pathlib import Path
import subprocess
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene_info_path", type=Path, required=True)
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()
    info_path = args.scene_info_path.expanduser().resolve()
    renderer = Path(__file__).resolve().parents[2] / "our_method_test" / "load_sapien_scene.py"
    command = [sys.executable, str(renderer), "--scene_info_path", str(info_path)]
    if args.no_render:
        command.append("--no-render")
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
