"""Collect SAPIEN robot demonstrations from an action trajectory."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from our_method.envs.sapien.collect_demos import main

if __name__ == "__main__":
    main()
