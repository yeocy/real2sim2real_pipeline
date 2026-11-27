"""Reload and render a generated SAPIEN scene from its scene_info.json."""

from pathlib import Path
import runpy


if __name__ == "__main__":
    script = Path(__file__).resolve().parents[2] / "our_method" / "scripts" / "load_scene.py"
    runpy.run_path(str(script), run_name="__main__")
