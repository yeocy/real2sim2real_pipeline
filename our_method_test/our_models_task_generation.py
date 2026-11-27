"""Generate the milk-in-basket task scene from a saved SAPIEN scene."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from our_method.pipeline.task_scene_generation import TaskSceneGenerator


DEFAULT_SCENE = (HERE / "libero_twin_scene" /
                 "07_pick_up_the_milk_and_place_it_in_the_basket" /
                 "sapien" / "scene_info.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-info", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--task-info", type=Path, default=None,
                        help="Task object JSON; defaults to the milk and basket in the scene")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    scene = args.scene_info.expanduser().resolve()
    if not scene.is_file():
        raise FileNotFoundError(f"Generate the SAPIEN source scene first: {scene}")
    output = (args.output.expanduser().resolve() if args.output else
              scene.parent.parent / "sapien_task")
    output.mkdir(parents=True, exist_ok=True)
    task = args.task_info.expanduser().resolve() if args.task_info else output / "task_info.json"
    if args.task_info is None:
        source = json.loads(scene.read_text())
        required = ("milk_1_main", "basket_1_main")
        missing = [name for name in required if name not in source["objects"]]
        if missing:
            raise KeyError(f"Default task requires these scene objects: {missing}")
        task.write_text(json.dumps({
            "task": "Pick up the milk and place it in the basket",
            "objects": {"milk_1_main": {"parent_object": "basket_1_main",
                                        "placement": "inside"}},
        }, indent=2) + "\n")
    success, generated = TaskSceneGenerator()(step_3_output_path=scene,
                                               task_feature_matching_path=task,
                                               save_dir=output)
    if not success:
        raise RuntimeError("SAPIEN task scene generation failed")
    result = Path(generated)
    if not result.is_file() or json.loads(result.read_text()).get("simulator") != "SAPIEN":
        raise RuntimeError(f"SAPIEN task scene was not produced: {result}")
    print(result)
    return result


if __name__ == "__main__":
    main()
