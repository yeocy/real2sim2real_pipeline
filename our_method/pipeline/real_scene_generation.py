"""Step 3 scene generation with SAPIEN and generated SAM3D meshes.

The old Step 2 OmniGibson cousin selection is superseded by meshes made from
Step 1 object masks. The output keeps the Step 3 index JSON so callers can
find scene_0 while each entry points to the standalone SAPIEN scene metadata.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

import numpy as np


_SCRIPTS = Path(__file__).resolve().parents[2] / "our_method_test"

from our_method_test import sapien_layout  # noqa: E402


class RealSceneGenerator:
    SAMPLING_METHODS = {"random", "ordered"}
    _last_camera = None
    _last_scene = None

    def __init__(self, verbose: bool = False):
        self.verbose = verbose

    def __call__(
        self,
        step_1_output_path,
        step_2_output_path=None,
        n_scenes=1,
        sampling_method="random",
        resolve_collision=True,
        discard_objs=None,
        save_dir=None,
        visualize_scene=False,
        visualize_scene_tilt_angle=0,
        visualize_scene_radius=5,
        save_visualization=True,
    ):
        if sampling_method not in self.SAMPLING_METHODS:
            raise ValueError(f"Unsupported sampling method: {sampling_method}")
        if n_scenes != 1:
            raise ValueError("SAPIEN Step 3 currently generates one scene per Step 1 input")
        if not resolve_collision:
            raise ValueError("SAPIEN Step 3 requires physics settling for this pipeline")
        if not step_1_output_path:
            raise ValueError("Step 1 output is required to generate SAPIEN meshes")
        step1 = Path(step_1_output_path).expanduser().resolve()
        if not step1.is_file():
            raise FileNotFoundError(step1)
        base = Path(save_dir).expanduser().resolve() if save_dir else (
            Path(step_2_output_path).expanduser().resolve().parent if step_2_output_path
            else step1.parent)
        # 기존 출력 형식: sam3d/, sam3d_pool/, background/, scene_bg/ 등은 태스크 폴더(base) 바로 아래에,
        # 씬 정보는 step_3_output/scene_0/scene_0_info.json 에 쓴다 (our_method_test/sapien_layout.py).
        output = base / "step_3_output"
        scene_output = base
        input_dir = sapien_layout.sapien_input_dir(base)
        input_dir.parent.mkdir(parents=True, exist_ok=True)
        if discard_objs is None:
            discarded = ""
        elif isinstance(discard_objs, str):
            discarded = discard_objs
        else:
            discarded = ",".join(discard_objs)
        python = os.environ.get("SAPIEN_PYTHON", "/home/yeocy/Downloads/myanaconda/envs/airlab_sapien/bin/python")
        if not Path(python).is_file():
            raise FileNotFoundError(f"SAPIEN interpreter is missing: {python}")
        adapter = [python, str(_SCRIPTS / "step1_to_sapien_input.py"),
                   "--step1", str(step1), "--input", str(input_dir),
                   "--output", str(scene_output), "--discard", discarded]
        runner = [python, str(_SCRIPTS / "run_sapien_pipeline.py"),
                  "--input", str(input_dir), "--output", str(scene_output)]
        for command in (adapter, runner):
            if self.verbose:
                print("[SAPIEN Step 3]", " ".join(command), flush=True)
            subprocess.run(command, check=True)
        scene_path = sapien_layout.scene_info_path(base)
        scene_info = json.loads(scene_path.read_text())
        scene_info["scene_info_path"] = str(scene_path)
        scene_info["asset_source"] = "sam3d_from_step_1_masks"
        scene_info["step_1_output_path"] = str(step1)
        if step_2_output_path is not None:
            scene_info["step_2_output_path"] = str(Path(step_2_output_path).expanduser().resolve())
        index = output / "step_3_output_info.json"
        index.write_text(json.dumps({"scene_0": scene_info}, indent=2))
        return True, str(index)

    @staticmethod
    def create_scene(floor=True, sky=True):
        import sapien

        scene = sapien.Scene()
        scene.set_timestep(1 / 240)
        if floor:
            scene.add_ground(0)
        scene.set_ambient_light([0.55, 0.55, 0.55])
        scene.add_directional_light([1, -1, -2], [1, 1, 1])
        return scene

    @classmethod
    def load_cousin_scene(cls, scene_info, visual_only=False):
        from our_method_test.load_sapien_scene import load_scene

        if isinstance(scene_info, (str, Path)):
            path = Path(scene_info).expanduser().resolve()
            info = json.loads(path.read_text())
            if "scene_0" in info:
                info = info["scene_0"]
            elif info.get("simulator") == "SAPIEN":
                info.setdefault("scene_info_path", str(path))
        else:
            info = scene_info
        scene_path = info.get("scene_info_path")
        if not scene_path:
            raise ValueError("SAPIEN Step 3 metadata requires scene_info_path")
        scene, camera, _actors = load_scene(Path(scene_path))
        cls._last_scene = scene
        cls._last_camera = camera
        return scene

    def take_photo(self, n_render_steps=5):
        if self._last_scene is None or self._last_camera is None:
            raise RuntimeError("Load a SAPIEN scene before taking a photo")
        for _ in range(max(1, n_render_steps)):
            self._last_scene.update_render()
        self._last_camera.take_picture()
        color = self._last_camera.get_picture("Color")
        return (np.clip(color[..., :3], 0, 1) * 255).astype(np.uint8)

    def joint_test(self, scene, n_render_steps=5):
        raise ValueError("Generated rigid SAM3D assets have no articulated joints")
