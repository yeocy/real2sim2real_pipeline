"""Place task objects in a saved SAPIEN scene using generated meshes."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import sapien
import trimesh

from our_method_test.load_sapien_scene import load_scene as load_saved_scene
from our_method_test.sapien_asset import convert_npz


def _source_scene_path(scene_info) -> Path:
    if isinstance(scene_info, (str, Path)):
        path = Path(scene_info).expanduser().resolve()
        info = json.loads(path.read_text())
        if "scene_0" in info:
            info = info["scene_0"]
        elif info.get("simulator") == "SAPIEN":
            return path
    else:
        info = scene_info
    if not info.get("scene_info_path"):
        raise ValueError("Step 3 metadata needs a SAPIEN scene_info_path")
    return Path(info["scene_info_path"]).expanduser().resolve()


def _mesh_bounds(info: dict) -> np.ndarray:
    geometry = info.get("geometry", {})
    if geometry.get("kind") == "proxy_box":
        size = np.asarray(geometry["size"], dtype=float)
        return np.stack([-size / 2, size / 2])
    mesh = Path(geometry["visual"])
    bounds = trimesh.load(mesh, force="mesh").bounds
    scale = np.asarray(geometry.get("scale", [1, 1, 1]), dtype=float)
    return bounds * scale


def _world_bounds(info: dict) -> np.ndarray:
    low, high = _mesh_bounds(info)
    corners = np.array([[x, y, z] for x in (low[0], high[0])
                        for y in (low[1], high[1]) for z in (low[2], high[2])])
    rotation = Rotation.from_quat(info["orientation_xyzw"])
    points = rotation.apply(corners) + np.asarray(info["position"], dtype=float)
    return np.stack([points.min(0), points.max(0)])


def _resolve_task_mesh(info: dict, source_output: Path, target_meshes: Path,
                       asset_dir: Path | None) -> Path:
    geometry = info.get("geometry") or {}
    model = str(info.get("model", ""))
    candidates = [geometry.get("visual"), info.get("visual_mesh"),
                  info.get("mesh_path"), info.get("asset_path"),
                  model if Path(model).suffix.lower() in {".obj", ".glb", ".npz"} else None]
    if model:
        candidates.extend([source_output / "sam3d_pool" / "_build" / f"{model}.npz",
                           source_output / "step_3_output" / "scene_0" / "meshes" / f"{model}.obj",
                           source_output / "sapien" / "meshes" / f"{model}.obj"])
        if asset_dir:
            candidates.extend([asset_dir / f"{model}.obj", asset_dir / f"{model}.glb",
                               asset_dir / f"{model}.npz"])
    source = next((Path(p).expanduser().resolve() for p in candidates
                   if p is not None and Path(p).expanduser().is_file()), None)
    if source is None:
        raise FileNotFoundError(f"Task model {model!r} has no generated OBJ, GLB, or NPZ mesh")
    target_meshes.mkdir(parents=True, exist_ok=True)
    if source.suffix.lower() == ".npz":
        target, _ = convert_npz(source, target_meshes)
    elif source.suffix.lower() == ".glb":
        target = target_meshes / f"{source.stem}.obj"
        trimesh.load(source, force="scene").to_mesh().export(target)
    elif source.suffix.lower() == ".obj":
        target = target_meshes / source.name
        if source != target:
            shutil.copy2(source, target)
            mtl = source.with_suffix(".mtl")
            if mtl.is_file():
                shutil.copy2(mtl, target_meshes / mtl.name)
                for texture in mtl.parent.glob(f"{source.stem}*albedo*.png"):
                    shutil.copy2(texture, target_meshes / texture.name)
    else:
        raise ValueError(f"Unsupported generated asset format: {source}")
    return target


def _placement_position(parent: dict | None, child_bounds: np.ndarray,
                        placement: str, camera_position: np.ndarray) -> np.ndarray:
    child_low, child_high = child_bounds
    child_half = (child_high - child_low) / 2
    child_center = (child_high + child_low) / 2
    if parent is None:
        if placement not in {"floor", "ground", "above", "on"}:
            raise ValueError(f"Placement {placement!r} needs a parent object")
        return np.array([0, 0, 0.01 - child_low[2]])
    low, high = _world_bounds(parent)
    center = (low + high) / 2
    parent_half = (high - low) / 2
    position = center - child_center
    gap = 0.005
    if placement in {"above", "on", "ontop", "top"}:
        position[2] = high[2] + gap - child_low[2]
    elif placement in {"inside", "in"}:
        position[2] = low[2] + gap - child_low[2]
        if np.any(2 * child_half[:2] > 2 * parent_half[:2]):
            raise ValueError("Task object does not fit inside parent horizontal bounds")
    elif placement in {"below", "under"}:
        position[2] = max(0.01 - child_low[2], low[2] - gap - child_high[2])
    elif placement in {"front", "behind", "back", "left", "right", "near"}:
        toward = camera_position[:2] - center[:2]
        norm = np.linalg.norm(toward)
        toward = toward / norm if norm > 1e-8 else np.array([0.0, -1.0])
        left = np.array([-toward[1], toward[0]])
        direction = {"front": toward, "behind": -toward, "back": -toward,
                     "left": left, "right": -left, "near": toward}[placement]
        distance = np.dot(np.abs(direction), parent_half[:2] + child_half[:2]) + gap
        position[:2] = center[:2] + direction * distance - child_center[:2]
        position[2] = max(0.01 - child_low[2], low[2] - child_low[2])
    else:
        raise ValueError(f"Unsupported task placement: {placement}")
    return position


class TaskSceneGenerator:
    def __init__(self, verbose=False):
        self.verbose = verbose
        self.scene = None
        self.camera = None

    def __call__(self, step_1_output_path=None, step_2_output_path=None,
                 step_3_output_path=None, task_feature_matching_path=None,
                 gpt_api_key=None, gpt_version="4o", n_scenes=1,
                 sampling_method="ordered", resolve_collision=True,
                 discard_objs=None, save_dir=None, visualize_scene=False,
                 visualize_scene_tilt_angle=0, visualize_scene_radius=5,
                 save_visualization=True, asset_dir=None):
        if n_scenes != 1:
            raise ValueError("SAPIEN task scene generation currently produces one scene")
        source_info_path = _source_scene_path(step_3_output_path)
        from our_method_test import sapien_layout
        source_output = sapien_layout.locate(source_info_path)[0]
        if task_feature_matching_path is None:
            raise ValueError("Task object JSON is required")
        task_path = Path(task_feature_matching_path).expanduser().resolve()
        task_info = json.loads(task_path.read_text())
        if isinstance(task_info, list):
            if len(task_info) != 1:
                raise ValueError("Specify one task object JSON at a time")
            task_info = json.loads(Path(task_info[0]).read_text())
        base = Path(save_dir).expanduser().resolve() if save_dir else task_path.parent.parent
        output = base / "task_scene_generation"
        output.mkdir(parents=True, exist_ok=True)
        background = source_output / "background"
        if background.is_dir() and not (output / "background").exists():
            (output / "background").symlink_to(background, target_is_directory=True)
        scene, camera, actors = load_saved_scene(source_info_path)
        self.scene, self.camera = scene, camera
        result = deepcopy(json.loads(source_info_path.read_text()))
        target_meshes = output / "sapien" / "meshes"
        discarded = set(discard_objs.split(",")) if isinstance(discard_objs, str) and discard_objs else set(discard_objs or [])
        asset_root = Path(asset_dir).expanduser().resolve() if asset_dir else None
        camera_position = np.asarray(result["camera"]["position"], dtype=float)
        added = []
        reused = []
        pending = dict(task_info["objects"])
        ordered = []
        while pending:
            ready = [name for name, info in pending.items()
                     if info.get("parent_object") not in pending]
            if not ready:
                raise ValueError(f"Cyclic task object placements: {list(pending)}")
            for name in ready:
                ordered.append((name, pending.pop(name)))
        for name, info in ordered:
            if name in discarded:
                continue
            if name in actors:
                # Existing detected objects are already part of the scene.
                # Keep their initial pose for manipulation tasks.
                reused.append(name)
                continue
            parent_name = info.get("parent_object")
            parent = result["objects"].get(parent_name)
            if parent_name and parent is None and parent_name not in {"floor", "ground"}:
                raise KeyError(f"Task parent object {parent_name!r} is not in SAPIEN scene")
            visual = _resolve_task_mesh(info, source_output, target_meshes, asset_root)
            mesh_bounds = trimesh.load(visual, force="mesh").bounds
            scale = np.asarray(info.get("scale", [1, 1, 1]), dtype=float)
            if scale.shape != (3,) or np.any(scale <= 0):
                raise ValueError(f"Invalid scale for {name}: {scale}")
            scaled_bounds = mesh_bounds * scale
            placement = str(info.get("placement", "above")).lower()
            position = _placement_position(parent, scaled_bounds, placement, camera_position)
            builder = scene.create_actor_builder()
            builder.add_visual_from_file(str(visual), scale=scale)
            half = np.maximum((scaled_bounds[1] - scaled_bounds[0]) / 2, 0.005)
            center = scaled_bounds.mean(0)
            builder.add_box_collision(pose=sapien.Pose(p=center), half_size=half)
            actor = builder.build_kinematic(name=name) if placement in {"inside", "in"} else builder.build(name=name)
            actor.set_pose(sapien.Pose(p=position))
            actors[name] = actor
            result["objects"][name] = {
                "position": position.tolist(), "orientation_xyzw": [0, 0, 0, 1],
                "category": info.get("category"), "model": info.get("model"),
                "parent_object": parent_name, "placement": placement,
                "geometry": {"kind": "generated_mesh", "visual": str(visual),
                             "scale": scale.tolist()}}
            added.append(name)
        if resolve_collision:
            for _ in range(240):
                scene.step()
            for name in added:
                actor = actors[name]
                result["objects"][name]["position"] = actor.pose.p.tolist()
                result["objects"][name]["orientation_xyzw"] = actor.pose.q[[1, 2, 3, 0]].tolist()
        result["task_description"] = task_info.get("task", result.get("task_description"))
        result["task_objects"] = added
        result["reused_task_objects"] = reused
        result["physics_settled"] = bool(resolve_collision)
        info_path = output / "sapien" / "scene_info.json"
        info_path.parent.mkdir(parents=True, exist_ok=True)
        info_path.write_text(json.dumps(result, indent=2))
        scene.update_render()
        camera.take_picture()
        rgb = (np.clip(camera.get_picture("Color")[..., :3], 0, 1) * 255).astype(np.uint8)
        Image.fromarray(rgb).save(info_path.parent / "scene.png")
        views = background / "gs" / "views.json"
        camera_source_path = Path(result["input_dir"]) / "camera_info.json"
        if views.is_file() and camera_source_path.is_file():
            from our_method_test.sapien_scene import _capture_layers

            camera_source = json.loads(camera_source_path.read_text())
            actor_ids = {name: actor.per_scene_id for name, actor in actors.items()}
            _capture_layers(scene, camera, actor_ids, camera_source, views, info_path.parent)
            command = [sys.executable,
                       str(Path(__file__).resolve().parents[2] / "our_method_test" / "composite_layers.py"),
                       "--gs_dir", str(background / "gs"),
                       "--layers_dir", str(info_path.parent / "layers"),
                       "--out", str(info_path.parent / "composite")]
            mask = background / "mask.png"
            if mask.is_file():
                command.extend(["--bg_mask", str(mask)])
            subprocess.run(command, check=True)
        return True, str(info_path)

    @staticmethod
    def load_scene(scene_info, visual_only=False):
        scene, camera, _ = load_saved_scene(_source_scene_path(scene_info))
        info = json.loads(_source_scene_path(scene_info).read_text())
        return scene, info["cam_pose"]

    def take_photo(self, n_render_steps=5):
        if self.scene is None or self.camera is None:
            raise RuntimeError("Generate a SAPIEN task scene before taking a photo")
        for _ in range(max(1, n_render_steps)):
            self.scene.update_render()
        self.camera.take_picture()
        return (np.clip(self.camera.get_picture("Color")[..., :3], 0, 1) * 255).astype(np.uint8)
