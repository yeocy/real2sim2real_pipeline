"""Rebuild a SAPIEN Scene from its saved scene_info.json and generated meshes."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import sapien
import trimesh

try:
    from . import sapien_layout
    from .sapien_scene import _add_background_mesh, _add_collision_ground
except ImportError:
    import sapien_layout
    from sapien_scene import _add_background_mesh, _add_collision_ground


def load_scene(info_path: Path):
    """Return (scene, camera, actors) using the saved final object poses."""
    info_path = Path(info_path).expanduser().resolve()
    info = json.loads(info_path.read_text())
    if info.get("simulator") != "SAPIEN":
        raise ValueError(f"Expected SAPIEN scene metadata: {info_path}")
    output_dir, scene_dir = sapien_layout.locate(info_path)
    scene = sapien.Scene()
    scene.set_timestep(1 / 240)
    _add_collision_ground(scene)
    scene.set_ambient_light([0.55, 0.55, 0.55])
    scene.add_directional_light([1, -1, -2], [1, 1, 1])
    background_count = _add_background_mesh(scene, output_dir, scene_dir / "background_meshes",
                                            info["camera"]["position"] if info.get("background_flattened") else None)
    if background_count != info["background_mesh_parts"]:
        raise FileNotFoundError(f"Expected {info['background_mesh_parts']} background parts, found {background_count}")

    actors = {}
    for name, object_info in info["objects"].items():
        geometry = object_info["geometry"]
        kind = geometry["kind"]
        builder = scene.create_actor_builder()
        if kind in {"sam3d_mesh", "generated_mesh"}:
            visual = Path(geometry["visual"])
            if not visual.is_file():
                visual = scene_dir / "meshes" / visual.name
            if not visual.is_file():
                raise FileNotFoundError(visual)
            scale = np.asarray(geometry.get("scale", [1, 1, 1]), dtype=float)
            if kind == "generated_mesh" and "render_color" in geometry:
                builder.add_visual_from_file(str(visual), scale=scale,
                                             material=geometry["render_color"])
            else:
                builder.add_visual_from_file(str(visual), scale=scale)
            if geometry.get("collision"):
                # 씬을 만들 때 쓴 충돌 형상(볼록 조각)을 그대로 쓴다
                for part in geometry["collision"]:
                    builder.add_convex_collision_from_file(str(scene_dir / "collision" / part))
            else:
                bounds = trimesh.load(visual, force="mesh").bounds * scale
                half = np.maximum((bounds[1] - bounds[0]) / 2, 0.005)
                builder.add_box_collision(pose=sapien.Pose(p=bounds.mean(0)), half_size=half)
        elif kind == "proxy_box":
            half = np.asarray(geometry["size"], dtype=float) / 2
            builder.add_box_visual(half_size=half, material=[0.65, 0.7, 0.78])
            builder.add_box_collision(half_size=half)
        else:
            raise ValueError(f"Unsupported geometry kind {kind!r} for {name}")
        actor = builder.build_kinematic(name=name)
        quat = object_info["orientation_xyzw"]
        actor.set_pose(sapien.Pose(p=object_info["position"], q=[quat[3], *quat[:3]]))
        actors[name] = actor

    camera_info = info["camera"]
    intrinsics = camera_info["intrinsics"]
    width, height = int(intrinsics["image_width"]), int(intrinsics["image_height"])
    fovy = 2 * math.atan(height / (2 * intrinsics["fy"]))
    camera = scene.add_camera("agentview", width, height, fovy, 0.01, 10)
    # 실측 카메라는 주점이 화면 중앙이 아니다 (cx, cy). 맞추지 않으면 물체가 배경/입력 사진과 어긋난다.
    if all(key in intrinsics for key in ("fx", "fy", "cx", "cy")):
        camera.set_focal_lengths(float(intrinsics["fx"]), float(intrinsics["fy"]))
        camera.set_principal_point(float(intrinsics["cx"]), float(intrinsics["cy"]))
    quat = camera_info["orientation_xyzw"]
    camera.entity.set_pose(sapien.Pose(p=camera_info["position"], q=[quat[3], *quat[:3]]))
    return scene, camera, actors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene_info_path", type=Path, required=True)
    parser.add_argument("--render_path", type=Path)
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()
    scene, camera, actors = load_scene(args.scene_info_path)
    print(f"SAPIEN scene: {len(actors)} objects")
    if not args.no_render:
        target = args.render_path or args.scene_info_path.parent / "scene_reloaded.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        scene.update_render()
        camera.take_picture()
        image = (np.clip(camera.get_picture("Color")[..., :3], 0, 1) * 255).astype(np.uint8)
        Image.fromarray(image).save(target)
        print(target)


if __name__ == "__main__":
    main()
