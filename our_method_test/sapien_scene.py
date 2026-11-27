"""Build a SAPIEN scene from a LIBERO twin input and locally generated meshes.

The scene description is JSON so it can be inspected without importing SAPIEN.
Meshes are converted to OBJ because the installed SAPIEN renderer reads OBJ assets.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from scipy.optimize import linear_sum_assignment
import trimesh
import yaml

try:
    from .sapien_asset import convert_npz
except ImportError:
    from sapien_asset import convert_npz


DEFAULT_INPUT = Path(__file__).resolve().parents[1] / "our_method_test/inputs_libero_twin_scene/07_pick_up_the_milk_and_place_it_in_the_basket"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "our_method_test/libero_twin_scene/07_pick_up_the_milk_and_place_it_in_the_basket"

# The generated names are semantic descriptions; unmapped LIBERO objects use a
# clearly reported proxy until their own mesh is supplied.
ASSET_HINTS = {
    "milk": "milk_carton",
    "basket": "wicker_basket",
    "tomato_sauce": "tin_can",
}
PROXY_SIZE = {
    "cream_cheese": [0.07, 0.05, 0.025],
    "butter": [0.08, 0.04, 0.025],
    "orange_juice": [0.07, 0.07, 0.14],
    "chocolate_pudding": [0.06, 0.06, 0.04],
}


def _read(path: Path) -> dict:
    with path.open() as stream:
        return json.load(stream)


def _mesh_for(name: str, output: Path) -> Path | None:
    pool = output / "sam3d"
    exact = list(pool.glob(f"mesh_scene_{name}_*.glb"))
    if exact:
        return sorted(exact)[0]
    stem = name.split("_1_main")[0]
    hint = ASSET_HINTS.get(stem)
    matches = list(pool.glob(f"mesh_scene_{hint}_*.glb")) if hint else []
    return sorted(matches)[0] if matches else None


def _prepare_mesh(glb: Path, output: Path) -> tuple[Path, list[float]]:
    target = output / "sapien" / "meshes" / (glb.stem + ".obj")
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() or target.stat().st_mtime < glb.stat().st_mtime:
        mesh = trimesh.load(glb, force="scene").to_mesh()
        mesh.export(target)
    pose_path = glb.with_name(glb.name.replace("mesh_", "pose_").replace(".glb", ".json"))
    scale = _read(pose_path).get("scale", [[1, 1, 1]])[0] if pose_path.exists() else [1, 1, 1]
    return target, [float(x) for x in scale]


def _camera_pose(camera_info: dict) -> tuple[list[float], list[float]]:
    camera = camera_info["camera"]
    ogl = Rotation.from_quat(camera["orientation"])
    # SAPIEN camera axes: +x forward, +y left, +z up.
    # Input OpenGL axes: -z forward, +x right, +y up.
    basis = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], dtype=float)
    quat = (ogl * Rotation.from_matrix(basis)).as_quat()
    return list(camera["position"]), list(quat)


def _add_collision_ground(scene) -> None:
    """Keep a physics floor without a coplanar rendered surface.

    The textured depth mesh provides the visible floor. Rendering SAPIEN's
    default ground at z=0 along with that mesh causes severe z fighting.
    """
    import sapien

    builder = scene.create_actor_builder()
    builder.add_box_collision(pose=sapien.Pose(p=[0, 0, -0.01]),
                              half_size=[20, 20, 0.01])
    builder.build_static(name="collision_ground")


def _add_background_mesh(scene, output_dir: Path) -> int:
    """Load generated textured background patches as SAPIEN visual actors."""
    import sapien

    parts_path = output_dir / "background" / "gs" / "mesh" / "parts.npz"
    if not parts_path.exists():
        return 0
    parts = np.load(parts_path)
    target = output_dir / "sapien" / "background_meshes"
    target.mkdir(parents=True, exist_ok=True)
    count = 0
    for name in parts["names"]:
        name = str(name)
        vertices = parts[f"{name}_verts"]
        faces = parts[f"{name}_faces"]
        uvs = parts[f"{name}_uvs"]
        texture_source = parts_path.parent / f"tex_{name}.png"
        if not len(faces) or not texture_source.exists():
            continue
        obj = target / f"{name}.obj"
        mtl = target / f"{name}.mtl"
        texture = target / f"tex_{name}.png"
        shutil.copy2(texture_source, texture)
        mtl.write_text(f"newmtl background\nKd 1 1 1\nmap_Kd {texture.name}\n")
        with obj.open("w") as stream:
            stream.write(f"mtllib {mtl.name}\nusemtl background\n")
            for v in vertices:
                stream.write(f"v {v[0]:.8f} {v[1]:.8f} {v[2]:.8f}\n")
            for uv in uvs:
                stream.write(f"vt {uv[0]:.8f} {uv[1]:.8f}\n")
            for f in faces + 1:
                stream.write(f"f {f[0]}/{f[0]} {f[1]}/{f[1]} {f[2]}/{f[2]}\n")
        material = sapien.render.RenderMaterial(
            emission=[1, 1, 1, 1], base_color=[0, 0, 0, 1])
        material.set_emission_texture(sapien.render.RenderTexture2D(str(texture)))
        builder = scene.create_actor_builder()
        builder.add_visual_from_file(str(obj), material=material)
        builder.build_static(name=f"background_{name}")
        count += 1
    return count


def _match_pool_assets(scene_source: dict, camera_source: dict, output_dir: Path) -> dict:
    """Match Step 1 masks to LIBERO object poses in the same camera frame."""
    report_path = output_dir / "sam3d_pool" / "sam3d_assets.json"
    spec_path = output_dir / "sam3d" / "spec.yaml"
    if not report_path.exists() or not spec_path.exists():
        return {}
    rows = _read(report_path)
    spec = yaml.safe_load(spec_path.read_text())
    by_model = {r["model"]: r for r in rows}
    assets = []
    for asset in spec["assets"]:
        if asset["model"] not in by_model:
            continue
        prompt, index = asset["instance"].rsplit("_", 1)
        mask_path = Path(spec["sam3d_dir"]) / "sam3" / spec["image_stem"] / f"{prompt}.npy"
        npz_path = Path(spec["pool"]) / "_build" / f"{asset['model']}.npz"
        if not mask_path.exists() or not npz_path.exists():
            continue
        mask = np.load(mask_path, mmap_mode="r")[int(index)]
        ys, xs = np.nonzero(mask)
        if not len(xs):
            continue
        image_width = camera_source["intrinsics"]["image_width"]
        image_height = camera_source["intrinsics"]["image_height"]
        centroid = np.array([xs.mean() * image_width / mask.shape[1],
                             ys.mean() * image_height / mask.shape[0]])
        assets.append((asset, by_model[asset["model"]], npz_path, centroid))
    if not assets:
        return {}

    direct = {asset["detection"]: (asset, report, path)
              for asset, report, path, _ in assets
              if asset.get("detection") in scene_source["objects"]}
    if len(direct) == len(assets):
        return direct

    cam = camera_source["camera"]
    R = Rotation.from_quat(cam["orientation"]).as_matrix()
    K = np.asarray(camera_source["intrinsics"]["matrix"])
    names, points = [], []
    for name, info in scene_source["objects"].items():
        if name == "floor":
            continue
        pc = R.T @ (np.asarray(info["position"]) - np.asarray(cam["position"]))
        depth = -pc[2]
        if depth <= 0:
            continue
        points.append([K[0, 0] * pc[0] / depth + K[0, 2],
                       -K[1, 1] * pc[1] / depth + K[1, 2]])
        names.append(name)
    if not points:
        return {}
    distances = np.linalg.norm(np.asarray(points)[:, None, :] -
                               np.asarray([a[3] for a in assets])[None, :, :], axis=2)
    row_indices, column_indices = linear_sum_assignment(distances)
    return {names[i]: assets[j][:3] for i, j in zip(row_indices, column_indices)}


def _capture_layers(scene, camera, objects, camera_source, views_path: Path, output: Path) -> None:
    """Save RGB, planar depth and object alpha for the GS compositor."""
    import sapien

    views = _read(views_path)["views"]
    cam_source = camera_source["camera"]
    T_input = np.eye(4)
    T_input[:3, :3] = Rotation.from_quat(cam_source["orientation"]).as_matrix()
    T_input[:3, 3] = cam_source["position"]
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    basis = Rotation.from_matrix(np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]]))
    layers = output / "layers"
    layers.mkdir(parents=True, exist_ok=True)
    for view in views:
        T = T_input @ flip @ np.asarray(view["T_in_view"]) @ flip
        quat = (Rotation.from_matrix(T[:3, :3]) * basis).as_quat()
        camera.entity.set_pose(sapien.Pose(p=T[:3, 3], q=[quat[3], *quat[:3]]))
        scene.update_render()
        camera.take_picture()
        rgb = (np.clip(camera.get_picture("Color")[..., :3], 0, 1) * 255).astype(np.uint8)
        segmentation = camera.get_picture("Segmentation")
        alpha = np.isin(segmentation[..., 1], list(objects.values()))
        depth = np.where(alpha, -camera.get_picture("Position")[..., 2], np.inf).astype(np.float32)
        np.savez_compressed(layers / f"{view['name']}.npz", rgb=rgb, depth=depth,
                            alpha=alpha, T_scene_cam_gl=T)
        print(f"[sapien] layer {view['name']}: {alpha.mean() * 100:.1f}% foreground")


def build(input_dir: Path, output_dir: Path, render: bool = True,
          layers_views: Path | None = None, settle: bool = False) -> Path:
    import sapien

    input_dir, output_dir = input_dir.resolve(), output_dir.resolve()
    scene_source = _read(input_dir / "scene_info.json")
    camera_source = _read(input_dir / "camera_info.json")
    output = output_dir / "sapien"
    output.mkdir(parents=True, exist_ok=True)

    scene = sapien.Scene()
    scene.set_timestep(1 / 240)
    _add_collision_ground(scene)
    scene.set_ambient_light([0.55, 0.55, 0.55])
    scene.add_directional_light([1, -1, -2], [1, 1, 1])
    background_parts = _add_background_mesh(scene, output_dir)

    objects = {}
    actor_ids = {}
    actors = {}
    matched = _match_pool_assets(scene_source, camera_source, output_dir)
    for name, source in scene_source["objects"].items():
        if name == "floor":
            continue
        mesh = _mesh_for(name, output_dir) if name not in matched else None
        builder = scene.create_actor_builder()
        if name in matched:
            asset, report, npz = matched[name]
            obj, bounds = convert_npz(npz, output / "meshes")
            builder.add_visual_from_file(str(obj))
            half = np.maximum((bounds[1] - bounds[0]) / 2, 0.005)
            center = bounds.mean(0)
            builder.add_box_collision(pose=sapien.Pose(p=center), half_size=half)
            geometry = {"kind": "sam3d_mesh", "detection": asset["detection"],
                        "model": asset["model"], "visual": str(obj), "source": str(npz)}
        elif mesh:
            obj, scale = _prepare_mesh(mesh, output_dir)
            mesh_data = trimesh.load(mesh, force="scene").to_mesh()
            vertex_colors = mesh_data.visual.vertex_colors[:, :3]
            color = (np.median(vertex_colors, axis=0) / 255).tolist()
            builder.add_visual_from_file(str(obj), scale=scale, material=color)
            # A simple bounding box keeps the object collidable without requiring
            # convex decomposition of arbitrary generated mesh topology.
            bounds = trimesh.load(obj, force="mesh").bounds
            half = np.maximum((bounds[1] - bounds[0]) * np.asarray(scale) / 2, 0.005)
            center = (bounds[0] + bounds[1]) * np.asarray(scale) / 2
            builder.add_box_collision(pose=sapien.Pose(p=center), half_size=half)
            geometry = {"kind": "generated_mesh", "source": str(mesh), "visual": str(obj), "scale": scale,
                        "render_color": color, "color_note": "Vertex colors approximated by median material color"}
        else:
            size = PROXY_SIZE.get(name.split("_1_main")[0], [0.07, 0.07, 0.07])
            half = np.asarray(size) / 2
            builder.add_box_visual(half_size=half, material=[0.65, 0.7, 0.78])
            builder.add_box_collision(half_size=half)
            geometry = {"kind": "proxy_box", "size": size, "reason": "No matching generated mesh yet"}
        actor = builder.build(name=name) if settle else builder.build_kinematic(name=name)
        if name in matched and "registration" in matched[name][1]:
            reg = matched[name][1]["registration"]
            position = reg["t_place"]
            quat = Rotation.from_euler("z", reg["yaw"]).as_quat().tolist()
        else:
            position, quat = source["position"], source["orientation"]
        actor.set_pose(sapien.Pose(p=position, q=[quat[3], *quat[:3]]))
        actor_ids[name] = actor.per_scene_id
        actors[name] = actor
        objects[name] = {"position": position, "orientation_xyzw": quat,
                         "reference_position": source["position"], "geometry": geometry}

    if settle:
        for _ in range(240):
            scene.step()
        for name, actor in actors.items():
            objects[name]["position"] = actor.pose.p.tolist()
            objects[name]["orientation_xyzw"] = actor.pose.q[[1, 2, 3, 0]].tolist()

    camera_position, camera_quat = _camera_pose(camera_source)
    intrinsics = camera_source["intrinsics"]
    width, height = intrinsics["image_width"], intrinsics["image_height"]
    fovy = 2 * math.atan(height / (2 * intrinsics["fy"]))
    camera = scene.add_camera("agentview", width, height, fovy, 0.01, 10)
    camera.entity.set_pose(sapien.Pose(p=camera_position, q=[camera_quat[3], *camera_quat[:3]]))
    result = {
        "simulator": "SAPIEN",
        "input_dir": str(input_dir),
        "task_description": scene_source.get("task_description"),
        "cam_pose": [list(camera_source["camera"]["position"]),
                     list(camera_source["camera"]["orientation"])],
        "camera": {"position": camera_position, "orientation_xyzw": camera_quat, "intrinsics": intrinsics},
        "objects": objects,
        "background_mesh_parts": background_parts,
        "physics_settled": settle,
    }
    info_path = output / "scene_info.json"
    info_path.write_text(json.dumps(result, indent=2))
    if render:
        scene.update_render()
        camera.take_picture()
        image = (np.clip(camera.get_picture("Color")[..., :3], 0, 1) * 255).astype(np.uint8)
        Image.fromarray(image).save(output / "scene.png")
    if layers_views is not None:
        _capture_layers(scene, camera, actor_ids, camera_source, layers_views, output)
    return info_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a SAPIEN LIBERO twin scene")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--layers-views", type=Path)
    parser.add_argument("--settle", action="store_true", help="Run one second of SAPIEN rigid body physics")
    args = parser.parse_args()
    print(build(args.input, args.output, render=not args.no_render,
                layers_views=args.layers_views, settle=args.settle))


if __name__ == "__main__":
    main()
