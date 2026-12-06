"""Build a SAPIEN scene from a LIBERO twin input and locally generated meshes.

The scene description is JSON so it can be inspected without importing SAPIEN.
Meshes are converted to OBJ because the installed SAPIEN renderer reads OBJ assets.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from scipy.optimize import linear_sum_assignment
import trimesh
import yaml

try:
    from . import sapien_layout
    from .sapien_asset import convert_npz
except ImportError:
    import sapien_layout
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
    target = sapien_layout.scene_dir(output) / "meshes" / (glb.stem + ".obj")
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


# 배경 메시의 받침면(테이블)은 센서 깊이를 그대로 따라가 충돌 바닥(z = 0)보다 몇 mm ~ 2 cm 위에 울퉁불퉁하게 놓인다.
# 받침면 정점을 카메라 광선을 따라 바닥 바로 아래로 옮긴다. 광선을 따라 옮기므로 입력 카메라에서 본 그림은 그대로다.
FLATTEN_BACKGROUND = os.environ.get("SAPIEN_FLATTEN_BACKGROUND", "1") == "1"
FLATTEN_BAND_M = 0.06       # 이 높이 안의 정점은 전부 바닥으로 (레일 뒤쪽 상판이 3~5 cm 낮게 찍혀서 3 cm 로는 빠졌다)
FLATTEN_FADE_M = 0.10       # 여기까지는 점점 덜 옮긴다 (면이 끊기지 않게)
FLATTEN_TARGET_Z = -0.002   # 물체 바닥과 겹쳐 깜빡이지 않게 2 mm 아래


def flatten_support(vertices: np.ndarray, cam_position) -> np.ndarray:
    cam = np.asarray(cam_position, dtype=np.float64)
    v = vertices.astype(np.float64)
    weight = np.clip((FLATTEN_FADE_M - np.abs(v[:, 2])) / (FLATTEN_FADE_M - FLATTEN_BAND_M), 0.0, 1.0)
    denominator = v[:, 2] - cam[2]
    ok = (weight > 0) & (denominator < -1e-3)
    scale = np.ones(len(v))
    scale[ok] = 1 + ((FLATTEN_TARGET_Z - cam[2]) / denominator[ok] - 1) * weight[ok]
    return (cam + (v - cam) * scale[:, None]).astype(vertices.dtype)


def _add_background_mesh(scene, output_dir: Path, mesh_dir: Path | None = None, flatten_from=None) -> int:
    """Load generated textured background patches as SAPIEN visual actors.

    flatten_from: 카메라 위치(월드). 주면 받침면 정점을 그 카메라의 광선을 따라 바닥 높이로 옮긴다.
    """
    import sapien

    parts_path = output_dir / "background" / "gs" / "mesh" / "parts.npz"
    if not parts_path.exists():
        return 0
    parts = np.load(parts_path)
    target = mesh_dir or output_dir / "sapien" / "background_meshes"
    target.mkdir(parents=True, exist_ok=True)
    count = 0
    for name in parts["names"]:
        name = str(name)
        vertices = parts[f"{name}_verts"]
        if flatten_from is not None:
            vertices = flatten_support(vertices, flatten_from)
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

    # 씬 물체 이름은 재분류 이름이고 에셋은 검출 이름으로 만든다. 물체의 detection 필드로 잇는다.
    by_detection = {info.get("detection", key): key for key, info in scene_source["objects"].items()}
    direct = {by_detection[asset["detection"]]: (asset, report, path)
              for asset, report, path, _ in assets
              if asset.get("detection") in by_detection}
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
    layers = output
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


def _original_camera_info(output_dir: Path) -> dict:
    path = output_dir / "inputs" / "camera_info.json"
    return _read(path) if path.is_file() else {}


def _write_task_info(output_dir: Path, scene_output: Path, cam_pose: list) -> None:
    """기존 형식의 task_info.json (태스크 문장과 twin 월드 좌표계의 카메라)."""
    source = _original_camera_info(output_dir)
    intrinsics = source.get("intrinsics", {})
    (scene_output / "task_info.json").write_text(json.dumps({
        "language_instruction": source.get("task_description", ""),
        "scene_info": sapien_layout.SCENE_INFO_NAME,
        "frame": "twin scene world frame, z-up, meters",
        "robot": None,
        "camera": {"position": cam_pose[0], "quaternion_xyzw": cam_pose[1],
                   "image_width": intrinsics.get("image_width"), "image_height": intrinsics.get("image_height"),
                   "fovy_deg": intrinsics.get("fovy_deg"), "convention": "opengl (-z forward, +y up)"},
    }, indent=2))


def _write_twin_render(output_dir: Path, layers: Path) -> None:
    """scene_render/twin.png: 입력 시점의 물체 레이어를 밝은 바탕에 올린 렌더 (배경 없음)."""
    layer = np.load(layers / "input.npz")
    alpha = layer["alpha"].astype(np.float32)[..., None]
    twin = (layer["rgb"].astype(np.float32) * alpha + 238.0 * (1 - alpha)).round().astype(np.uint8)
    image = Image.fromarray(twin)
    intrinsics = _original_camera_info(output_dir).get("intrinsics", {})
    if intrinsics.get("image_width") and intrinsics.get("image_height"):
        image = image.resize((intrinsics["image_width"], intrinsics["image_height"]), Image.LANCZOS)
    target = sapien_layout.render_dir(output_dir) / "twin.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target)


# 기존 Step 3 설정 (airlab_twin our_method_test/configs/kist_real_scene.yaml 의 값 그대로)
PHYSICS_SETTLE = {"enabled": True, "steps": 300, "check_steps": 150, "fixed_categories": [],
                  "lift_margin_m": 0.001, "xy_tol_m": 0.02, "yaw_tol_deg": 5.0, "revert_xy_yaw": True}
OVERLAY_REFINE = {"enabled": True, "max_shift_m": 0.05, "max_yaw_deg": 20.0}


def _collision_parts(model: str, vertices, faces, collision_dir: Path) -> list[str]:
    """물체 메시의 충돌 형상(볼록 조각)을 만든다. 기존 에셋의 충돌 메시에 해당한다. 같은 메시는 다시 나누지 않는다."""
    from sam3d_asset_builder import coacd_parts

    collision_dir.mkdir(parents=True, exist_ok=True)
    done = collision_dir / f"{model}.json"
    if done.is_file():
        return [str(collision_dir / name) for name in json.loads(done.read_text())]
    names = []
    for index, (part_vertices, part_faces) in enumerate(coacd_parts(np.asarray(vertices), np.asarray(faces))):
        name = f"{model}_{index}.obj"
        trimesh.Trimesh(part_vertices, part_faces, process=False).export(collision_dir / name)
        names.append(name)
    done.write_text(json.dumps(names))
    return [str(collision_dir / name) for name in names]


def build(input_dir: Path, output_dir: Path, render: bool = True,
          layers_views: Path | None = None, resolve_collision: bool = False) -> Path:
    """resolve_collision: 기존 Step 3 의 배치 절차(장면 그래프 -> 겹침 해소 -> 물리 안착 -> 겹쳐 다듬기)를 적용한다."""
    import sapien

    input_dir, output_dir = input_dir.resolve(), output_dir.resolve()
    scene_source = _read(input_dir / "scene_info.json")
    camera_source = _read(input_dir / "camera_info.json")
    output = sapien_layout.scene_dir(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    scene = sapien.Scene()
    scene.set_timestep(1 / 240)
    _add_collision_ground(scene)
    scene.set_ambient_light([0.55, 0.55, 0.55])
    scene.add_directional_light([1, -1, -2], [1, 1, 1])

    objects = {}
    extents = {}
    categories = {}
    actor_ids = {}
    actors = {}
    local_bounds = {}
    local_vertices = {}
    collision_files = {}
    collision_dir = output / "collision"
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
            local_bounds[name] = np.asarray(bounds, dtype=float)
            if resolve_collision:
                data = np.load(npz)
                local_vertices[name] = np.asarray(data["verts"], dtype=float)
                collision_files[name] = _collision_parts(asset["model"], data["verts"], data["faces"], collision_dir)
            else:
                builder.add_box_collision(pose=sapien.Pose(p=center), half_size=half)
            geometry = {"kind": "sam3d_mesh", "detection": asset["detection"],
                        "model": asset["model"], "visual": str(obj), "source": str(npz)}
            extents[name] = (bounds[1] - bounds[0]).tolist()
            categories[name] = (asset.get("category") or name.rsplit("_", 1)[0], asset["model"])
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
            local_bounds[name] = np.asarray(bounds, dtype=float) * np.asarray(scale)
            if resolve_collision:
                scaled = trimesh.load(obj, force="mesh")
                local_vertices[name] = np.asarray(scaled.vertices, dtype=float) * np.asarray(scale)
                collision_files[name] = _collision_parts("".join(ch for ch in name if ch.isalnum()),
                                                         scaled.vertices * np.asarray(scale), scaled.faces, collision_dir)
            else:
                builder.add_box_collision(pose=sapien.Pose(p=center), half_size=half)
            extents[name] = (half * 2).tolist()
            geometry = {"kind": "generated_mesh", "source": str(mesh), "visual": str(obj), "scale": scale,
                        "render_color": color, "color_note": "Vertex colors approximated by median material color"}
        else:
            size = PROXY_SIZE.get(name.split("_1_main")[0], [0.07, 0.07, 0.07])
            half = np.asarray(size) / 2
            builder.add_box_visual(half_size=half, material=[0.65, 0.7, 0.78])
            local_bounds[name] = np.stack([-half, half])
            if resolve_collision:
                box = trimesh.creation.box(extents=half * 2)
                local_vertices[name] = np.asarray(box.vertices, dtype=float)
                collision_files[name] = _collision_parts("".join(ch for ch in name if ch.isalnum()),
                                                         box.vertices, box.faces, collision_dir)
            else:
                builder.add_box_collision(half_size=half)
            extents[name] = list(size)
            geometry = {"kind": "proxy_box", "size": size, "reason": "No matching generated mesh yet"}
        if resolve_collision:
            for part in collision_files[name]:
                builder.add_convex_collision_from_file(part)
            geometry["collision"] = [Path(part).name for part in collision_files[name]]
        actor = builder.build_kinematic(name=name)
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

    camera_position, camera_quat = _camera_pose(camera_source)
    intrinsics = camera_source["intrinsics"]
    width, height = intrinsics["image_width"], intrinsics["image_height"]
    fovy = 2 * math.atan(height / (2 * intrinsics["fy"]))
    camera = scene.add_camera("agentview", width, height, fovy, 0.01, 10)
    # 실측 카메라는 주점이 화면 중앙이 아니다 (cx, cy). 맞추지 않으면 물체가 배경/입력 사진과 어긋난다.
    if all(key in intrinsics for key in ("fx", "fy", "cx", "cy")):
        camera.set_focal_lengths(float(intrinsics["fx"]), float(intrinsics["fy"]))
        camera.set_principal_point(float(intrinsics["cx"]), float(intrinsics["cy"]))
    camera.entity.set_pose(sapien.Pose(p=camera_position, q=[camera_quat[3], *camera_quat[:3]]))
    scene_graph_path = None
    if resolve_collision:
        # 기존 Step 3 (RealSceneGenerator._refine_scene_and_resolve_physics) 순서 그대로:
        # 장면 그래프와 높이 조정 -> 겹침 해소 -> 물리 안착 -> 입력 사진에 겹쳐 다듬기 -> 다시 안착
        import overlay_refine
        import physics_settle
        import sapien_placement

        world = sapien_placement.World({
            name: {"position": info["position"], "orientation_xyzw": info["orientation_xyzw"],
                   "vertices": local_vertices[name], "collision_files": collision_files[name],
                   "category": categories.get(name, (name.rsplit("_", 1)[0],))[0],
                   "mount": {"floor": True, "wall": None}, "articulated": False}
            for name, info in objects.items()})
        scene_graph, all_obj_bbox_info, sorted_z = sapien_placement.infer_scene_graph_and_adjust_height(world, verbose=True)
        scene_graph_path = output / "scene_0_graph.json"
        scene_graph_path.write_text(json.dumps(scene_graph, indent=4))
        obj_names = list(dict(sorted(sorted_z.items(), key=lambda item: item[1]["lower"][0], reverse=True)))
        print("[sapien] depenetrating collisions...")
        sapien_placement.resolve_horizontal_collisions(world, obj_names, scene_graph, verbose=True)
        settle_cfg = physics_settle.resolve_cfg(PHYSICS_SETTLE)
        refine_cfg = overlay_refine.resolve_cfg(OVERLAY_REFINE)
        if settle_cfg is None:
            sapien_placement.resolve_vertical_placement(world, obj_names, scene_graph, all_obj_bbox_info)
        else:
            print("[sapien] physics settle...")
            report = physics_settle.settle_scene(world, scene_graph, settle_cfg)
            (output / "physics_settle_report.json").write_text(json.dumps(report, indent=4))
            if refine_cfg is not None:
                masks = {}
                for name, info in objects.items():
                    detection = info["geometry"].get("detection", name)
                    mask_path = output_dir / "step_1_output" / "segmented_objects" / f"{detection}_nonprojected_mask.png"
                    if mask_path.is_file():
                        masks[name] = np.array(Image.open(mask_path).convert("L")) > 127
                source_camera = camera_source["camera"]
                K = np.array([[camera.fx, 0, camera.cx], [0, camera.fy, camera.cy], [0, 0, 1]])
                renderer = overlay_refine.Renderer(scene, camera, actors, K, source_camera["position"],
                                                   source_camera["orientation"])
                input_rgb = np.array(Image.open(output_dir / "inputs" / "camera_rgb.png").convert("RGB"))
                refine_dir = output / "overlay_refine"
                refine_report = overlay_refine.refine_scene(world, renderer, masks, input_rgb, refine_cfg, str(refine_dir))
                if refine_report["moved"] and not refine_cfg.get("resettle", True):
                    print(f"[overlay_refine] moved {len(refine_report['moved'])} objects (resettle: false)")
                elif refine_report["moved"]:
                    print(f"[overlay_refine] moved {len(refine_report['moved'])} objects, settling again: {refine_report['moved']}")
                    report = physics_settle.settle_scene(world, scene_graph, settle_cfg)
                    (refine_dir / "physics_settle_report.json").write_text(json.dumps(report, indent=4))
        poses = world.poses()
        for name, actor in actors.items():
            quat = poses[name]["orientation_xyzw"]
            actor.set_pose(sapien.Pose(p=poses[name]["position"], q=[quat[3], *quat[:3]]))
            objects[name]["position"] = poses[name]["position"]
            objects[name]["orientation_xyzw"] = quat

    background_parts = _add_background_mesh(scene, output_dir, output / "background_meshes",
                                            camera_position if FLATTEN_BACKGROUND else None)
    # 기존 형식의 물체 항목 (category, model, scale, bbox_extent, tf_from_cam, mount). SAPIEN 로더가 쓰는
    # position / orientation_xyzw / geometry 도 같은 항목에 함께 둔다.
    cam_pose = [list(camera_source["camera"]["position"]), list(camera_source["camera"]["orientation"])]
    world_from_cam = np.eye(4)
    world_from_cam[:3, :3] = Rotation.from_quat(cam_pose[1]).as_matrix()
    world_from_cam[:3, 3] = cam_pose[0]
    for name, info in objects.items():
        world_from_obj = np.eye(4)
        world_from_obj[:3, :3] = Rotation.from_quat(info["orientation_xyzw"]).as_matrix()
        world_from_obj[:3, 3] = info["position"]
        category, model = categories.get(name, (name.rsplit("_", 1)[0], "".join(ch for ch in name if ch.isalnum())))
        objects[name] = {
            "category": category, "model": model,
            "scale": [float(x) for x in info["geometry"].get("scale", [1.0, 1.0, 1.0])],
            "bbox_extent": [float(x) for x in extents[name]],
            "tf_from_cam": (np.linalg.inv(world_from_cam) @ world_from_obj).tolist(),
            "mount": {"floor": True, "wall": None},
            **info,
        }
    result = {
        "resolution": [intrinsics["image_width"], intrinsics["image_height"]],
        "simulator": "SAPIEN",
        "input_dir": str(input_dir),
        "task_description": scene_source.get("task_description"),
        "cam_pose": cam_pose,
        "camera": {"position": camera_position, "orientation_xyzw": camera_quat, "intrinsics": intrinsics},
        "objects": objects,
        "background_mesh_parts": background_parts,
        "background_flattened": bool(FLATTEN_BACKGROUND),
        "background_flatten": {"band_m": FLATTEN_BAND_M, "fade_m": FLATTEN_FADE_M, "target_z": FLATTEN_TARGET_Z},
        "scene_graph": str(scene_graph_path) if scene_graph_path else None,
        "collision_resolved": resolve_collision,
    }
    info_path = output / sapien_layout.SCENE_INFO_NAME
    info_path.write_text(json.dumps(result, indent=2))
    _write_task_info(output_dir, output, cam_pose)
    if render:
        scene.update_render()
        camera.take_picture()
        image = (np.clip(camera.get_picture("Color")[..., :3], 0, 1) * 255).astype(np.uint8)
        Image.fromarray(image).save(output / "scene_0_visualization.png")
    if layers_views is not None:
        layers = sapien_layout.layers_dir(output_dir)
        _capture_layers(scene, camera, actor_ids, camera_source, layers_views, layers)
        _write_twin_render(output_dir, layers)
    return info_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a SAPIEN LIBERO twin scene")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--layers-views", type=Path)
    parser.add_argument("--resolve-collision", action="store_true",
                        help="Apply the original Step 3 placement: scene graph, depenetration, physics settle, overlay refine")
    args = parser.parse_args()
    print(build(args.input, args.output, render=not args.no_render,
                layers_views=args.layers_views, resolve_collision=args.resolve_collision))


if __name__ == "__main__":
    main()
