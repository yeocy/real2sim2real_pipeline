"""Render the reconstructed objects without adding a robot, at the input camera pose."""
import argparse
import json
import math
import os

os.environ.setdefault("OMNIGIBSON_HEADLESS", "1")

import numpy as np
import torch as th
from PIL import Image

from place_robot_from_extrinsic import save_fg_layers
from our_method.utils.asset_pool import use_pool_usd


def refresh_scene_visualizations(scene, cam, si, task_root, pos, quat):
    """Refresh the final comparison, refinement diagnostics, and full orbit sequence."""
    import cv2
    import imageio.v2 as imageio
    from scipy.spatial.transform import Rotation
    import omnigibson as og
    from our_method.utils.scene_utils import get_vis_cam_trajectory
    from our_method.utils.overlay_refine import _overlay

    root = os.path.join(task_root, "step_3_output", "scene_0")
    source = np.array(Image.open(os.path.join(task_root, "inputs", "camera_rgb.png")).convert("RGB"))

    def capture():
        for _ in range(10):
            og.sim.render()
        obs, meta = cam.get_obs()
        rgb = obs["rgb"][:, :, :3].detach().cpu().numpy()
        if rgb.dtype != np.uint8:
            rgb = (rgb * 255).astype(np.uint8)
        seg = obs["seg_instance"].detach().cpu().numpy()
        names = {int(k): str(v) for k, v in meta["seg_instance"].items()}
        masks = {n: np.isin(seg, [k for k, value in names.items() if value == n]) for n in si["objects"]}
        return rgb, masks

    final_rgb, rendered = capture()
    h, w = final_rgb.shape[:2]
    source = cv2.resize(source, (w, h), interpolation=cv2.INTER_AREA)
    Image.fromarray(np.hstack([source, final_rgb])).save(os.path.join(root, "scene_0_visualization.png"))
    observed = {n: cv2.resize(cv2.imread(os.path.join(task_root, "step_1_output", "segmented_objects",
                                                   n + "_nonprojected_mask.png"), 0), (w, h),
                              interpolation=cv2.INTER_NEAREST) > 127 for n in si["objects"]}
    overlay_dir = os.path.join(root, "overlay_refine")
    report_path = os.path.join(overlay_dir, "report.json")
    if os.path.exists(report_path):
        report = json.load(open(report_path))["objects"]
        before_poses = {}
        for n, info in report.items():
            obj = scene.object_registry("name", n)
            p, q = (x.detach().cpu().numpy().copy() for x in obj.get_position_orientation())
            before_poses[n] = (p, q)
            initial_p = p - np.array([info.get("dx_m", 0), info.get("dy_m", 0), 0])
            initial_q = (Rotation.from_euler("z", -info.get("dyaw_deg", 0), degrees=True) * Rotation.from_quat(q)).as_quat()
            obj.set_position_orientation(th.tensor(initial_p, dtype=th.float), th.tensor(initial_q, dtype=th.float))
        before_rgb, before_masks = capture()
        for n, (p, q) in before_poses.items():
            scene.object_registry("name", n).set_position_orientation(th.tensor(p, dtype=th.float), th.tensor(q, dtype=th.float))
        before = _overlay(source, before_rgb, observed, before_masks,
                          {n: v["iou_before"] for n, v in report.items()}, "before pose refinement (color corrected)")
        after = _overlay(source, final_rgb, observed, rendered,
                         {n: v["iou_after"] for n, v in report.items()}, "after pose refinement (color corrected)")
        for name, rgb in (("before.png", before), ("after.png", after), ("before_after.png", np.hstack([before, after]))):
            Image.fromarray(rgb).save(os.path.join(overlay_dir, name))
        full_report = json.load(open(report_path))
        full_report["color_corrected_previews"] = True
        with open(report_path, "w") as f:
            json.dump(full_report, f, indent=2)

    points = [x.detach().cpu().numpy() for obj in scene.objects for x in obj.aabb]
    lo, hi = np.min(points, axis=0), np.max(points, axis=0)
    center = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, pos[2]]
    radius = float(np.linalg.norm(np.asarray(pos)[:2] - np.asarray(center)[:2]))
    commands = get_vis_cam_trajectory(center, np.asarray(pos), np.asarray(quat), 0, radius, 100)
    frames_dir = os.path.join(root, "scene_visualization")
    os.makedirs(frames_dir, exist_ok=True)
    from pathlib import Path
    for old in Path(frames_dir).glob("vis_frame_*.png"):
        old.unlink()
    with imageio.get_writer(os.path.join(root, "visualization_video.mp4"), fps=20) as writer:
        for i, (p, q) in enumerate(commands):
            cam.set_position_orientation(th.tensor(p, dtype=th.float), th.tensor(q, dtype=th.float))
            rgb, masks = capture()
            alpha = np.any(list(masks.values()), axis=0)
            Image.fromarray(np.dstack([rgb, alpha.astype(np.uint8) * 255])).save(os.path.join(frames_dir, f"vis_frame_{i}.png"))
            writer.append_data(np.where(alpha[:, :, None], rgb, 0).astype(np.uint8))
    cam.set_position_orientation(th.tensor(pos, dtype=th.float), th.tensor(quat, dtype=th.float))
    print("[scene] refreshed comparisons, refinement diagnostics and orbit images/video", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scene_info", required=True)
    ap.add_argument("--camera_info", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers_views")
    ap.add_argument("--capture_instances", action="store_true",
                    help="Save RGB and per-object masks for segmentation-based texture calibration")
    ap.add_argument("--refresh_scene_visualizations", action="store_true")
    args = ap.parse_args()
    with open(args.scene_info) as f:
        si = json.load(f)
    with open(args.camera_info) as f:
        ci = json.load(f)
    intr = ci["intrinsics"]
    w, h = intr["image_width"], intr["image_height"]
    pos, quat = si["cam_pose"]
    fovy = intr.get("fovy_deg", math.degrees(2 * math.atan(h / (2 * intr["fy"]))))

    import omnigibson as og
    from our_method.utils.physics_settle import load_scene

    og.launch()
    use_pool_usd(args.pool)
    scene = load_scene(si, "static", [])
    if scene.robots:
        raise RuntimeError("Expected an object-only scene")
    og.sim.play()
    cam = og.sim.viewer_camera
    cam.image_width, cam.image_height = w, h
    cam.horizontal_aperture = 2 * cam.focal_length * math.tan(math.radians(fovy) / 2) * w / h
    cam.set_position_orientation(th.tensor(pos, dtype=th.float), th.tensor(quat, dtype=th.float))
    if args.capture_instances or args.refresh_scene_visualizations:
        for modality in ("seg_semantic", "seg_instance"):
            if modality not in cam.modalities:
                cam.add_modality(modality)
    prev = None
    for k in range(600):
        og.sim.render()
        if k >= 30 and k % 10 == 0:
            cur = cam.get_obs()[0]["rgb"][:, :, :3].cpu().numpy().astype(np.float32)
            if prev is not None and np.abs(cur - prev).mean() < 0.2:
                break
            prev = cur
    rgb = cam.get_obs()[0]["rgb"][:, :, :3].cpu().numpy()
    rgb = rgb if rgb.dtype == np.uint8 else (rgb * 255).astype(np.uint8)
    os.makedirs(args.out, exist_ok=True)
    Image.fromarray(rgb).save(os.path.join(args.out, "twin.png"))
    if args.capture_instances:
        obs, meta = cam.get_obs()
        seg = obs["seg_instance"].detach().cpu().numpy()
        names = {int(k): str(v) for k, v in meta["seg_instance"].items()}
        masks = {name: np.isin(seg, [k for k, value in names.items() if value == name])
                 for name in si["objects"]}
        np.savez_compressed(os.path.join(args.out, "instances.npz"), rgb=rgb, **masks)
    task = {
        "language_instruction": ci.get("task_description"),
        "scene_info": os.path.basename(args.scene_info),
        "frame": "twin scene world frame, z-up, meters",
        "robot": None,
        "camera": {"position": pos, "quaternion_xyzw": quat, "image_width": w,
                   "image_height": h, "fovy_deg": fovy, "convention": "opengl (-z forward, +y up)"},
    }
    with open(os.path.join(os.path.dirname(args.scene_info), "task_info.json"), "w") as f:
        json.dump(task, f, indent=2)
    from write_libero_info import write_libero_info
    task_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(args.scene_info))))
    write_libero_info(os.path.join(task_root, "inputs"), task_root)
    if args.refresh_scene_visualizations:
        refresh_scene_visualizations(scene, cam, si, task_root, pos, quat)
    if args.layers_views:
        save_fg_layers(cam, si, args.layers_views, os.path.join(args.out, "layers"), pos, quat)
    print(f"[scene] saved without robot -> {args.out}", flush=True)
    og.shutdown()


if __name__ == "__main__":
    main()
