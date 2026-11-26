"""Same-view metric depth calibration and pose-only augmentation (no SAM3D)."""
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def depth_array(value):
    value = np.asarray(value, dtype=np.float64)
    if value.ndim == 3 and value.shape[-1] == 1:
        value = value[..., 0]
    if value.ndim != 2:
        raise ValueError("Depth must be HxW or HxWx1, planar camera z in meters")
    return value


def calibrate_depth(prediction, reference, mask, min_pixels=100):
    """Robust multiplicative fit on SAME-VIEW corresponding pixels; invalids stay NaN."""
    pred, ref = depth_array(prediction), depth_array(reference)
    if pred.shape != ref.shape or np.asarray(mask).shape != pred.shape:
        raise ValueError("Depth calibration needs same-view, same-resolution correspondence")
    valid = np.asarray(mask, bool) & np.isfinite(pred) & np.isfinite(ref) & (pred > 0) & (ref > 0)
    if valid.sum() < min_pixels:
        raise ValueError("Not enough valid GT depth correspondences")
    ratios = ref[valid] / pred[valid]
    log_ratio = np.log(ratios)
    center = np.median(log_ratio)
    mad = np.median(np.abs(log_ratio - center))
    inliers = np.abs(log_ratio - center) <= max(3 * 1.4826 * mad, 0.02)
    if inliers.sum() < min_pixels:
        raise ValueError("Not enough consistent GT depth correspondences")
    gain = float(np.median(ratios[inliers]))
    calibrated = np.where(np.isfinite(pred) & (pred > 0), pred * gain, np.nan)
    error = float(np.median(np.abs(calibrated[valid][inliers] - ref[valid][inliers]) / ref[valid][inliers]))
    return calibrated, {"scale": gain, "inlier_pixels": int(inliers.sum()), "median_relative_error": error,
                        "scene_scale_changed": False}


def infer_depth(image, device="cuda"):
    import hashlib, os
    cache = Path.home()/'.cache/prism_depth'
    key = hashlib.sha256(Path(image).read_bytes()+b'unidepth-v2-vitl14-float-v1').hexdigest()
    saved = cache/f'{key}.npy'
    if saved.exists():
        return depth_array(np.load(saved))
    from our_method.utils.gpu_slot import gpu_slot
    with gpu_slot():
        if os.getenv('PRISM_OFFLINE_SCENE_WORKER') == '1' and os.getenv('CUDA_VISIBLE_DEVICES') == '' and str(device).startswith('cuda'):
            import subprocess, sys, tempfile
            with tempfile.TemporaryDirectory(prefix='prism_depth_worker_') as directory:
                output = str(Path(directory)/'depth.npy')
                code = ('import sys,numpy as np;from our_method.pipeline.pose_augmentation import _infer_depth_unlocked;'
                        'np.save(sys.argv[2],_infer_depth_unlocked(sys.argv[1],sys.argv[3]))')
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=os.getenv('PRISM_RENDER_CUDA_VISIBLE_DEVICES','0'))
                subprocess.run([sys.executable,'-c',code,str(image),output,str(device)],env=env,check=True)
                return depth_array(np.load(output))
        return _infer_depth_unlocked(image, device)


def _infer_depth_unlocked(image, device="cuda"):
    """Retain raw float depth; the existing PNG wrapper quantizes it for display."""
    import hashlib
    cache = Path.home()/'.cache/prism_depth'
    cache.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(Path(image).read_bytes()+b'unidepth-v2-vitl14-float-v1').hexdigest()
    saved = cache/f'{key}.npy'
    if saved.exists():
        return depth_array(np.load(saved))
    import torch
    from PIL import Image
    from unidepth.models import UniDepthV2, UniDepthV2old
    device = device if torch.cuda.is_available() else "cpu"
    snapshots = Path.home()/'.cache/huggingface/hub/models--lpiccinelli--unidepth-v2-vitl14/snapshots'
    from safetensors import safe_open
    complete = []
    for snapshot in sorted(snapshots.glob('*')):
        if not (snapshot/'config.json').is_file() or not (snapshot/'model.safetensors').is_file():
            continue
        try:
            with safe_open(snapshot/'model.safetensors', framework='pt') as weights:
                if not list(weights.keys()):
                    continue
        except Exception:
            # An interrupted download can leave a cache entry with an invalid header.
            continue
        complete.append(snapshot)
    import json
    complete.sort(key=lambda p: 'layer_scale' not in json.loads((p/'config.json').read_text())['model'])
    model_source = str(complete[0]) if complete else "lpiccinelli/unidepth-v2-vitl14"
    model_type = UniDepthV2
    if complete:
        import json
        config = json.loads((complete[0]/'config.json').read_text())
        if 'layer_scale' not in config['model']:
            model_type = UniDepthV2old
    model = model_type.from_pretrained(model_source).to(device).eval()
    rgb = torch.from_numpy(np.array(Image.open(image).convert("RGB"))).permute(2, 0, 1)
    with torch.inference_mode():
        prediction = model.infer(rgb.to(device))
    depth = prediction["depth"].squeeze().cpu().numpy()
    del model, prediction, rgb
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    temp = saved.with_suffix('.tmp')
    with temp.open('wb') as stream:
        np.save(stream, depth)
    temp.replace(saved)
    return depth_array(depth)


def camera_matrix(pose):
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_quat(pose[1]).as_matrix()
    transform[:3, 3] = pose[0]
    return transform


def workspace_from_depth(depth, mask, intrinsics, cam_pose):
    """Conservative convex workspace from the visible support surface, in scene meters."""
    depth = depth_array(depth)
    ys, xs = np.nonzero(np.asarray(mask, bool) & np.isfinite(depth) & (depth > 0))
    if len(xs) < 100:
        raise ValueError("Insufficient support-surface GT depth")
    stride = max(1, len(xs) // 30000)
    ys, xs = ys[::stride], xs[::stride]
    z = depth[ys, xs]
    K = np.asarray(intrinsics)
    points = np.stack([(xs - K[0, 2]) * z / K[0, 0], -(ys - K[1, 2]) * z / K[1, 1], -z], -1)
    T = camera_matrix(cam_pose)
    points = points @ T[:3, :3].T + T[:3, 3]
    # A tabletop is horizontal in the reconstructed scene's z-up coordinates.
    mid = np.median(points[:, 2])
    points = points[np.abs(points[:, 2] - mid) < 0.015]
    if len(points) < 100:
        raise ValueError("Support depth is not a consistent horizontal surface")
    return ConvexHull(points[:, :2]).equations


def make_pose_variants(scene, selected, local_extents, workspace, cfg, graph=None):
    """XY translation and world-z yaw; preserve assets, scale, height, robot and camera."""
    count, trials = cfg.get("n_scenes", 3), cfg.get("max_trials", 2000)
    if type(count) is not int or count < 1 or type(trials) is not int or trials < 1:
        raise ValueError("n_scenes / max_trials must be positive integers")
    lo, hi = cfg.get("translation_m", [0.03, 0.10])
    yaw_lo, yaw_hi = cfg.get("yaw_deg", [-30, 30])
    margin = float(cfg.get("clearance_m", 0.005))
    if not np.isfinite([lo, hi, yaw_lo, yaw_hi, margin]).all() or not 0 < lo <= hi or yaw_lo > yaw_hi or margin < 0:
        raise ValueError("Invalid pose augmentation bounds")
    if not selected or len(set(selected)) != len(selected) or set(selected) - set(scene["objects"]):
        raise ValueError("Invalid pose augmentation targets")
    graph = graph or {}
    for name in selected:
        obj = scene["objects"][name]
        support = obj.get("parent_object") or graph.get(name, {}).get("objBeneath")
        if (support not in (None, "floor") or obj.get("mount", {}).get("wall")
                or graph.get(name, {}).get("objOnTop")):
            raise ValueError(f"{name}: supported/stacked object needs grouped pose handling")
    T_cam = camera_matrix(scene["cam_pose"])
    transforms = {n: T_cam @ np.asarray(o["tf_from_cam"]) for n, o in scene["objects"].items()}
    extents = {n: np.asarray(local_extents[n], dtype=float) for n in transforms}
    if any(e.shape != (3,) or not np.isfinite(e).all() or (e <= 0).any() for e in extents.values()):
        raise ValueError("Invalid local asset extent")
    rng = np.random.default_rng(cfg.get("seed", 42))
    reference_poses = cfg.get("reference_poses")
    if reference_poses:
        if set(reference_poses) != set(selected):
            raise ValueError("Incomplete reference poses")
        jitter_lo, jitter_hi = cfg.get("reference_jitter_m", [0., .02])
        jitter_yaw = float(cfg.get("reference_yaw_jitter_deg", 5))
        if not np.isfinite([jitter_lo, jitter_hi, jitter_yaw]).all() or not 0 <= jitter_lo <= jitter_hi or jitter_yaw < 0:
            raise ValueError("Invalid reference pose jitter")
    results, reports = [], []
    for variant_index in range(count):
        # Joint rejection: an early sampled object cannot permanently block a later one.
        for trial in range(trials):
            proposed = {n: t.copy() for n, t in transforms.items()}
            changes = {}
            for name in selected:
                if reference_poses:
                    T = np.asarray(reference_poses[name], dtype=float).copy()
                    if T.shape != (4, 4) or not np.isfinite(T).all():
                        raise ValueError("Invalid reference pose transform")
                    proposed[name] = T
                    distance = 0. if variant_index == 0 and trial == 0 else rng.uniform(jitter_lo, jitter_hi)
                    direction = rng.uniform(0, 2 * np.pi)
                    yaw = 0. if variant_index == 0 and trial == 0 else float(rng.uniform(-jitter_yaw, jitter_yaw))
                else:
                    distance, direction = rng.uniform(lo, hi), rng.uniform(0, 2 * np.pi)
                    yaw = float(rng.uniform(yaw_lo, yaw_hi))
                    T = proposed[name]
                T[:2, 3] += distance * np.array([np.cos(direction), np.sin(direction)])
                T[:3, :3] = Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ T[:3, :3]
                relative_rotation = T[:3,:3] @ transforms[name][:3,:3].T
                changes[name] = {
                    "translation_m": float(np.linalg.norm(T[:3,3]-transforms[name][:3,3])),
                    "yaw_deg": float(np.degrees(np.arctan2(relative_rotation[1,0],relative_rotation[0,0]))),
                    "jitter_translation_m": float(distance), "jitter_yaw_deg": yaw}
            half = {n: np.abs(t[:3, :3]) @ extents[n] / 2 for n, t in proposed.items()}
            valid = True
            for name in selected:
                xy = proposed[name][:2, 3]
                corners = xy + np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]]) * (half[name][:2] + margin)
                if np.any(corners @ workspace[:, :2].T + workspace[:, 2] > 0):
                    valid = False
                    break
                for other in transforms:
                    if name == other:
                        continue
                    gap = np.abs(proposed[name][:3, 3] - proposed[other][:3, 3])
                    if np.all(gap < half[name] + half[other] + margin):
                        valid = False
                        break
                if not valid:
                    break
            if valid:
                break
        else:
            raise RuntimeError("No valid F3 pose within workspace/clearance bounds")
        result = deepcopy(scene)
        for name in selected:
            result["objects"][name]["tf_from_cam"] = (np.linalg.inv(T_cam) @ proposed[name]).tolist()
        results.append(result)
        reports.append({"objects": changes, "trials": trial + 1, "reference_conditioned": bool(reference_poses),
                        "validation": "conservative AABB + support hull"})
    return results, reports


def prepare_pose_variants(scene, selected, step, inputs_dir, source_pool, out, cfg):
    """GT establishes metric workspace; prediction is calibrated, never applied twice to the scene."""
    import json
    out = Path(out)
    depth_cfg = cfg.get("depth", {})
    if depth_cfg.get("same_view") is not True:
        raise ValueError("F3 depth.same_view: true is required for pixel correspondence")
    gt = depth_array(np.load(depth_cfg.get("gt_depth") or Path(inputs_dir) / "camera_depth.npy"))
    mask_path = depth_cfg.get("support_mask") or step.get("floor_mask")
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Support mask missing: {mask_path}")
    mask = cv2.resize(mask, gt.shape[::-1], interpolation=cv2.INTER_NEAREST) > 127
    mask = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    pred_path = depth_cfg.get("prediction")
    reference = cfg.get("reference")
    inference_rgb = reference["image"] if reference else step["input_rgb"]
    if reference:
        # Exclude changed objects from background correspondence used to fit depth scale.
        for path in reference["masks"].values():
            visible = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            visible = cv2.resize(visible, gt.shape[::-1], interpolation=cv2.INTER_NEAREST) > 127
            mask &= ~cv2.dilate(visible.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    pred = depth_array(np.load(pred_path)) if pred_path else infer_depth(inference_rgb, depth_cfg.get("device", "cuda"))
    pred = cv2.resize(pred, gt.shape[::-1], interpolation=cv2.INTER_LINEAR)
    calibrated, report = calibrate_depth(pred, gt, mask)
    if report["median_relative_error"] > depth_cfg.get("max_relative_error", 0.15):
        raise ValueError("Depth prediction does not agree with GT after scale calibration")
    np.save(out / "depth_calibrated.npy", calibrated.astype(np.float32))
    (out / "depth_calibration.json").write_text(json.dumps(report, indent=2))
    info = json.loads((Path(inputs_dir) / "camera_info.json").read_text())
    intr = info["intrinsics"]
    K = np.asarray(intr["matrix"], dtype=float)
    K[0] *= gt.shape[1] / intr["image_width"]
    K[1] *= gt.shape[0] / intr["image_height"]
    workspace = workspace_from_depth(gt, mask, K, scene["cam_pose"])
    rows = json.loads((Path(source_pool) / "sam3d_assets.json").read_text())
    sizes = {(r["category"], r["model"]): r["extent"] for r in rows}
    extents = {n: np.asarray(sizes[(o["category"], o["model"])]) * np.asarray(o["scale"])
               for n, o in scene["objects"].items()}
    graph = json.loads(Path(scene["scene_graph"]).read_text()) if scene.get("scene_graph") else {}
    variant_cfg = dict(cfg)
    if reference:
        target_poses = estimate_reference_poses(scene, selected, step, reference, gt, calibrated, K)
        from our_method.pipeline.depth_yaw_registration import register_reference_yaws
        target_poses, yaw_reports = register_reference_yaws(
            scene, selected, source_pool, reference, calibrated, K, target_poses, out,
            cfg.get('yaw_registration', {}))
        variant_cfg["reference_poses"] = target_poses
        variant_cfg['reference_yaw_jitter_deg'] = 0.
        (out / "reference_poses.json").write_text(json.dumps({
            "image": reference["image"], "method": "segmented depth displacement + calibrated depth yaw registration", "poses": target_poses,
            "note": "RGB-derived approximate poses, not GT object states"}, indent=2))
    return make_pose_variants(scene, selected, extents, workspace, variant_cfg, graph)


def estimate_reference_poses(scene, selected, step, reference, gt, calibrated, K):
    """Transfer observed surface displacement; original geometry supplies the center offset."""
    import json
    det = json.loads(Path(step["detected_categories"]).read_text())
    T_cam = camera_matrix(scene["cam_pose"])

    def center(path, depth):
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(path)
        mask = cv2.resize(mask, depth.shape[::-1], interpolation=cv2.INTER_NEAREST) > 127
        mask = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        y, x = np.nonzero(mask & np.isfinite(depth) & (depth > 0))
        if len(y) < 25:
            raise ValueError(f"Too few reference object depth pixels: {path}")
        z = depth[y, x]
        points = np.stack([(x-K[0, 2])*z/K[0, 0], -(y-K[1, 2])*z/K[1, 1], -z], -1)
        return np.median(points @ T_cam[:3, :3].T + T_cam[:3, 3], axis=0)

    result = {}
    for name in selected:
        source_center = center(Path(det["segmentation_dir"]) / f"{name}_nonprojected_mask.png", gt)
        target_center = center(reference["masks"][name], calibrated)
        T = T_cam @ np.asarray(scene["objects"][name]["tf_from_cam"])
        T[:2, 3] += (target_center - source_center)[:2]
        result[name] = T.tolist()
    return result
