"""Derive object masks and an asset specification from LIBERO RGB-D input.

This path uses the supplied camera and scene poses. It avoids simulator-specific
object detection dependencies while keeping the existing SAM3D asset builder.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation
import yaml


def prepare(input_dir: Path, output_dir: Path) -> Path:
    input_dir, output_dir = input_dir.resolve(), output_dir.resolve()
    scene_info = json.loads((input_dir / "scene_info.json").read_text())
    camera_info = json.loads((input_dir / "camera_info.json").read_text())
    depth = np.load(input_dir / "camera_depth.npy").squeeze()
    height, width = depth.shape
    K = np.asarray(camera_info["intrinsics"]["matrix"])
    camera = camera_info["camera"]
    R = Rotation.from_quat(camera["orientation"]).as_matrix()
    yy, xx = np.indices(depth.shape)
    ray_z = (R[2, 0] * (xx - K[0, 2]) / K[0, 0]
             - R[2, 1] * (yy - K[1, 2]) / K[1, 1] - R[2, 2])
    with np.errstate(divide="ignore", invalid="ignore"):
        support_depth = -camera["position"][2] / ray_z
    foreground = ((support_depth > 0) & np.isfinite(support_depth) &
                  (depth > 0) & (depth < support_depth - 0.015)).astype(np.uint8)
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, stats, centers = cv2.connectedComponentsWithStats(foreground)
    components = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] > 400 and
                  stats[i, cv2.CC_STAT_TOP] > height * 0.1]
    names, projected = [], []
    for name, obj in scene_info["objects"].items():
        if name == "floor":
            continue
        p = R.T @ (np.asarray(obj["position"]) - np.asarray(camera["position"]))
        z = -p[2]
        if z <= 0:
            continue
        names.append(name)
        projected.append([K[0, 0] * p[0] / z + K[0, 2],
                          -K[1, 1] * p[1] / z + K[1, 2]])
    if len(components) < len(names):
        raise RuntimeError(f"Found only {len(components)} foreground components for {len(names)} objects")
    distance = np.linalg.norm(np.asarray(projected)[:, None, :] - centers[components][None, :, :], axis=2)
    rows, cols = linear_sum_assignment(distance)
    if np.max(distance[rows, cols]) > 120:
        raise RuntimeError("Foreground components do not align with projected object poses")

    segmentation = output_dir / "step_1_output" / "segmented_objects"
    segmentation.mkdir(parents=True, exist_ok=True)
    sam3d = output_dir / "sam3d"
    sam_masks = sam3d / "sam3" / "scene"
    sam_masks.mkdir(parents=True, exist_ok=True)
    source_rgb = input_dir / "camera_rgb_sam3d.png"
    if not source_rgb.exists():
        source_rgb = input_dir / "camera_rgb.png"
    image = cv2.imread(str(source_rgb))
    cv2.imwrite(str(sam3d / "scene.png"), image)
    spec_assets = []
    for i, j in zip(rows, cols):
        name, component = names[i], components[j]
        mask = (labels == component).astype(np.uint8)
        cv2.imwrite(str(segmentation / f"{name}_nonprojected_mask.png"), mask * 255)
        high_mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        np.save(sam_masks / f"{name}.npy", high_mask[None].astype(bool))
        category = name.removesuffix("_1_main")
        spec_assets.append({"instance": f"{name}_0", "detection": name,
                            "category": category, "model": name.replace("_", ""), "mass": 0.3})
    filter_dir = output_dir / "step_1_5_output"
    filter_dir.mkdir(parents=True, exist_ok=True)
    filter_info = {"names": names, "keep": names, "discard": [],
                   "existing_pool": str(output_dir / "sam3d_pool")}
    (filter_dir / "object_filter.json").write_text(json.dumps(filter_info, indent=2))
    spec = {"pool": str(output_dir / "sam3d_pool"), "inputs": str(input_dir),
            "sam3d_dir": str(sam3d), "image_stem": "scene",
            "title": scene_info.get("task_description", ""), "elevation": 40.0,
            "sam3d": {"image": str(sam3d / "scene.png"), "from_masks": True, "gpus": "auto"},
            "assets": spec_assets}
    spec_path = sam3d / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(spec, sort_keys=False))
    return spec_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(prepare(args.input, args.output))
