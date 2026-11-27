"""Convert ACDC Step 1 RGB-D and masks to the SAPIEN scene input format."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import yaml


def convert(step1_path: Path, input_dir: Path, output_dir: Path,
            discard_objs: set[str] | None = None) -> Path:
    step1_path = Path(step1_path).expanduser().resolve()
    input_dir = Path(input_dir).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    step1 = json.loads(step1_path.read_text())
    categories = json.loads(Path(step1["detected_categories"]).read_text())
    names = [name for name in categories["names"] if name not in (discard_objs or set())]
    recaptioned = dict(zip(categories["names"], categories.get("phrases_recaptioned", [])))
    if not names:
        raise ValueError("No objects remain after filtering Step 1 detections")
    image = np.asarray(Image.open(step1["input_rgb"]).convert("RGB"))
    height, width = image.shape[:2]
    depth_encoded = np.asarray(Image.open(step1["input_depth"])).astype(np.float64)
    limits = step1["depth_limits"]
    depth = (depth_encoded / 65536.0) * (limits[1] - limits[0]) + limits[0]
    if depth.shape != (height, width):
        raise ValueError("Step 1 RGB and depth resolutions differ")
    K = np.asarray(step1["K"], dtype=float)

    # Step 1 gives the world-up direction and a floor origin in OpenCV camera axes.
    up = np.asarray(step1["z_direction"], dtype=float)
    up /= np.linalg.norm(up)
    camera_to_world, _ = Rotation.align_vectors([[0, 0, 1]], [up])
    origin_camera = np.asarray(step1["origin_pos"], dtype=float)
    camera_position = -camera_to_world.apply(origin_camera)
    opencv_to_opengl = Rotation.from_matrix(np.diag([1.0, -1.0, -1.0]))
    camera_orientation = (camera_to_world * opencv_to_opengl).as_quat()

    input_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(input_dir / "camera_rgb.png")
    np.save(input_dir / "camera_depth.npy", depth.astype(np.float32)[..., None])
    camera = {
        "source": "acdc_step_1", "camera": {
            "position": camera_position.tolist(), "orientation": camera_orientation.tolist(),
            "orientation_format": "xyzw", "convention": "opengl (-z forward, +y up)", "name": "agentview"},
        "intrinsics": {"image_width": width, "image_height": height,
                       "fx": float(K[0, 0]), "fy": float(K[1, 1]),
                       "cx": float(K[0, 2]), "cy": float(K[1, 2]),
                       "matrix": K.tolist()},
    }
    (input_dir / "camera_info.json").write_text(json.dumps(camera, indent=2))

    masks_dir = output_dir / "step_1_output" / "segmented_objects"
    sam3d_dir = output_dir / "sam3d"
    sam_masks = sam3d_dir / "sam3" / "scene"
    masks_dir.mkdir(parents=True, exist_ok=True)
    sam_masks.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(sam3d_dir / "scene.png")
    objects = {}
    assets = []
    for name in names:
        mask_path = Path(categories["segmentation_dir"]) / f"{name}_nonprojected_mask.png"
        mask = np.asarray(Image.open(mask_path).convert("L")) > 0
        if mask.shape != depth.shape:
            raise ValueError(f"Mask resolution differs for {name}")
        valid = mask & np.isfinite(depth) & (depth > 0)
        ys, xs = np.nonzero(valid)
        if len(xs) < 100:
            raise ValueError(f"Too few valid RGB-D pixels for {name}")
        z = depth[ys, xs]
        points_camera = np.column_stack(((xs - K[0, 2]) * z / K[0, 0],
                                         (ys - K[1, 2]) * z / K[1, 1], z))
        center_camera = np.median(points_camera, axis=0)
        center_world = camera_to_world.apply(center_camera - origin_camera)
        objects[name] = {"position": center_world.tolist(), "orientation": [0, 0, 0, 1],
                         "orientation_format": "xyzw"}
        shutil.copy2(mask_path, masks_dir / mask_path.name)
        np.save(sam_masks / f"{name}.npy", mask[None])
        model = "".join(ch for ch in name if ch.isalnum())
        category = re.sub(r"[^a-z0-9]+", "_", str(recaptioned.get(name) or name).lower()).strip("_")
        assets.append({"instance": f"{name}_0", "detection": name,
                       "category": category, "model": model, "mass": 0.3})
    (input_dir / "scene_info.json").write_text(json.dumps({
        "task_description": "ACDC Step 1 scene", "objects": objects}, indent=2))

    filter_dir = output_dir / "step_1_5_output"
    filter_dir.mkdir(parents=True, exist_ok=True)
    (filter_dir / "object_filter.json").write_text(json.dumps({
        "names": names, "keep": names, "discard": [],
        "existing_pool": str(output_dir / "sam3d_pool")}, indent=2))
    spec = {"pool": str(output_dir / "sam3d_pool"), "inputs": str(input_dir),
            "sam3d_dir": str(sam3d_dir), "image_stem": "scene", "title": "ACDC Step 1 scene",
            "elevation": 40.0, "sam3d": {"image": str(sam3d_dir / "scene.png"),
                                      "from_masks": True, "gpus": "auto"}, "assets": assets}
    spec_path = sam3d_dir / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(spec, sort_keys=False))
    return spec_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step1", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--discard", default="", help="Comma-separated Step 1 object names to omit")
    args = parser.parse_args()
    print(convert(args.step1, args.input, args.output,
                  {name for name in args.discard.split(",") if name}))
