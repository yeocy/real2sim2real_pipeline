"""Write LIBERO camera metadata and BDDL augmentation targets to LIBERO.json."""
import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def saved_scene_ready(task_root):
    """Check that scene generation saved usable poses and every object asset."""
    import math
    root = Path(task_root)
    try:
        scene = json.loads((root / "step_3_output/scene_0/scene_0_info.json").read_text())
        pos, quat = scene["cam_pose"]
        if len(pos) != 3 or len(quat) != 4 or not all(math.isfinite(v) for v in pos + quat):
            return False
        if not scene["objects"]:
            return False
        filter_path = root / "step_1_5_output/object_filter.json"
        if filter_path.exists():
            decisions = json.loads(filter_path.read_text()).get("decisions", [])
            required = {r["name"] for r in decisions
                        if r.get("decision") == "keep" and r.get("rule") == "K1"}
            if not required.issubset(scene["objects"]):
                return False
        for obj in scene["objects"].values():
            tf = obj["tf_from_cam"]
            if len(tf) != 4 or any(len(row) != 4 for row in tf):
                return False
            if not all(math.isfinite(v) for row in tf for v in row):
                return False
            usd = root / "sam3d_pool/og_dataset/objects" / obj["category"] / obj["model"] / "usd"
            if not any(p.stat().st_size > 0 for p in usd.glob("*.usd")):
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def dataset_intrinsics(ci, size=256):
    source = ci["intrinsics"]
    sx, sy = size / source["image_width"], size / source["image_height"]
    return {"image_width": size, "image_height": size,
            "fx": source["fx"] * sx, "fy": source["fy"] * sy,
            "cx": source["cx"] * sx, "cy": source["cy"] * sy,
            "fovy_deg": source["fovy_deg"],
            "matrix": [[source["fx"] * sx, 0, source["cx"] * sx],
                       [0, source["fy"] * sy, source["cy"] * sy], [0, 0, 1]]}


def section(text, name):
    match = re.search(r"\(:" + re.escape(name) + r"\s+(.*?)\)", text, re.S)
    return match.group(1).split() if match else []


def targets_from_bddl(path):
    text = re.sub(r";[^\n]*", "", Path(path).read_text())
    categories = {}
    for name in ("objects", "fixtures"):
        tokens = section(text, name)
        pending = []
        i = 0
        while i < len(tokens):
            if tokens[i] == "-":
                category = tokens[i + 1]
                categories.update({n: category for n in pending})
                pending = []
                i += 2
            else:
                pending.append(tokens[i])
                i += 1
    targets = []
    for interest in section(text, "obj_of_interest"):
        candidates = [n for n in categories if interest == n or interest.startswith(n + "_")]
        if not candidates:
            raise ValueError(f"Cannot resolve BDDL target: {interest}")
        instance = max(candidates, key=len)
        if not any(t["instance"] == instance for t in targets):
            targets.append({"instance": instance, "category": categories[instance],
                            "bddl_target": interest})
    return targets


def write_libero_info(input_dir, out_dir=None):
    input_dir = Path(input_dir).resolve()
    ci_path = input_dir / "camera_info.json"
    if not ci_path.exists():
        return None
    ci = json.loads(ci_path.read_text())
    if ci.get("source") != "libero":
        return None
    import numpy as np
    from scipy.spatial.transform import Rotation

    # Delivery labels may be supplied in metadata; never open native task
    # definitions during image-based reconstruction or packaging.
    targets = ci.get("augmentation_targets")
    if targets is None:
        previous = input_dir / "LIBERO.json"
        targets = json.loads(previous.read_text()).get("augmentation_targets", []) if previous.exists() else []
    target_names = [t["instance"] if isinstance(t, dict) else t for t in targets]
    out = Path(out_dir).resolve() if out_dir else input_dir
    roots = [out, input_dir.parent, input_dir.parent.parent]
    scene_path = next((p / "step_3_output/scene_0/scene_0_info.json" for p in roots
                       if (p / "step_3_output/scene_0/scene_0_info.json").exists()), None)

    def transform(pos, quat):
        t = np.eye(4)
        t[:3, :3] = Rotation.from_quat(quat).as_matrix()
        t[:3, 3] = pos
        return t

    def pose(t):
        return {"position": t[:3, 3].round(9).tolist(),
                "quaternion_xyzw": Rotation.from_matrix(t[:3, :3]).as_quat().round(9).tolist()}

    intr = dataset_intrinsics(ci)
    metadata = {
        "task": {"suite": ci["task_suite"], "id": ci["task_id"], "name": ci["task_name"]},
        "coordinates": {"units": "meters", "world_up": "+Z", "camera_forward": "-Z",
                        "camera_up": "+Y", "pose_direction": "local_to_parent"},
        "camera": {"width": 256, "height": 256, "fov_y_deg": intr["fovy_deg"],
                   "K": intr["matrix"], "pose_in_world": None, "pose_in_robot_base": None},
        "robot_base": {"name": "panda_link0 (LIBERO robot0_link0)", "pose_in_world": None},
        "augmentation_targets": target_names,
    }
    if ci.get("wrist_camera"):
        wrist = ci["wrist_camera"]
        fov = float(wrist["fov_y_deg"])
        focal = float(128 / np.tan(np.deg2rad(fov) / 2))
        metadata["wrist_camera"] = {
            "name": wrist["name"], "width": 256, "height": 256,
            "fov_y_deg": fov, "fov_x_deg": fov,
            "K": [[focal, 0, 128], [0, focal, 128], [0, 0, 1]],
            "parent_body": wrist["parent_body"], "pose_in_parent": wrist["pose_in_parent"],
        }
        for key in ("libero_default_fov_y_deg", "fov_source"):
            if key in wrist:
                metadata["wrist_camera"][key] = wrist[key]
    t_libero_cam = transform(ci["camera"]["position"], ci["camera"]["orientation"])
    if scene_path:
        scene = json.loads(scene_path.read_text())
        t_scene_cam = transform(*scene["cam_pose"])
        metadata["camera"]["pose_in_world"] = pose(t_scene_cam)
    else:
        t_scene_cam = None
    rp_path = input_dir / "robot_pose.json"
    if rp_path.exists():
        rp = json.loads(rp_path.read_text())
        # This is the root used by place_robot_from_extrinsic.py (Franka panda_link0).
        base = rp["robot0_link0"]
        t_libero_base = transform(base["position"], base["orientation"])
        t_base_cam = np.linalg.inv(t_libero_base) @ t_libero_cam
        if t_scene_cam is not None:
            t_scene_base = t_scene_cam @ np.linalg.inv(t_libero_cam) @ t_libero_base
            metadata["robot_base"]["pose_in_world"] = pose(t_scene_base)
        metadata["camera"]["pose_in_robot_base"] = pose(t_base_cam)

    out = Path(out_dir).resolve() if out_dir else input_dir
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "LIBERO.json"
    text = json.dumps(metadata, indent=2)
    # Keep vector and matrix rows on one line for readable, compact JSON.
    text = re.sub(r"\[\s*([^\[\]{}]+?)\s*\]",
                  lambda m: "[" + " ".join(m.group(1).split()).strip() + "]", text)
    dest.write_text(text + "\n")
    (out / "LIBERO.txt").unlink(missing_ok=True)
    return dest


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input_dir", required=True)
    ap.add_argument("--out_dir")
    args = ap.parse_args()
    print(write_libero_info(args.input_dir, args.out_dir))
