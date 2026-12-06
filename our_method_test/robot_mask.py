"""입력 사진에 찍힌 로봇의 마스크를 관절값과 카메라 보정으로 계산한다 (검출기에 의존하지 않는다).

로봇 URDF 를 SAPIEN 에 올려 기록된 관절값으로 세우고, 입력 카메라에서 렌더한 실루엣이 마스크다.
입력 폴더에 robot_pose.json (joints, source_joint_names) 과 camera_info.json (world_frame 이 로봇 베이스) 이
있어야 한다. 없으면 None 을 돌려주고, 호출한 쪽은 검출 기반 판정으로 넘어간다.

    python robot_mask.py --inputs INPUT_DIR --out robot_mask.png [--overlay overlay.png]
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

DEFAULT_URDF = "/home/yeocy/robotics/ICRA_2027/Cure/our/assets/fr3_real.urdf"
DILATE_FRACTION = 0.014     # 화면 폭 대비 넓히는 반경 (케이블, 그림자 가장자리, 보정 오차 여유)


def render_robot_mask(inputs_dir: Path, urdf: str | None = None, dilate_fraction: float = DILATE_FRACTION):
    """Returns (mask (H, W) bool at the input image size, info dict) or (None, reason)."""
    inputs_dir = Path(inputs_dir)
    pose_path, camera_path = inputs_dir / "robot_pose.json", inputs_dir / "camera_info.json"
    urdf = urdf or os.environ.get("ROBOT_URDF", DEFAULT_URDF)
    if not pose_path.is_file() or not camera_path.is_file():
        return None, "robot_pose.json or camera_info.json is missing"
    if not Path(urdf).is_file():
        return None, f"robot URDF not found: {urdf}"
    camera_info = json.loads(camera_path.read_text())
    if "world_frame" not in camera_info.get("camera", {}):
        return None, "camera_info has no world_frame (camera is not calibrated to the robot base)"
    pose = json.loads(pose_path.read_text())
    values = dict(zip(pose.get("source_joint_names", []), pose.get("joints", {}).values()))
    if not values:
        return None, "robot_pose.json has no joint values"

    import sapien

    scene = sapien.Scene()
    loader = scene.create_urdf_loader()
    loader.fix_root_link = True
    robot = loader.load(urdf)
    base = pose.get("robot0_base") or pose.get("robot0_link0") or {}
    quat = base.get("orientation", [0, 0, 0, 1])
    robot.set_root_pose(sapien.Pose(p=base.get("position", [0, 0, 0]), q=[quat[3], *quat[:3]]))
    joints = robot.get_active_joints()
    missing = [joint.get_name() for joint in joints if joint.get_name() not in values]
    robot.set_qpos(np.array([values.get(joint.get_name(), 0.0) for joint in joints], dtype=np.float32))

    intrinsics, camera = camera_info["intrinsics"], camera_info["camera"]
    width, height = int(intrinsics["image_width"]), int(intrinsics["image_height"])
    sensor = scene.add_camera("input", width, height, 2 * math.atan(height / (2 * intrinsics["fy"])), 0.01, 20)
    sensor.set_focal_lengths(float(intrinsics["fx"]), float(intrinsics["fy"]))
    sensor.set_principal_point(float(intrinsics["cx"]), float(intrinsics["cy"]))
    # 입력은 OpenGL 축(-z 앞, +y 위), SAPIEN 카메라는 +x 앞, +y 왼쪽, +z 위
    basis = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], dtype=float)
    q = (Rotation.from_quat(camera["orientation"]) * Rotation.from_matrix(basis)).as_quat()
    sensor.entity.set_pose(sapien.Pose(p=camera["position"], q=[q[3], *q[:3]]))
    scene.update_render()
    sensor.take_picture()
    silhouette = sensor.get_picture("Segmentation")[..., 1] > 0
    radius = max(1, int(round(width * dilate_fraction)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    mask = cv2.dilate(silhouette.astype(np.uint8), kernel) > 0
    return mask, {"urdf": urdf, "silhouette_fraction": float(silhouette.mean()), "mask_fraction": float(mask.mean()),
                  "dilate_px": radius, "joints_without_value": missing}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--overlay", type=Path)
    args = parser.parse_args()
    mask, info = render_robot_mask(args.inputs)
    if mask is None:
        raise SystemExit(f"[robot-mask] {info}")
    cv2.imwrite(str(args.out), mask.astype(np.uint8) * 255)
    if args.overlay:
        image = cv2.imread(str(args.inputs / "camera_rgb.png"))
        image[mask] = (0.45 * image[mask] + 0.55 * np.array([40, 40, 230])).astype(np.uint8)
        cv2.imwrite(str(args.overlay), image)
    print(json.dumps(info))
