"""Convert ACDC Step 1 RGB-D and masks to the SAPIEN scene input format."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import yaml

try:
    from . import fragment_merge, robot_mask
except ImportError:
    import fragment_merge
    import robot_mask


# 입력 사진에 찍힌 로봇은 시뮬레이터가 자체 로봇을 놓으므로 에셋으로 만들지 않는다.
ROBOT_PATTERN = re.compile(r"robot|gripper|manipulator|end[\s_-]?effector")


def is_robot(name: str, phrase: str | None) -> bool:
    """재분류 캡션이 있으면 그것으로, 없으면 검출 이름으로 로봇 여부를 판단한다."""
    return bool(ROBOT_PATTERN.search(str(phrase or name).lower()))


def _copy_mask(mask_path: Path, masks_dir: Path) -> None:
    """Step 1 마스크를 결과 폴더에 둔다. 결과 폴더가 Step 1 과 같은 태스크 폴더면 이미 그 자리에 있다."""
    target = masks_dir / mask_path.name
    if target.resolve() != mask_path.resolve():
        shutil.copy2(mask_path, target)


# 가장 작은 실제 물체(미니어처 의자, 5 cm 블록)는 보이는 면적이 21 cm2 이상, 부속 조각은 2 cm2 이하였다.
MIN_VISIBLE_AREA_CM2 = 5.0


def geometric_checks(inputs_dir: Path, categories: dict, names: list[str],
                     base_radius: float = 0.2, min_points: int = 60) -> tuple[list[str], list[str]]:
    """실측 입력(camera_info 의 world_frame 이 로봇 베이스)에서 깊이로 판정한다.

    Returns (로봇 베이스 축에서 base_radius 안에 닿는 검출, 유효 깊이 점이 min_points 미만인 검출).
    캡션이 틀려도 (microscope, coffee machine ...) 로봇 팔/베이스/마운트는 베이스 축에 붙어 있다.
    """
    info_path, depth_path = inputs_dir / "camera_info.json", inputs_dir / "camera_depth.npy"
    if not info_path.is_file() or not depth_path.is_file():
        return [], []
    info = json.loads(info_path.read_text())
    cam = info.get("camera", {})
    depth = np.load(depth_path)
    depth = depth[..., 0] if depth.ndim == 3 else depth
    K = np.asarray(info["intrinsics"]["matrix"], dtype=float)
    has_base = "world_frame" in cam
    if not has_base:
        cam = {"orientation": [0, 0, 0, 1], "position": [0, 0, 0]}
    rot = Rotation.from_quat(cam["orientation"]).as_matrix() @ np.diag([1.0, -1.0, -1.0])   # OpenGL -> OpenCV
    pos = np.asarray(cam["position"], dtype=float)
    kernel = np.ones((3, 3), np.uint8)
    near_base, too_small = [], []
    for name in names:
        mask = cv2.imread(str(Path(categories["segmentation_dir"]) / f"{name}_nonprojected_mask.png"),
                          cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        mask = (cv2.resize(mask, depth.shape[::-1], interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8)
        valid = mask.astype(bool) & np.isfinite(depth) & (depth > 0)
        # 보이는 면적이 MIN_VISIBLE_AREA_CM2 보다 작은 검출은 다른 물체의 부속(손잡이 받침 등)이다. 물체로 만들지 않는다.
        if valid.any() and mask.sum() * np.median(depth[valid]) ** 2 / (K[0, 0] * K[1, 1]) * 1e4 < MIN_VISIBLE_AREA_CM2:
            too_small.append(name)
            continue
        inner = cv2.erode(mask, kernel, iterations=2).astype(bool) & np.isfinite(depth) & (depth > 0)
        ys, xs = np.nonzero(inner)
        if len(xs) < min_points:
            too_small.append(name)
            continue
        if not has_base:
            continue
        z = depth[ys, xs]
        points = np.column_stack(((xs - K[0, 2]) * z / K[0, 0], (ys - K[1, 2]) * z / K[1, 1], z)) @ rot.T + pos
        if np.percentile(np.hypot(points[:, 0], points[:, 1]), 2) < base_radius:
            near_base.append(name)
    return near_base, too_small


# 작업 공간(받침면) 전체나 화면의 큰 비율을 차지하는 검출은 물체가 아니다. 물체로 넣으면 다른 물체를 덮고
# 충돌 상자가 겹쳐 물리 안착에서 물체들이 튕겨 나간다.
MAX_AREA_FRACTION = 0.20      # 마스크가 화면에서 차지하는 비율
MAX_FOOTPRINT_M = 0.60        # 받침면 위에서 본 가장 긴 변 (m)
MAX_CONTAINED = 3             # 다른 검출을 이만큼 이상 품으면 여러 물체를 묶은 검출이다
SURFACE_AREA_FRACTION = 0.03  # 받침면 조각 판정: 이 비율 이상이면서 높이가 없는 검출
SURFACE_HEIGHT_M = 0.01
ROBOT_MASK_NAME = "robot_fk"   # 관절값으로 투영한 로봇 마스크를 담는 가상의 검출 이름 (배경에서 지운다)
ROBOT_HALO_FRACTION = 0.06   # 로봇 실루엣을 화면 폭의 이 비율만큼 넓힌 띠
ROBOT_HALO_OVERLAP = 0.70    # 검출의 이 비율 이상이 그 띠 안에 있어야 로봇에 붙은 것으로 보고 배경에서 지운다
ROBOT_OVERLAP = 0.50          # 검출 마스크의 이 비율 이상이 로봇 실루엣 안이면 로봇이다
DUPLICATE_COVERAGE = 0.60     # 마스크의 이 비율 이상이 다른 검출에 덮이면 중복 검출이다


# 받침면(테이블) 범위 밖에 서 있는 검출은 물체가 아니라 배경 구조물이다 (뒤쪽 벽면, 레일 등).
# 17개 씬의 검출 119개에서 범위 밖은 벽면 검출 1개(+3.4 cm)뿐이고, 가장 가장자리의 실제 물체는 -0.3 cm 였다.
OFF_SUPPORT_MARGIN_M = 0.02


def off_support_checks(masks: dict[str, np.ndarray], table_camera: np.ndarray | None, depth: np.ndarray, K: np.ndarray,
                       camera_to_world: Rotation, origin_camera: np.ndarray) -> dict[str, str]:
    """받침면 점들의 볼록 껍질 밖에 아래쪽이 놓인 검출을 찾는다. Returns {이름: 제외 사유}."""
    if table_camera is None:
        return {}
    from shapely.geometry import MultiPoint, Point
    table = camera_to_world.apply(table_camera[:: max(1, len(table_camera) // 30000)] - origin_camera)
    table = table[np.abs(table[:, 2]) < 0.03]
    if len(table) < 100:
        return {}
    hull = MultiPoint(table[:, :2]).convex_hull
    reasons = {}
    for name, mask in masks.items():
        ys, xs = np.nonzero(mask & np.isfinite(depth) & (depth > 0))
        if len(xs) < 50:
            continue
        z = depth[ys, xs]
        world = camera_to_world.apply(np.column_stack(((xs - K[0, 2]) * z / K[0, 0], (ys - K[1, 2]) * z / K[1, 1], z)) - origin_camera)
        base = Point(np.median(world[world[:, 2] <= np.percentile(world[:, 2], 30)][:, :2], axis=0))   # 물체 아래쪽의 중심
        outside = 0.0 if hull.contains(base) else hull.exterior.distance(base)
        if outside > OFF_SUPPORT_MARGIN_M:
            reasons[name] = f"stands {outside * 100:.1f} cm outside the support surface"
    return reasons


def behind_robot_checks(masks: dict[str, np.ndarray], inputs_dir: Path, depth: np.ndarray, K: np.ndarray) -> dict[str, str]:
    """카메라-로봇 자세(extrinsic)가 있으면, 로봇 베이스보다 뒤에 서 있는 검출을 찾는다. Returns {이름: 제외 사유}.

    작업 공간은 로봇 앞쪽이다. 17개 씬의 검출 111개에서 실제 물체는 모두 베이스 앞 0.24 ~ 0.85 m 에 있었고,
    뒤쪽 벽면 검출 하나만 베이스 뒤 0.35 m 에 있었다. 받침면 테두리 기준(off_support_checks)보다 여유가 훨씬 크다.
    """
    info_path = Path(inputs_dir) / "camera_info.json"
    cam = json.loads(info_path.read_text()).get("camera", {}) if info_path.is_file() else {}
    if "world_frame" not in cam:
        return {}
    rot = Rotation.from_quat(cam["orientation"]).as_matrix() @ np.diag([1.0, -1.0, -1.0])   # OpenCV 카메라 -> 로봇 베이스
    pos = np.asarray(cam["position"], dtype=float)
    reasons = {}
    for name, mask in masks.items():
        ys, xs = np.nonzero(mask & np.isfinite(depth) & (depth > 0))
        if len(xs) < 50:
            continue
        z = depth[ys, xs]
        points = np.column_stack(((xs - K[0, 2]) * z / K[0, 0], (ys - K[1, 2]) * z / K[1, 1], z)) @ rot.T + pos
        forward = float(np.median(points[points[:, 2] <= np.percentile(points[:, 2], 30)][:, 0]))   # 물체 아래쪽의 로봇 앞쪽 거리
        if forward < 0:
            reasons[name] = f"stands {-forward * 100:.0f} cm behind the robot base"
    return reasons


def workspace_checks(masks: dict[str, np.ndarray], depth: np.ndarray, K: np.ndarray,
                     camera_to_world: Rotation, origin_camera: np.ndarray) -> dict[str, str]:
    """작업 공간이거나 지나치게 큰 검출을 찾는다. Returns {이름: 제외 사유}.

    기준 (하나라도 해당하면 제외):
      - 화면의 MAX_AREA_FRACTION 이상을 덮는다
      - 받침면 위 가로 길이가 MAX_FOOTPRINT_M 을 넘는다 (깊이로 잰 실제 크기)
      - 다른 검출을 MAX_CONTAINED 개 이상 품는다
      - 화면의 SURFACE_AREA_FRACTION 이상인데 받침면에서 솟은 높이가 없다 (받침면 조각)
    """
    stats = {}
    for name, mask in masks.items():
        valid = mask & np.isfinite(depth) & (depth > 0)
        ys, xs = np.nonzero(valid)
        footprint, height = 0.0, 0.0
        if len(xs) >= 50:
            z = depth[ys, xs]
            camera_points = np.column_stack(((xs - K[0, 2]) * z / K[0, 0], (ys - K[1, 2]) * z / K[1, 1], z))
            world = camera_to_world.apply(camera_points - origin_camera)
            low, high = np.percentile(world[:, :2], [2, 98], axis=0)
            footprint = float((high - low).max())
            height = float(np.percentile(world[:, 2], 95))
        stats[name] = (float(mask.mean()), footprint, height, int(mask.sum()))
    reasons = {}
    for name, (area, footprint, height, pixels) in stats.items():
        contained = [other for other, other_mask in masks.items()
                     if other != name and 0 < stats[other][3] < pixels
                     and (other_mask & masks[name]).sum() / stats[other][3] > 0.6]
        if area >= MAX_AREA_FRACTION:
            reasons[name] = f"covers {area * 100:.0f}% of the image"
        elif footprint > MAX_FOOTPRINT_M:
            reasons[name] = f"footprint {footprint:.2f} m exceeds {MAX_FOOTPRINT_M} m"
        elif len(contained) >= MAX_CONTAINED:
            reasons[name] = f"contains {len(contained)} other detections"
        elif area >= SURFACE_AREA_FRACTION and height < SURFACE_HEIGHT_M:
            reasons[name] = f"flat patch of the support surface ({area * 100:.0f}% of the image, height {height * 100:.1f} cm)"
    return reasons


# 바닥 평면(z = 0)을 정하는 방법.
#   step1     : Step 1 의 평면 그대로 (점 3개로 10번 맞춘 평면, 원점은 점 하나). 깊이가 깔끔할 때만 정확하다.
#   table_fit : 받침면(테이블) 깊이 점 전체에 평면을 다시 맞춘다. 배경은 같은 깊이로 만들어지므로 바닥이 배경과 일치한다.
#   robot     : 방향은 카메라-로봇 자세(extrinsic)의 로봇 z 축, 높이는 받침면 점의 중앙값.
FLOOR_MODE = os.environ.get("SAPIEN_FLOOR", "table_fit")
FLOOR_FIT_INLIER_M = 0.01


def table_points(step1: dict, categories: dict, depth: np.ndarray, K: np.ndarray):
    """받침면 마스크에서 물체/로봇 검출을 뺀 깊이 점 (OpenCV 카메라 축)."""
    floor = cv2.imread(str(step1.get("floor_mask", "")), cv2.IMREAD_GRAYSCALE)
    if floor is None:
        return None
    floor = cv2.resize(floor, depth.shape[::-1], interpolation=cv2.INTER_NEAREST) > 127
    for name in categories["names"]:
        mask = cv2.imread(str(Path(categories["segmentation_dir"]) / f"{name}_nonprojected_mask.png"), cv2.IMREAD_GRAYSCALE)
        if mask is not None and mask.shape == depth.shape:
            floor &= ~(cv2.dilate(mask, np.ones((15, 15), np.uint8)) > 127)
    floor = cv2.erode(floor.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & np.isfinite(depth) & (depth > 0)
    ys, xs = np.nonzero(floor)
    if len(xs) < 1000:
        return None
    z = depth[ys, xs]
    return np.column_stack(((xs - K[0, 2]) * z / K[0, 0], (ys - K[1, 2]) * z / K[1, 1], z))


def refined_floor(mode: str, inputs_dir: Path, step1: dict, categories: dict, depth: np.ndarray, K: np.ndarray,
                  up_hint: np.ndarray):
    """Returns (OpenCV 카메라 축에서의 위쪽 방향, 그 방향으로 잰 받침면 높이, 정보) 또는 None (Step 1 평면을 쓴다)."""
    if mode not in ("table_fit", "robot"):
        return None
    points = table_points(step1, categories, depth, K)
    if points is None:
        return None
    if mode == "robot":
        info_path = inputs_dir / "camera_info.json"
        cam = json.loads(info_path.read_text()).get("camera", {}) if info_path.is_file() else {}
        if "world_frame" not in cam:
            return None
        # camera_info 의 자세는 OpenGL 축의 camera -> robot. 로봇 z 축을 OpenCV 카메라 축으로 옮긴다.
        up = np.diag([1.0, -1.0, -1.0]) @ Rotation.from_quat(cam["orientation"]).as_matrix().T @ np.array([0.0, 0.0, 1.0])
        return up, float(np.median(points @ up)), {"points": int(len(points))}
    # 받침면 점 전체에 최소제곱 평면을 맞추고, 평면에서 먼 점(남은 물체, 깊이 튐)을 빼 가며 반복한다.
    sample = points[:: max(1, len(points) // 200000)]
    keep = np.abs(sample @ up_hint - np.median(sample @ up_hint)) < 0.05
    for _ in range(6):
        center = sample[keep].mean(0)
        normal = np.linalg.svd(sample[keep] - center, full_matrices=False)[2][2]
        residual = (sample - center) @ normal
        keep = np.abs(residual) < max(FLOOR_FIT_INLIER_M, 2.0 * float(np.std(residual[keep])))
    if normal @ up_hint < 0:
        normal = -normal
    return normal, float(center @ normal), {"points": int(len(points)), "inlier_ratio": float(keep.mean()),
                                            "residual_std_m": float(np.std(residual[keep]))}


def convert(step1_path: Path, input_dir: Path, output_dir: Path,
            discard_objs: set[str] | None = None, keep_robot: bool = False,
            merge_fragments: bool = True) -> Path:
    step1_path = Path(step1_path).expanduser().resolve()
    input_dir = Path(input_dir).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    step1 = json.loads(step1_path.read_text())
    categories = json.loads(Path(step1["detected_categories"]).read_text())
    names = [name for name in categories["names"] if name not in (discard_objs or set())]
    recaptioned = dict(zip(categories["names"], categories.get("phrases_recaptioned", [])))
    # 로봇 검출은 물체에서 빼고, 마스크만 배경 인페인팅 영역(erase)으로 넘긴다.
    erase = [] if keep_robot else [name for name in names if is_robot(name, recaptioned.get(name))]
    robot_mask_info = None
    not_erased = {}     # 로봇 근처라 물체에서는 빼지만 배경에서 지우지는 않는 검출
    if not keep_robot:
        near_base, too_small = geometric_checks(step1_path.parent.parent / "inputs", categories, names)
        erase += [name for name in near_base if name not in erase]
        names = [name for name in names if name not in too_small]
        # 관절값으로 투영한 로봇 마스크 (robot_mask.py). 검출이 로봇 일부만 잡아도 로봇 전체를 지울 수 있다.
        fk_mask, robot_mask_info = robot_mask.render_robot_mask(step1_path.parent.parent / "inputs")
        if fk_mask is None:
            print(f"[robot-mask] 계산 생략: {robot_mask_info}")
        else:
            segmentation_dir = Path(categories["segmentation_dir"])
            reference = cv2.imread(str(segmentation_dir / f"{categories['names'][0]}_nonprojected_mask.png"),
                                   cv2.IMREAD_GRAYSCALE)
            fk_mask = cv2.resize(fk_mask.astype(np.uint8), reference.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
            cv2.imwrite(str(segmentation_dir / f"{ROBOT_MASK_NAME}_nonprojected_mask.png"), fk_mask.astype(np.uint8) * 255)
            for name in names:
                if name in erase:
                    continue
                mask = cv2.imread(str(segmentation_dir / f"{name}_nonprojected_mask.png"), cv2.IMREAD_GRAYSCALE) > 0
                inside = float((mask & fk_mask).sum() / max(int(mask.sum()), 1))
                if inside >= ROBOT_OVERLAP:
                    erase.append(name)
                    print(f"[robot-mask] {name}: {inside * 100:.0f}% inside the robot silhouette -> robot")
            # 로봇 베이스 근처라서 로봇으로 판정된 검출 중에는 뒤쪽 레일 홈처럼 로봇보다 훨씬 넓은 것이 있다.
            # 그런 검출을 통째로 지우면 배경의 멀쩡한 부분까지 뭉개진다. 로봇 실루엣 주변에 붙어 있는 것만 지우고
            # (베이스 불빛, 케이블, 받침), 나머지는 물체에서만 빼고 배경에는 그대로 둔다.
            radius = max(3, int(round(fk_mask.shape[1] * ROBOT_HALO_FRACTION)))
            halo = cv2.dilate(fk_mask.astype(np.uint8), cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))) > 0
            fringe = np.zeros_like(fk_mask)
            for name in list(erase):
                mask = cv2.imread(str(segmentation_dir / f"{name}_nonprojected_mask.png"), cv2.IMREAD_GRAYSCALE) > 0
                near = float((mask & halo).sum() / max(int(mask.sum()), 1))
                if near < ROBOT_HALO_OVERLAP:
                    erase.remove(name)
                    not_erased[name] = f"near the robot base but only {near * 100:.0f}% of it is next to the robot"
                    # 그 검출 중 로봇에 바로 붙은 부분(베이스 불빛 등)만 지울 영역에 더한다
                    fringe |= mask & halo
                    print(f"[robot-mask] {name}: {not_erased[name]} -> only the part next to the robot is erased")
            cv2.imwrite(str(segmentation_dir / f"{ROBOT_MASK_NAME}_nonprojected_mask.png"),
                        (fk_mask | fringe).astype(np.uint8) * 255)
            erase.append(ROBOT_MASK_NAME)
            print(f"[robot-mask] silhouette {robot_mask_info['mask_fraction'] * 100:.1f}% of the image")
    names = [name for name in names if name not in erase and name not in not_erased]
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
    origin_camera = np.asarray(step1["origin_pos"], dtype=float)
    # Step 1 의 평면 법선은 부호가 정해져 있지 않다. 카메라는 받침면 위에 있으므로, 받침면 원점에서 카메라(원점)를
    # 향하는 쪽이 위다. 뒤집힌 채로 쓰면 월드가 거꾸로 서서 물체 높이가 0 에 가깝게 측정된다 (실측 입력에서 발생).
    if float(up @ -origin_camera) < 0:
        up = -up
    floor_source = "step_1_plane"
    refined = refined_floor(FLOOR_MODE, step1_path.parent.parent / "inputs", step1, categories, depth, K, up)
    if refined is not None:
        new_up, floor_height, floor_fit = refined
        tilt = float(np.degrees(np.arccos(np.clip(new_up @ up, -1, 1))))
        shift = floor_height - float(new_up @ origin_camera)
        print(f"[floor] {FLOOR_MODE}: Step 1 평면에서 {tilt:.2f} deg, 원점 높이 {shift * 1000:+.1f} mm 이동 {floor_fit}")
        up = new_up
        origin_camera = origin_camera + up * shift
        floor_source = FLOOR_MODE
    camera_to_world, _ = Rotation.align_vectors([[0, 0, 1]], [up])
    camera_position = -camera_to_world.apply(origin_camera)

    # 작업 공간이거나 지나치게 큰 검출은 물체에서 뺀다 (배경에서는 지우지 않는다: 테이블은 배경에 남아야 한다)
    masks = {}
    for name in names:
        mask = cv2.imread(str(Path(categories["segmentation_dir"]) / f"{name}_nonprojected_mask.png"),
                          cv2.IMREAD_GRAYSCALE)
        if mask is not None and mask.shape == depth.shape:
            masks[name] = mask > 0
    discarded = workspace_checks(masks, depth, K, camera_to_world, origin_camera)
    discarded.update({name: reason for name, reason in behind_robot_checks(
        masks, step1_path.parent.parent / "inputs", depth, K).items() if name not in discarded})
    discarded.update({name: reason for name, reason in off_support_checks(
        masks, table_points(step1, categories, depth, K), depth, K, camera_to_world, origin_camera).items()
        if name not in discarded})
    for name, reason in discarded.items():
        print(f"[filter] discard {name}: {reason}")
    names = [name for name in names if name not in discarded]

    # 중복 검출: 마스크 대부분이 다른 검출에 덮인 것은 같은 물체를 다시 잡은 조각이다 (작은 것부터 뺀다)
    for name in sorted(names, key=lambda item: int(masks[item].sum())):
        others = np.zeros(depth.shape, bool)
        for other in names:
            if other != name and other not in discarded:
                others |= masks[other]
        covered = float((masks[name] & others).sum() / max(int(masks[name].sum()), 1))
        if covered >= DUPLICATE_COVERAGE:
            discarded[name] = f"duplicate: {covered * 100:.0f}% covered by other detections"
            print(f"[filter] discard {name}: {discarded[name]}")
    names = [name for name in names if name not in discarded]

    # 한 물체가 여러 검출로 쪼개진 것은 합집합 마스크 하나로 합친다 (fragment_merge.py)
    merged = {}
    if merge_fragments and len(names) > 1:
        # 판정 기록은 씬 폴더 한 곳에 둔다. Step 2 와 Step 3 이 따로 물으면 GPT 답이 달라 물체 목록이 어긋난다.
        groups = fragment_merge.find_groups({name: masks[name] for name in names}, recaptioned, image,
                                            step1_path.parent.parent / "step_1_5_output")
        for members in groups:
            merged_name = f"{members[0].rsplit('_', 1)[0]}_merged_{members[0].rsplit('_', 1)[1]}"
            union = np.zeros(depth.shape, bool)
            for member in members:
                union |= masks[member]
            cv2.imwrite(str(Path(categories["segmentation_dir"]) / f"{merged_name}_nonprojected_mask.png"),
                        union.astype(np.uint8) * 255)
            masks[merged_name] = union
            recaptioned[merged_name] = recaptioned.get(members[0])
            names = [merged_name if name == members[0] else name for name in names if name not in members[1:]]
            merged[merged_name] = members
            print(f"[filter] merge {members} -> {merged_name}")
    if not names:
        raise ValueError("No objects remain after filtering Step 1 detections")
    opencv_to_opengl = Rotation.from_matrix(np.diag([1.0, -1.0, -1.0]))
    camera_orientation = (camera_to_world * opencv_to_opengl).as_quat()

    input_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(input_dir / "camera_rgb.png")
    np.save(input_dir / "camera_depth.npy", depth.astype(np.float32)[..., None])
    camera = {
        "source": "acdc_step_1", "floor_source": floor_source, "camera": {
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
    for name in erase:
        mask_path = Path(categories["segmentation_dir"]) / f"{name}_nonprojected_mask.png"
        _copy_mask(mask_path, masks_dir)
    objects = {}
    assets = []
    # 씬에 쓰는 물체 이름은 GPT 가 크롭을 보고 다시 고른 이름(recaption)으로 짓는다. 검출기 이름은 후보 여러 개가
    # 이어 붙어 있어 (red_block_can_cup) 실제 물체와 다르다. 마스크/메시 파일은 계속 검출 이름으로 찾는다.
    display_names, counts = {}, {}
    for name in names:
        base = re.sub(r"[^a-z0-9]+", "_", str(recaptioned.get(name) or name.rsplit("_", 1)[0]).lower()).strip("_") or "object"
        display_names[name] = f"{base}_{counts.get(base, 0)}"
        counts[base] = counts.get(base, 0) + 1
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
        objects[display_names[name]] = {"position": center_world.tolist(), "orientation": [0, 0, 0, 1],
                                        "orientation_format": "xyzw", "detection": name}
        _copy_mask(mask_path, masks_dir)
        np.save(sam_masks / f"{name}.npy", mask[None])
        model = "".join(ch for ch in name if ch.isalnum())
        category = re.sub(r"[^a-z0-9]+", "_", str(recaptioned.get(name) or name).lower()).strip("_")
        assets.append({"instance": f"{name}_0", "detection": name, "name": display_names[name],
                       "category": category, "model": model, "mass": 0.3})
    (input_dir / "scene_info.json").write_text(json.dumps({
        "task_description": "ACDC Step 1 scene", "objects": objects}, indent=2))

    filter_dir = output_dir / "step_1_5_output"
    filter_dir.mkdir(parents=True, exist_ok=True)
    (filter_dir / "object_filter.json").write_text(json.dumps({
        "names": names, "keep": names, "discard": sorted(discarded), "discard_reasons": discarded,
        "erase": erase, "display_names": display_names, "merged": merged, "robot_mask": robot_mask_info,
        "near_robot_not_erased": not_erased,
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
    parser.add_argument("--no-merge-fragments", action="store_true",
                        help="Do not ask GPT whether touching detections are pieces of one object")
    parser.add_argument("--keep-robot", action="store_true",
                        help="Keep robot detections as scene objects instead of erasing them")
    args = parser.parse_args()
    print(convert(args.step1, args.input, args.output,
                  {name for name in args.discard.split(",") if name}, args.keep_robot,
                  not args.no_merge_fragments))
