"""Undistort the input RGB-D once, before Step 1, so every later stage can use a pinhole camera.

camera_info.json 의 intrinsics.D (plumb_bob) 가 0 이 아니면 입력 사진과 깊이를 같은 K 로 편다.
원본은 camera_rgb_distorted.png / camera_depth_distorted.npy 로 남긴다. SAPIEN_UNDISTORT=0 이면 하지 않는다.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np


def undistort_inputs(inputs_dir: Path) -> dict:
    inputs_dir = Path(inputs_dir)
    info_path = inputs_dir / "camera_info.json"
    info = json.loads(info_path.read_text())
    intrinsics = info.get("intrinsics", {})
    D = np.asarray(intrinsics.get("D", []), dtype=float)
    if os.environ.get("SAPIEN_UNDISTORT", "1") != "1" or D.size == 0 or not np.any(D):
        return {"applied": False}
    K = np.asarray(intrinsics["matrix"], dtype=float)
    width, height = int(intrinsics["image_width"]), int(intrinsics["image_height"])
    map_x, map_y = cv2.initUndistortRectifyMap(K, D, None, K, (width, height), cv2.CV_32FC1)
    grid_x, grid_y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    shift = np.hypot(map_x - grid_x, map_y - grid_y)

    # 사진은 실행할 때마다 원본에서 새로 복사되므로 매번 편다
    rgb_path = inputs_dir / "camera_rgb.png"
    rgb = cv2.imread(str(rgb_path), cv2.IMREAD_UNCHANGED)
    if rgb.shape[1] != width or rgb.shape[0] != height:
        raise ValueError(f"camera_rgb.png is {rgb.shape[1]}x{rgb.shape[0]}, intrinsics say {width}x{height}")
    cv2.imwrite(str(inputs_dir / "camera_rgb_distorted.png"), rgb)
    cv2.imwrite(str(rgb_path), cv2.remap(rgb, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))

    # 깊이는 채운 뒤에는 다시 복사되지 않으므로 한 번만 편다. 섞이지 않게 최근접 보간, 화면 밖은 빈 값(0).
    depth_backup = inputs_dir / "camera_depth_distorted.npy"
    if not depth_backup.is_file():
        depth_path = inputs_dir / "camera_depth.npy"
        depth = np.load(depth_path)
        np.save(depth_backup, depth)
        flat = cv2.remap(depth.reshape(height, width), map_x, map_y, cv2.INTER_NEAREST,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        np.save(depth_path, flat.reshape(depth.shape).astype(depth.dtype))

    intrinsics["D_original"] = D.tolist()
    intrinsics["D"] = [0.0] * D.size
    intrinsics["distortion_note"] = "undistorted by undistort_input.py with the same K; originals kept as *_distorted"
    info_path.write_text(json.dumps(info, indent=2))
    return {"applied": True, "max_shift_px": float(shift.max()), "mean_shift_px": float(shift.mean())}
