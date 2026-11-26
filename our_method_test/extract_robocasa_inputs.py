#!/usr/bin/env python3
"""RoboCasa 입력(Cure/our/robocasa)을 파이프라인 입력 폴더 포맷(inputs_libero_twin_scene 과 같은)으로 바꾼다.

원본: <src>/inputs/<Task>/{image.png, task.json}  (로봇 숨김, robot0_agentview_left, 1280x720)
      <src>/<task.json ground_truth.source_dir>/robot0_agentview_left_depth.npy  (metric depth, GT)
출력: inputs_robocasa/<Task>/
    camera_rgb.png     image.png 그대로
    camera_depth.npy   metric depth (m), (H, W, 1) float32
    camera_depth.png   depth 정규화 시각화
    camera_info.json   카메라 pose (opengl, xyzw) + intrinsics + task_description

task.json 의 extrinsic_camera_to_world 는 opencv 축(x 오른쪽, y 아래, z 전방)이다 (3번째 열이 아래를 향함).
camera_info 는 opengl 축(-z 전방, +y 위)을 쓰므로 y, z 축을 뒤집어 quat 로 바꾼다.
로봇 pose 는 없다 (로봇을 숨기고 렌더했고 PandaOmron 은 모바일 베이스) -> place_robot_from_extrinsic 은 돌리지 않는다.
"""
import argparse
import json
import os
import shutil

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

SRC = "/home/yeocy/robotics/ICRA_2027/Cure/our/robocasa"


def convert(src, task, out_root):
    tdir = os.path.join(src, "inputs", task)
    meta = json.load(open(os.path.join(tdir, "task.json")))
    cap = meta["capture"]
    gt_dir = os.path.join(src, meta["ground_truth"]["source_dir"])
    cam = cap["camera"]
    out = os.path.join(out_root, task)
    os.makedirs(out, exist_ok=True)

    shutil.copy(os.path.join(tdir, "image.png"), os.path.join(out, "camera_rgb.png"))
    depth = np.load(os.path.join(gt_dir, f"{cam}_depth.npy")).astype(np.float32)
    assert depth.shape == (cap["height"], cap["width"]), depth.shape
    np.save(os.path.join(out, "camera_depth.npy"), depth[..., None])
    lo, hi = float(depth.min()), float(depth.max())
    cv2.imwrite(os.path.join(out, "camera_depth.png"), ((depth - lo) / (hi - lo + 1e-8) * 255).astype(np.uint8))

    E = np.array(cap["extrinsic_camera_to_world"], dtype=np.float64)
    K = np.array(cap["intrinsic_original_pixels"], dtype=np.float64)
    info = {
        "source": "robocasa",
        "task_name": task,
        "env_name": meta["env_name"],
        "layout_id": meta["layout_id"],
        "style_id": meta["style_id"],
        "robot_removed": cap["robot_hidden"],
        "task_description": meta["instruction"],
        "camera": {
            "position": E[:3, 3].tolist(),
            "orientation": Rotation.from_matrix(E[:3, :3] @ np.diag([1.0, -1.0, -1.0])).as_quat().tolist(),
            "orientation_format": "xyzw",
            "convention": "opengl (-z forward, +y up)",
            "name": cam,
        },
        "intrinsics": {
            "image_width": cap["width"], "image_height": cap["height"],
            "fx": K[0, 0], "fy": K[1, 1], "cx": K[0, 2], "cy": K[1, 2],
            "matrix": K.tolist(),
        },
        "depth": {"unit": "meter", "min": lo, "max": hi, "mean": float(depth.mean()), "shape": list(depth.shape) + [1]},
    }
    json.dump(info, open(os.path.join(out, "camera_info.json"), "w"), indent=2)
    print(f"[{task}] {meta['instruction']}\n    -> {out}  depth {lo:.3f}~{hi:.3f} m")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "inputs_robocasa"))
    ap.add_argument("tasks", nargs="*")
    a = ap.parse_args()
    tasks = a.tasks or [t["task"] for t in json.load(open(os.path.join(a.src, "inputs", "manifest.json")))["tasks"]]
    for t in tasks:
        convert(a.src, t, a.out)
