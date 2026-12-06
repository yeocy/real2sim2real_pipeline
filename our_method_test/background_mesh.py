"""
background_mesh.py — 배경 3DGS를 SAPIEN 장면에 넣을 수 있게 텍스처 메시로 바꾼다.

시점마다 depth 격자 메시(픽셀 격자 -> 역투영, depth 불연속에서 삼각형을 끊는다)를 만들고 그 시점 이미지를 텍스처로 쓴다.
  input 시점 : background_rgb.png + D_bg. 깊이 경계에서 빠진 삼각형 뒤에는 동일한
               RGB 를 입힌 원거리 quad 를 둬 흰 배경이 점선처럼 드러나지 않게 한다.
  생성 시점  : 학습된 GS 의 렌더 RGB/depth 중, 그 시점에서 새로 채운 영역(views/<v>_hole.png) 만
좌표는 씬 월드(scene_info cam_pose 기준, z-up)로 옮겨 저장한다: T_scene_gs = T_scene_cam_gl @ diag(1,-1,-1,1).

출력 (<gs_dir>/mesh/): parts.npz (part 마다 verts/faces/uvs), tex_<view>.png
실행 (airlab_sapien env):
  python background_mesh.py --gs_dir <bg>/gs --scene_info <step_3_output/scene_0/sapien/scene_info.json>
"""
import os
import sys
import json
import argparse

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def grid_mesh(depth, valid, K, c2w, stride, max_ratio=1.04):
    """픽셀 격자 메시. 네 꼭짓점이 모두 valid 이고 depth 비(max/min) 가 max_ratio 이하인 칸만 삼각형 2개."""
    H, W = depth.shape
    ys, xs = np.arange(0, H, stride), np.arange(0, W, stride)
    gy, gx = np.meshgrid(ys, xs, indexing="ij")
    z = depth[gy, gx]
    ok = valid[gy, gx] & np.isfinite(z) & (z > 0)
    P = np.stack([(gx - K[0, 2]) * z / K[0, 0], (gy - K[1, 2]) * z / K[1, 1], z], -1)
    P = P @ c2w[:3, :3].T + c2w[:3, 3]
    idx = np.arange(gy.size).reshape(gy.shape)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    zz = np.stack([z[:-1, :-1], z[:-1, 1:], z[1:, :-1], z[1:, 1:]], -1)
    good = ok[:-1, :-1] & ok[:-1, 1:] & ok[1:, :-1] & ok[1:, 1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        good &= zz.max(-1) / zz.min(-1) <= max_ratio
    F = np.concatenate([np.stack([a[good], c[good], b[good]], -1), np.stack([b[good], c[good], d[good]], -1)])
    used = np.unique(F)
    remap = -np.ones(gy.size, np.int64)
    remap[used] = np.arange(len(used))
    uv = np.stack([(gx + 0.5) / W, 1 - (gy + 0.5) / H], -1).reshape(-1, 2)   # OBJ/SAPIEN texture coordinates
    return P.reshape(-1, 3)[used], remap[F], uv[used]


def add_input_backstop(vertices, faces, uvs, depth, K, c2w):
    """Cover rejected depth-edge cells with the input image behind the depth mesh.

    Discontinuity culling is needed for correct geometry, but otherwise exposes
    the renderer's white clear color as dotted outlines. A distant camera-facing
    quad keeps the original pixels in those holes without bridging foreground
    and background with stretched triangles.
    """
    h, w = depth.shape
    finite = depth[np.isfinite(depth) & (depth > 0)]
    far = float(finite.max()) + 0.5
    xy = np.array([[0, 0], [w, 0], [0, h], [w, h]], dtype=np.float64)
    back = np.column_stack(((xy[:, 0] - K[0, 2]) * far / K[0, 0],
                            (xy[:, 1] - K[1, 2]) * far / K[1, 1],
                            np.full(4, far)))
    back = back @ c2w[:3, :3].T + c2w[:3, 3]
    offset = len(vertices)
    vertices = np.concatenate([vertices, back])
    faces = np.concatenate([faces, np.array([[0, 2, 1], [1, 2, 3]], dtype=np.int32) + offset])
    uvs = np.concatenate([uvs, np.array([[0, 1], [1, 1], [0, 0], [1, 0]], dtype=np.float32)])
    return vertices, faces, uvs


def main():
    from background_gs import to_np, u8
    from composite_layers import load_ply
    ap = argparse.ArgumentParser()
    ap.add_argument("--gs_dir", required=True)
    ap.add_argument("--scene_info", required=True)
    ap.add_argument("--stride", type=int, default=2)
    args = ap.parse_args()
    bg_dir = os.path.dirname(os.path.abspath(args.gs_dir))
    out = os.path.join(args.gs_dir, "mesh")
    os.makedirs(out, exist_ok=True)

    meta = json.load(open(os.path.join(args.gs_dir, "views.json")))
    K, W, H = np.array(meta["K"]), meta["width"], meta["height"]
    cam_pos, cam_quat = json.load(open(args.scene_info))["cam_pose"]
    T_scene_gs = np.eye(4)
    T_scene_gs[:3, :3] = Rotation.from_quat(cam_quat).as_matrix()
    T_scene_gs[:3, 3] = cam_pos
    T_scene_gs = T_scene_gs @ np.diag([1.0, -1.0, -1.0, 1.0])
    gs = load_ply(os.path.join(args.gs_dir, "background_gs.ply"))

    parts = {}
    for v in meta["views"]:
        c2w = np.array(v["T_in_view"])
        if v["name"] == "input":
            rgb = np.array(Image.open(os.path.join(bg_dir, "background_rgb.png")).convert("RGB"))
            depth = np.load(os.path.join(bg_dir, "background_depth.npy")).astype(np.float64)
            valid = np.ones((H, W), bool)
        else:
            hp = os.path.join(args.gs_dir, "views", f"{v['name']}_hole.png")
            if v.get("hole_frac", 0) <= 0 or not os.path.exists(hp):
                continue
            with torch.no_grad():
                r, depth, a = (to_np(x) for x in gs.render(c2w, K, W, H))
            rgb = u8(r)
            valid = (cv2.imread(hp, cv2.IMREAD_GRAYSCALE) > 127) & (a > 0.5)
        P, F, uv = grid_mesh(depth, valid, K, c2w, args.stride)
        if len(F) == 0:
            continue
        if v["name"] == "input":
            P, F, uv = add_input_backstop(P, F, uv, depth, K, c2w)
        P = P @ T_scene_gs[:3, :3].T + T_scene_gs[:3, 3]
        Image.fromarray(rgb).save(os.path.join(out, f"tex_{v['name']}.png"))
        parts[v["name"]] = (P.astype(np.float32), F.astype(np.int32), uv.astype(np.float32))
        print(f"[mesh] {v['name']}: {len(P)} verts, {len(F)} faces")
    np.savez_compressed(os.path.join(out, "parts.npz"),
                        **{f"{k}_{n}": a for k, (P, F, uv) in parts.items() for n, a in
                           (("verts", P), ("faces", F), ("uvs", uv))},
                        names=np.array(list(parts)))
    print(f"[mesh] saved -> {out}")


if __name__ == "__main__":
    main()
