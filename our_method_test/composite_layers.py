"""
composite_layers.py — RoboSnap 식 layered rendering: 시뮬레이터 전경(물체 + 로봇) 과 배경 GS 를 depth 로 합성한다.

  m(u) = alpha_fg(u) > 0  and  D_fg(u) <= D_bg(u)          I = m * I_fg + (1 - m) * I_bg        (RoboSnap eq. 3)

  I_fg, D_fg, alpha_fg : place_robot_from_extrinsic.py --layers_views 가 저장한 <robot_out>/layers/<view>.npz
  I_bg, D_bg           : background_gs.py 의 background_gs.ply 를 같은 시점(views.json 의 T_in_view)에서 렌더

출력 (<out>/): composite_<view>.png, layers_grid.png (시점마다 sim / GS 배경 / 합성), compare_input.png (원본 LIBERO 와 비교)

실행 (bgsplat env):
  python composite_layers.py --gs_dir <bg>/gs --layers_dir <robot_out>/layers --reference <input>/camera_rgb_with_robot.png
"""
import os
import sys
import json
import argparse

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from background_gs import GS, DEV, label, to_np, u8  # noqa: E402


def load_ply(path):
    with open(path, "rb") as f:
        names, n = [], 0
        while True:
            line = f.readline().decode().strip()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property"):
                names.append(line.split()[-1])
            elif line == "end_header":
                break
        rec = np.frombuffer(f.read(), dtype=[(k, "<f4") for k in names], count=n)
    gs = GS()
    t = lambda a: torch.as_tensor(np.stack(a, -1) if isinstance(a, list) else a, dtype=torch.float32, device=DEV)
    gs.means = t([rec["x"], rec["y"], rec["z"]])
    gs.log_scales = t([rec[f"scale_{i}"] for i in range(3)])
    gs.quats = t([rec[f"rot_{i}"] for i in range(4)])
    gs.logit_op = t(rec["opacity"].copy())
    rgb = np.clip(np.stack([rec[f"f_dc_{i}"] for i in range(3)], -1) * 0.28209479177387814 + 0.5, 1e-3, 1 - 1e-3)
    gs.logit_rgb = t(np.log(rgb / (1 - rgb)))
    return gs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gs_dir", required=True, help="background_gs.py 출력 (background_gs.ply, views.json)")
    ap.add_argument("--layers_dir", required=True, help="place_robot_from_extrinsic.py --layers_views 출력")
    ap.add_argument("--reference", default=None, help="원본 시뮬레이터에서 로봇 포함으로 찍은 같은 카메라 사진")
    ap.add_argument("--out", default=None, help="기본: <layers_dir>/../composite")
    ap.add_argument("--bg_mask", default=None,
                    help="배경에서 물체를 지우고 채운 영역 마스크(background/mask.png). 그 안에서는 깊이 비교를 "
                         "건너뛴다 — 채운 배경의 깊이는 추정값이라 전경을 잘못 가린다")
    ap.add_argument("--bg_mask_dilate", type=int, default=25,
                    help="--bg_mask 를 이만큼 넓힌다 [px]. 트윈 물체의 자세/크기가 사진과 조금 달라서 지운 영역 "
                         "밖으로 삐져나오면 거기서 다시 잘린다")
    args = ap.parse_args()
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.layers_dir)), "composite")
    os.makedirs(out, exist_ok=True)

    meta = json.load(open(os.path.join(args.gs_dir, "views.json")))
    K, W, H = np.array(meta["K"]), meta["width"], meta["height"]
    gs = load_ply(os.path.join(args.gs_dir, "background_gs.ply"))
    inpainted = None
    if args.bg_mask and os.path.exists(args.bg_mask):
        inpainted = cv2.resize(cv2.imread(args.bg_mask, 0), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        if args.bg_mask_dilate > 0:
            k = np.ones((2 * args.bg_mask_dilate + 1,) * 2, np.uint8)
            inpainted = cv2.dilate(inpainted.astype(np.uint8), k) > 0
        print(f"[comp] 채운 배경 영역 {inpainted.mean() * 100:.1f}% 는 깊이 비교를 건너뛴다")
    rows = []
    for v in meta["views"]:
        p = os.path.join(args.layers_dir, f"{v['name']}.npz")
        if not os.path.exists(p):
            continue
        L = np.load(p)
        with torch.no_grad():
            r, d, a = (to_np(x) for x in gs.render(np.array(v["T_in_view"]), K, W, H))
        bg = u8(r)
        d_bg = np.where(a > 0.5, d, np.inf)
        d_fg = L["depth"].astype(np.float64)
        if inpainted is not None and v["name"] == "input":
            # 배경에서 물체를 지우고 채운 영역은 깊이가 추정값이라 그걸로 전경을 가리면 안 된다.
            # (KIST: 정수기 왼쪽 뒷면이 채운 배경보다 2~7 cm 뒤로 나와 652 px 이 파인 것처럼 잘렸다)
            d_bg = np.where(inpainted, np.inf, d_bg)
        m = L["alpha"] & (d_fg <= d_bg)
        comp = np.where(m[..., None], L["rgb"], bg).astype(np.uint8)
        Image.fromarray(comp).save(os.path.join(out, f"composite_{v['name']}.png"))
        rows.append(np.hstack([label(cv2.resize(L["rgb"], (448, 448)), f"{v['name']}: sim"),
                               label(cv2.resize(bg, (448, 448)), "GS background"),
                               label(cv2.resize(comp, (448, 448)), "composite")]))
        print(f"[comp] {v['name']}: fg {L['alpha'].mean() * 100:.1f}%, fg 가 배경 뒤로 가려진 픽셀 "
              f"{(L['alpha'] & ~m).sum()}")
        if v["name"] == "input" and args.reference:
            ref = np.array(Image.open(args.reference).convert("RGB").resize((W, H)))
            row = [label(ref, "LIBERO (original)"), label(L["rgb"], "twin (before)"), label(comp, "twin + GS bg")]
            Image.fromarray(np.hstack(row)).save(os.path.join(out, "compare_input.png"))
    half = (len(rows) + 1) // 2
    left, right = rows[:half], rows[half:]
    right += [np.zeros_like(rows[0])] * (len(left) - len(right))
    Image.fromarray(np.hstack([np.vstack(left), np.vstack(right)])).save(os.path.join(out, "layers_grid.png"))
    print(f"[comp] saved -> {out}")


if __name__ == "__main__":
    main()
