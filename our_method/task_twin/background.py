"""background: 복원한 물체를 사진에서 지운 배경 레이어 (RGB + depth), 선택으로 3DGS.

  RGB    복원한 물체 마스크(합집합 + dilation)를 이미지 API 로 inpaint, 마스크 밖은 원본 (background_layer.py 함수)
  depth  원본 depth. 마스크 영역(물체가 가리던 곳)은 물체 둘레 받침면을 RANSAC 평면으로 맞춰 ray casting 으로 채운다
  gs     background_gs.py (bgsplat env) 를 그대로 부른다: 시점 생성(render -> inpaint -> lift) + 3DGS 학습
  composite  composite_layers.py (bgsplat env): 시뮬레이터 전경 레이어와 GS 배경 렌더를 시점마다 depth 로 합성
결과: background/{mask.png, inpaint_raw.png, background_rgb.png, background_depth.npy, background_info.json,
      overview.png}, background/gs/background_gs.ply (gs 를 켰을 때)
"""
import os
import subprocess
import sys

import cv2
import numpy as np
from loguru import logger as log

from our_method.task_twin.common import TEST_DIR, dump

sys.path.insert(0, TEST_DIR)
from background_layer import PROMPT, backproject, inpaint, paste_inpaint, ransac_plane  # noqa: E402

BGSPLAT_PY = "/home/yeocy/Downloads/myanaconda/envs/bgsplat/bin/python"
CUDA_HOME = "/usr/local/cuda-11.8"


def build_background(inputs, masks, names, support, out_dir, model="gpt-image-1.5", dilation=9, feather=7):
    """masks: 지울 물체들 {key: bool HxW}. names: 프롬프트에 넣을 물체 이름들. support: 받침면 이름."""
    os.makedirs(out_dir, exist_ok=True)
    rgb, depth, K = inputs.rgb(), inputs.depth(), inputs.K
    H, W = depth.shape
    obj = np.zeros((H, W), bool)
    for m in masks.values():
        obj |= m
    r = max(1, int(round(dilation * W / 1024)))
    mask = cv2.dilate(obj.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)) > 0
    cv2.imwrite(os.path.join(out_dir, "mask.png"), mask.astype(np.uint8) * 255)

    raw_path = os.path.join(out_dir, "inpaint_raw.png")
    if os.path.exists(raw_path):
        raw = cv2.imread(raw_path)[:, :, ::-1]
        log.info("[background] inpaint_raw.png 재사용")
    else:
        prompt = PROMPT.format(objects=", ".join(sorted(set(names))), support=support)
        log.info(f"[background] inpaint: {prompt}")
        raw = inpaint(rgb, mask, prompt, model)
        cv2.imwrite(raw_path, raw[:, :, ::-1])
    bg = paste_inpaint(raw, rgb, mask, feather)
    cv2.imwrite(os.path.join(out_dir, "background_rgb.png"), bg[:, :, ::-1])

    # 받침면: 마스크 둘레 띠 (물체 바로 옆은 대개 그 물체가 놓인 면)
    ring = cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (8 * r + 1,) * 2)) > 0
    ring &= ~mask & (depth > 0)
    ys, xs = np.nonzero(ring)
    sel = np.random.default_rng(0).choice(len(ys), min(len(ys), 50000), replace=False)
    nrm, c, inl = ransac_plane(backproject(depth, K, ys[sel], xs[sel]))
    vs, us = np.nonzero(mask)
    rays = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones(len(us))], -1)
    z = -c / (rays @ nrm)
    ok = (z > 0) & (z < depth[vs, us] + 1.0)     # 평면이 원래 depth 보다 훨씬 뒤면(뒤 벽 쪽) 원본을 둔다
    d_bg = depth.copy()
    d_bg[vs[ok], us[ok]] = z[ok]
    np.save(os.path.join(out_dir, "background_depth.npy"), d_bg.astype(np.float32))
    log.info(f"[background] 받침면 n={nrm.round(3)} inlier {inl * 100:.0f}%, 마스크 {mask.mean() * 100:.1f}% 채움")

    dv = cv2.applyColorMap((255 * (1 - (d_bg - d_bg.min()) / (np.ptp(d_bg) + 1e-9))).astype(np.uint8),
                           cv2.COLORMAP_TURBO)[:, :, ::-1]
    vis = rgb.copy()
    vis[mask] = (0.5 * vis[mask] + [127, 0, 0]).astype(np.uint8)
    cv2.imwrite(os.path.join(out_dir, "overview.png"), np.hstack([vis, bg, dv])[:, :, ::-1])
    dump(os.path.join(out_dir, "background_info.json"),
         {"objects": list(masks), "support": support, "model": model, "dilation_px": r,
          "plane_cam_opencv": {"normal": nrm.tolist(), "c": float(c), "inlier_ratio": float(inl)}})
    return bg, d_bg


def build_gs(bg_dir, camera_info_path, iters=2000):
    """background_gs.py 를 bgsplat env 로 돌린다. 결과 <bg_dir>/gs/background_gs.ply."""
    env = dict(os.environ, PYTHONNOUSERSITE="1", CUDA_HOME=CUDA_HOME,
               PATH=f"{CUDA_HOME}/bin:" + os.environ.get("PATH", ""))
    cmd = [BGSPLAT_PY, os.path.join(TEST_DIR, "background_gs.py"), "--bg_dir", bg_dir,
           "--camera_info", camera_info_path, "--iters", str(iters)]
    ret = subprocess.run(cmd, env=env, cwd=TEST_DIR).returncode
    ply = os.path.join(bg_dir, "gs", "background_gs.ply")
    if ret != 0 or not os.path.exists(ply):
        raise RuntimeError(f"[gs] background_gs.py 실패 (exit {ret})")
    return ply


def composite_gs(run, inputs):
    """composite_layers.py (bgsplat env): scene/layers/<view>.npz + background_gs.ply -> scene/composite/.
    입력 시점은 [입력 | 시뮬레이터 물체 | GS 배경 합성] 비교 그림을 남긴다 (scene/composite/compare_input.png)."""
    env = dict(os.environ, PYTHONNOUSERSITE="1", CUDA_HOME=CUDA_HOME,
               PATH=f"{CUDA_HOME}/bin:" + os.environ.get("PATH", ""))
    out = os.path.join(run.scene, "composite")
    cmd = [BGSPLAT_PY, os.path.join(TEST_DIR, "composite_layers.py"), "--gs_dir", os.path.join(run.background, "gs"),
           "--layers_dir", os.path.join(run.scene, "layers"), "--reference", inputs.rgb_path, "--out", out]
    ret = subprocess.run(cmd, env=env, cwd=TEST_DIR).returncode
    if ret != 0 or not os.path.exists(os.path.join(out, "layers_grid.png")):
        raise RuntimeError(f"[composite] composite_layers.py 실패 (exit {ret})")
    return out
