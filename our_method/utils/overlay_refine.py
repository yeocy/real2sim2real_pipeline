"""
overlay_refine.py — Step 3 마지막에 시뮬레이터 렌더를 입력 이미지에 겹쳐 보고 물체 위치/yaw 를 다듬는다.

Step 3 까지는 물체마다 따로 정한 pose(정렬, 매칭)를 씬에 놓고 물리 안착을 돌린다. 그 결과를 입력 카메라와
같은 시점(viewer camera)으로 렌더하면 입력 사진과 픽셀 단위로 겹쳐 볼 수 있다. 여기서 그 차이를 줄인다.
물체 종류에 대한 규칙 없이 모든 물체에 같은 방법을 쓴다.

  관측:  Step 1 마스크 (입력 이미지에서 물체가 차지하는 픽셀)
  렌더:  viewer camera 의 instance segmentation (다른 물체에 가려진 부분은 렌더에서도 빠진다)
  비용:  1 - IoU(렌더 마스크, 관측 마스크)
  탐색:  물체마다 (1) 렌더 마스크 중심 -> 관측 마스크 중심으로 받침면(수평면) 위에서 한 번에 옮기고
         (2) x, y, yaw 좌표 하강 (간격을 반씩 줄인다). 높이와 크기는 바꾸지 않는다 (높이는 물리 안착이 정한다).
         처음 위치에서 max_shift_m / max_yaw_deg 이상 벗어나지 않는다. IoU 가 min_gain 이상 좋아질 때만 받는다.
  이후:  움직인 물체가 있으면 호출 측이 물리 안착을 다시 돌린다 (옮기면서 생긴 관통 해소).

refine_scene(scene, scene_info, masks, input_rgb, cfg, save_dir) -> report
  scene_info["objects"][*]["tf_from_cam"] 을 갱신한다. save_dir 에 before.png / after.png / report.json.
"""
import os
import json

import cv2
import numpy as np
import torch as th
from loguru import logger as log

import omnigibson as og

import our_method.utils.transform_utils as T

OVERLAY_REFINE_DEFAULTS = {
    "enabled": False,
    "max_shift_m": 0.05,       # 처음 위치에서 xy 로 최대 이만큼만 옮긴다
    "max_yaw_deg": 20.0,       # 처음 yaw 에서 최대 이만큼만 돌린다
    "step_m": 0.01,            # 좌표 하강 xy 첫 간격
    "step_deg": 8.0,           # 좌표 하강 yaw 첫 간격
    "min_step_m": 0.0025,
    "rounds": 3,               # 씬 전체를 몇 번 돈다 (물체끼리 가림이 바뀌므로 여러 번)
    "min_gain": 0.005,         # IoU 가 이만큼 이상 좋아질 때만 움직임을 받는다
    "min_mask_px": 30,         # 관측 마스크가 이보다 작으면 건너뛴다
    "render_steps": 3,
}


def resolve_cfg(cfg):
    """config 값(None / bool / dict)을 기본값과 합친다. 꺼져 있으면 None."""
    if cfg is None or cfg is False:
        return None
    if cfg is True:
        cfg = {"enabled": True}
    cfg = {**OVERLAY_REFINE_DEFAULTS, **dict(cfg)}
    return cfg if cfg["enabled"] else None


def _np(x):
    return x.detach().cpu().numpy() if isinstance(x, th.Tensor) else np.asarray(x)


class _Renderer:
    """viewer camera 로 RGB + 물체별 instance 마스크를 얻는다."""

    def __init__(self, render_steps):
        cam = og.sim.viewer_camera
        for m in ("seg_semantic", "seg_instance"):
            if m not in cam.modalities:
                cam.add_modality(m)
        self.cam = cam
        self.render_steps = render_steps
        K = _np(cam.intrinsic_matrix).astype(np.float64)
        self.K = K
        self.H, self.W = int(cam.image_height), int(cam.image_width)

    def render(self):
        for _ in range(self.render_steps):
            og.sim.render()
        obs, info = self.cam.get_obs()
        seg = _np(obs["seg_instance"]).astype(np.int64)
        names = {int(k): v for k, v in info["seg_instance"].items()}
        rgb = _np(obs["rgb"])[:, :, :3].astype(np.uint8)
        return rgb, seg, names

    def mask_of(self, seg, names, obj_name):
        ids = [k for k, v in names.items() if v == obj_name]
        return np.isin(seg, ids) if ids else np.zeros(seg.shape, bool)

    def pixel_ray(self, u, v):
        """픽셀 -> 월드 광선 방향 (viewer camera 는 opengl: -z 전방, +y 위)."""
        pos, quat = (_np(x).astype(np.float64) for x in self.cam.get_position_orientation())
        d = np.array([(u - self.K[0, 2]) / self.K[0, 0], -(v - self.K[1, 2]) / self.K[1, 1], -1.0])
        return pos, T.quat2mat(quat) @ d


def _iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def _yaw_of(quat):
    m = T.quat2mat(np.asarray(quat))
    return float(np.arctan2(m[1, 0], m[0, 0]))


def _with_yaw(quat, dyaw):
    return T.mat2quat(T.euler2mat([0.0, 0.0, dyaw]) @ T.quat2mat(np.asarray(quat)))


def _overlay(input_rgb, render_rgb, masks, rmasks, ious, title):
    """입력 50% + 렌더 50%. 초록 = 관측 마스크 윤곽, 빨강 = 렌더 마스크 윤곽, 물체별 IoU."""
    img = cv2.addWeighted(input_rgb, 0.5, render_rgb, 0.5, 0)
    for n, m in masks.items():
        for mm, col in ((m, (0, 255, 0)), (rmasks.get(n), (255, 60, 60))):
            if mm is None or not mm.any():
                continue
            cs, _ = cv2.findContours(mm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(img, cs, -1, col, 2)
        ys, xs = np.nonzero(m)
        if len(xs) and n in ious:
            cv2.putText(img, f"{n} {ious[n]:.2f}", (int(xs.min()), max(int(ys.min()) - 6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def refine_scene(scene, scene_info, masks, input_rgb, cfg, save_dir, tf_from_cam, set_intrinsics=None):
    """
    Args:
        scene: 안착이 끝난 씬 (스텝하지 않고 pose 만 바꿔 렌더한다)
        masks (dict): 물체 이름 -> 관측 마스크 (입력 이미지 해상도 bool)
        input_rgb (H,W,3) uint8: 입력 이미지
        tf_from_cam: physics_settle.tf_from_cam (pos, quat, cam_pose) -> 4x4
        set_intrinsics (callable): viewer camera 화각을 입력 카메라에 맞추는 함수. og.clear() (물리 안착의 씬
            다시 로드) 가 viewer camera 를 기본 화각으로 되돌리므로 렌더 전에 다시 부른다
    Returns:
        dict: report (moved 에 움직인 물체 목록)
    """
    os.makedirs(save_dir, exist_ok=True)
    if set_intrinsics is not None:
        set_intrinsics()
    rd = _Renderer(cfg["render_steps"])
    size = (rd.W, rd.H)
    inp = cv2.resize(input_rgb[:, :, :3], size, interpolation=cv2.INTER_AREA)
    obs = {}
    for n in scene_info["objects"]:
        m = masks.get(n)
        if m is None or scene.object_registry("name", n) is None:
            continue
        m = cv2.resize(m.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
        if m.sum() >= cfg["min_mask_px"]:
            obs[n] = m
    objs = {n: scene.object_registry("name", n) for n in obs}
    start = {n: tuple(_np(x).astype(np.float64) for x in o.get_position_orientation()) for n, o in objs.items()}

    def set_pose(n, pos, quat):
        objs[n].set_position_orientation(th.tensor(pos, dtype=th.float), th.tensor(quat, dtype=th.float))

    def score(n):
        _, seg, names = rd.render()
        return _iou(rd.mask_of(seg, names, n), obs[n])

    def snapshot(title):
        rgb, seg, names = rd.render()
        rmasks = {n: rd.mask_of(seg, names, n) for n in obs}
        ious = {n: _iou(rmasks[n], obs[n]) for n in obs}
        return _overlay(inp, rgb, obs, rmasks, ious, title), ious, rmasks

    img0, iou0, rmasks0 = snapshot("before overlay refine (green = input mask, red = sim render)")
    cv2.imwrite(os.path.join(save_dir, "before.png"), img0[:, :, ::-1])
    log.info("[overlay_refine] before IoU " + ", ".join(f"{n} {v:.3f}" for n, v in iou0.items()))

    def within(n, pos, quat):
        p0, q0 = start[n]
        dyaw = abs((_yaw_of(quat) - _yaw_of(q0) + np.pi) % (2 * np.pi) - np.pi)
        return np.linalg.norm(pos[:2] - p0[:2]) <= cfg["max_shift_m"] + 1e-9 and \
            np.degrees(dyaw) <= cfg["max_yaw_deg"] + 1e-9

    for rnd in range(cfg["rounds"]):
        for n in obs:
            pos, quat = (np.array(x) for x in _np_pose(objs[n]))
            best = score(n)
            # (1) 렌더 마스크 중심 -> 관측 마스크 중심: 두 픽셀 광선을 물체 중심 높이의 수평면과 만나게 해 옮긴다
            _, seg, names = rd.render()
            rm = rd.mask_of(seg, names, n)
            if rm.sum() >= cfg["min_mask_px"]:
                ys0, xs0 = np.nonzero(rm)
                ys1, xs1 = np.nonzero(obs[n])
                pts = []
                for u, v in ((xs0.mean(), ys0.mean()), (xs1.mean(), ys1.mean())):
                    o, d = rd.pixel_ray(u, v)
                    t = (pos[2] - o[2]) / d[2] if abs(d[2]) > 1e-6 else np.nan
                    pts.append(o + t * d)
                delta = pts[1] - pts[0]
                if np.all(np.isfinite(delta)):
                    cand = pos + np.array([delta[0], delta[1], 0.0])
                    if within(n, cand, quat):
                        set_pose(n, cand, quat)
                        s = score(n)
                        if s > best + cfg["min_gain"]:
                            pos, best = cand, s
                        else:
                            set_pose(n, pos, quat)
            # (2) x, y, yaw 좌표 하강
            step, ystep = cfg["step_m"], np.radians(cfg["step_deg"])
            while step >= cfg["min_step_m"]:
                improved = False
                for dp, dy in ((np.array([step, 0, 0]), 0.0), (np.array([-step, 0, 0]), 0.0),
                               (np.array([0, step, 0]), 0.0), (np.array([0, -step, 0]), 0.0),
                               (np.zeros(3), ystep), (np.zeros(3), -ystep)):
                    cp, cq = pos + dp, (_with_yaw(quat, dy) if dy else quat)
                    if not within(n, cp, cq):
                        continue
                    set_pose(n, cp, cq)
                    s = score(n)
                    if s > best + cfg["min_gain"]:
                        pos, quat, best, improved = cp, cq, s, True
                    else:
                        set_pose(n, pos, quat)
                if not improved:
                    step, ystep = step / 2, ystep / 2
            set_pose(n, pos, quat)

    img1, iou1, _ = snapshot("after overlay refine (green = input mask, red = sim render)")
    cv2.imwrite(os.path.join(save_dir, "after.png"), img1[:, :, ::-1])
    cv2.imwrite(os.path.join(save_dir, "before_after.png"), np.hstack([img0, img1])[:, :, ::-1])

    cam_pose = scene_info["cam_pose"]
    report = {"cfg": cfg, "objects": {}, "moved": []}
    for n in obs:
        pos, quat = _np_pose(objs[n])
        p0, q0 = start[n]
        dxy = float(np.linalg.norm(pos[:2] - p0[:2]))
        dyaw = float(np.degrees((_yaw_of(quat) - _yaw_of(q0) + np.pi) % (2 * np.pi) - np.pi))
        report["objects"][n] = {"iou_before": iou0[n], "iou_after": iou1[n], "dxy_m": dxy, "dyaw_deg": dyaw,
                                "dx_m": float(pos[0] - p0[0]), "dy_m": float(pos[1] - p0[1])}
        if dxy > 1e-4 or abs(dyaw) > 1e-3:
            report["moved"].append(n)
            scene_info["objects"][n]["tf_from_cam"] = tf_from_cam(pos, quat, cam_pose)
        log.info(f"[overlay_refine] {n:24s} IoU {iou0[n]:.3f} -> {iou1[n]:.3f}  dxy {dxy * 100:4.1f}cm  "
                 f"dyaw {dyaw:+5.1f}°")
    with open(os.path.join(save_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    return report


def _np_pose(obj):
    return tuple(_np(x).astype(np.float64) for x in obj.get_position_orientation())
