"""기존 our_method/utils/overlay_refine.py (airlab_twin) 를 SAPIEN 으로 옮긴 것. 방법과 설정값은 기존과 같다.

  관측:  Step 1 마스크 (입력 이미지에서 물체가 차지하는 픽셀)
  렌더:  입력 카메라의 물체별 마스크 (다른 물체에 가려진 부분은 렌더에서도 빠진다)
  비용:  1 - IoU(렌더 마스크, 관측 마스크)
  탐색:  물체마다 (1) 렌더 마스크 중심 -> 관측 마스크 중심으로 수평면 위에서 한 번에 옮기고
         (2) x, y, yaw 좌표 하강 (간격을 반씩 줄인다). 높이와 크기는 바꾸지 않는다.
         처음 위치에서 max_shift_m / max_yaw_deg 이상 벗어나지 않는다. IoU 가 min_gain 이상 좋아질 때만 받는다.
  이후:  움직인 물체가 있으면 호출 측이 물리 안착을 다시 돌린다.

refine_scene(world, renderer, masks, input_rgb, cfg, save_dir) -> report
  world 의 포즈를 갱신한다. save_dir 에 before.png / after.png / before_after.png / report.json.
"""

from __future__ import annotations

import json
import os

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

OVERLAY_REFINE_DEFAULTS = {
    "enabled": False,
    "max_shift_m": 0.05,
    "max_yaw_deg": 20.0,
    "step_m": 0.01,
    "step_deg": 8.0,
    "min_step_m": 0.0025,
    "rounds": 3,
    "min_gain": 0.005,
    "min_mask_px": 30,
    "render_steps": 3,
}


def resolve_cfg(cfg):
    if cfg is None or cfg is False:
        return None
    if cfg is True:
        cfg = {"enabled": True}
    cfg = {**OVERLAY_REFINE_DEFAULTS, **dict(cfg)}
    return cfg if cfg["enabled"] else None


class Renderer:
    """입력 카메라로 RGB + 물체별 마스크를 얻는다 (기존 _Renderer: viewer camera 의 seg_instance)."""

    def __init__(self, scene, camera, actors, K, cam_position, cam_quat_opengl):
        self.scene, self.camera, self.actors = scene, camera, actors
        self.ids = {name: actor.per_scene_id for name, actor in actors.items()}
        self.K = np.asarray(K, float)
        self.H, self.W = int(camera.height), int(camera.width)
        self.cam_position = np.asarray(cam_position, float)
        self.cam_rotation = Rotation.from_quat(cam_quat_opengl).as_matrix()

    def set_pose(self, name, pos, quat):
        import sapien
        self.actors[name].set_pose(sapien.Pose(p=pos, q=[quat[3], quat[0], quat[1], quat[2]]))

    def render(self):
        self.scene.update_render()
        self.camera.take_picture()
        rgb = (np.clip(self.camera.get_picture("Color")[..., :3], 0, 1) * 255).astype(np.uint8)
        seg = np.asarray(self.camera.get_picture("Segmentation"))[..., 1]
        return rgb, seg

    def mask_of(self, seg, name):
        return seg == self.ids[name]

    def pixel_ray(self, u, v):
        """픽셀 -> 월드 광선 방향 (opengl: -z 전방, +y 위)."""
        d = np.array([(u - self.K[0, 2]) / self.K[0, 0], -(v - self.K[1, 2]) / self.K[1, 1], -1.0])
        return self.cam_position, self.cam_rotation @ d


def _iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def _yaw_of(quat):
    m = Rotation.from_quat(np.asarray(quat)).as_matrix()
    return float(np.arctan2(m[1, 0], m[0, 0]))


def _with_yaw(quat, dyaw):
    return (Rotation.from_euler("z", dyaw) * Rotation.from_quat(np.asarray(quat))).as_quat()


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


def refine_scene(world, rd, masks, input_rgb, cfg, save_dir):
    """
    Args:
        world: 안착이 끝난 물체 포즈 (스텝하지 않고 pose 만 바꿔 렌더한다)
        rd (Renderer)
        masks (dict): 물체 이름 -> 관측 마스크 (입력 이미지 해상도 bool)
        input_rgb (H,W,3) uint8: 입력 이미지
    Returns:
        dict: report (moved 에 움직인 물체 목록)
    """
    os.makedirs(save_dir, exist_ok=True)
    size = (rd.W, rd.H)
    inp = cv2.resize(np.ascontiguousarray(input_rgb[:, :, :3]), size, interpolation=cv2.INTER_AREA)
    for n in world.names:
        rd.set_pose(n, world.pos[n], world.quat[n])
    obs = {}
    for n in world.names:
        m = masks.get(n)
        if m is None:
            continue
        m = cv2.resize(m.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
        if m.sum() >= cfg["min_mask_px"]:
            obs[n] = m
    start = {n: (world.pos[n].copy(), world.quat[n].copy()) for n in obs}

    def set_pose(n, pos, quat):
        world.pos[n], world.quat[n] = np.array(pos, float), np.array(quat, float)
        rd.set_pose(n, pos, quat)

    def score(n):
        _, seg = rd.render()
        return _iou(rd.mask_of(seg, n), obs[n])

    def snapshot(title):
        rgb, seg = rd.render()
        rmasks = {n: rd.mask_of(seg, n) for n in obs}
        ious = {n: _iou(rmasks[n], obs[n]) for n in obs}
        return _overlay(inp, rgb, obs, rmasks, ious, title), ious, rmasks

    img0, iou0, _ = snapshot("before overlay refine (green = input mask, red = sim render)")
    cv2.imwrite(os.path.join(save_dir, "before.png"), img0[:, :, ::-1])
    print("[overlay_refine] before IoU " + ", ".join(f"{n} {v:.3f}" for n, v in iou0.items()))

    def within(n, pos, quat):
        p0, q0 = start[n]
        dyaw = abs((_yaw_of(quat) - _yaw_of(q0) + np.pi) % (2 * np.pi) - np.pi)
        return np.linalg.norm(pos[:2] - p0[:2]) <= cfg["max_shift_m"] + 1e-9 and \
            np.degrees(dyaw) <= cfg["max_yaw_deg"] + 1e-9

    for rnd in range(cfg["rounds"]):
        for n in obs:
            pos, quat = world.pos[n].copy(), world.quat[n].copy()
            best = score(n)
            # (1) 렌더 마스크 중심 -> 관측 마스크 중심: 두 픽셀 광선을 물체 중심 높이의 수평면과 만나게 해 옮긴다
            _, seg = rd.render()
            rm = rd.mask_of(seg, n)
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

    report = {"cfg": cfg, "objects": {}, "moved": []}
    for n in obs:
        pos, quat = world.pos[n], world.quat[n]
        p0, q0 = start[n]
        dxy = float(np.linalg.norm(pos[:2] - p0[:2]))
        dyaw = float(np.degrees((_yaw_of(quat) - _yaw_of(q0) + np.pi) % (2 * np.pi) - np.pi))
        report["objects"][n] = {"iou_before": iou0[n], "iou_after": iou1[n], "dxy_m": dxy, "dyaw_deg": dyaw,
                                "dx_m": float(pos[0] - p0[0]), "dy_m": float(pos[1] - p0[1])}
        if dxy > 1e-4 or abs(dyaw) > 1e-3:
            report["moved"].append(n)
        print(f"[overlay_refine] {n:24s} IoU {iou0[n]:.3f} -> {iou1[n]:.3f}  dxy {dxy * 100:4.1f}cm  dyaw {dyaw:+5.1f} deg")
    with open(os.path.join(save_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    return report
