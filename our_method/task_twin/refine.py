"""시뮬레이터 render-and-compare 로 씬의 물체 pose 를 입력 사진에 맞춘다 (scene.py 가 Isaac 안에서 쓴다).

빌더 align 단계는 물체 하나씩, 자기 메시만 렌더해서 맞춘다. 여기서는 씬 전체를 입력 카메라로 렌더하므로
물체끼리의 가림, 받침면 스냅, 물리 안착 뒤의 위치까지 반영된다.

목표 (물체마다, 클수록 좋음)
    J = IoU(렌더 마스크, 입력 마스크) - W_DEPTH * min(median|D_render - D_input| / DEPTH_NORM, 1)
    렌더 마스크는 보이는 부분이라 입력 마스크(보이는 부분)와 같은 기준이다: 다른 물체에 가려진 곳과, 배경 depth
    (background_depth.npy: 시뮬레이터에 없는 캐비닛·벽) 보다 뒤에 있어 합성에서 가려지는 곳을 뺀다.
뒤집기: 먼저 물체마다 yaw 0/90/180/270 도를 (각각 조금 맞춘 뒤) 실루엣 J + 겉모습(NCC)으로 비교한다.
      상자형 기구는 앞면과 옆면 실루엣이 거의 같아 실루엣만으로는 못 가린다 (CoffeeSetupMug 커피 머신 +96 deg).
탐색: 물체마다 좌표 하강. 축(x, y, yaw)마다 +-step 을 시험해 J 가 오르면 옮기고, 더 오르지 않으면 step 을 반으로.
      초기 pose 에서 max_shift / max_yaw 이상은 움직이지 않는다. 라운드마다 모든 물체를 한 번씩 돈다.
"""
import numpy as np
import torch as th
from scipy.spatial.transform import Rotation

W_DEPTH = 0.3
DEPTH_NORM = 0.05
FLIP_MARGIN = 0.02     # 90 도 단위 뒤집기는 J 가 이만큼 넘게 좋아질 때만
W_APPEAR = 0.5         # 뒤집기 판단에서 겉모습(NCC) 가중치


def _gray(rgb):
    import cv2
    return cv2.GaussianBlur(cv2.cvtColor(np.ascontiguousarray(rgb[:, :, :3]).astype(np.uint8), cv2.COLOR_RGB2GRAY),
                            (0, 0), 2).astype(np.float64)


def _np(x):
    return x.detach().cpu().numpy() if isinstance(x, th.Tensor) else np.asarray(x)


def _with_yaw(quat, dyaw):
    return (Rotation.from_euler("z", dyaw) * Rotation.from_quat(quat)).as_quat()


class SceneMatcher:
    def __init__(self, og, cam, objects, input_masks, input_depth, bg_depth=None, input_rgb=None, render_steps=3):
        """objects: {key: OG 물체}. input_masks: {key: bool HxW}. input_depth, bg_depth: HxW (m). input_rgb: HxWx3."""
        self.og, self.cam, self.objects = og, cam, objects
        self.masks, self.depth, self.bg_depth = input_masks, input_depth, bg_depth
        self.gray = None if input_rgb is None else _gray(input_rgb)
        self.render_steps = render_steps

    def render(self, steps=None):
        for _ in range(steps or self.render_steps):
            self.og.sim.render()
        obs, info = self.cam.get_obs()
        seg = _np(obs["seg_instance"]).astype(np.int64)
        names = {int(k): str(v) for k, v in info["seg_instance"].items()}
        return seg, names, _np(obs["depth_linear"]).astype(np.float64)

    def appearance(self, key):
        """렌더와 사진의 겉모습 유사도: 입력 마스크 ∩ 렌더 마스크에서 흐린 밝기의 정규화 상관 (NCC, -1..1).
        조명이 달라도 밝기 패턴(은색 트레이, 디스펜서)이 같은 자리에 있으면 높다. 실루엣이 같은 90 도 회전을 가린다."""
        if self.gray is None:
            return 0.0
        for _ in range(self.render_steps):
            self.og.sim.render()
        obs, info = self.cam.get_obs()
        seg = _np(obs["seg_instance"]).astype(np.int64)
        names = {int(k): str(v) for k, v in info["seg_instance"].items()}
        both = self.masks[key] & self.visible(key, seg, names, _np(obs["depth_linear"]).astype(np.float64))
        if both.sum() < 50:
            return -1.0
        g = _gray(_np(obs["rgb"])[:, :, :3])
        a, b = self.gray[both], g[both]
        a, b = a - a.mean(), b - b.mean()
        return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))

    def visible(self, key, seg, names, depth):
        r = np.isin(seg, [i for i, n in names.items() if n == key])
        if self.bg_depth is not None:
            r &= depth <= self.bg_depth + 0.005
        return r

    def render_masks(self, seg, names, depth):
        return {k: self.visible(k, seg, names, depth) for k in self.objects}

    def score(self, key, seg=None, names=None, depth=None):
        if seg is None:
            seg, names, depth = self.render()
        r, a = self.visible(key, seg, names, depth), self.masks[key]
        union = (a | r).sum()
        iou = float((a & r).sum() / union) if union else 0.0
        both = a & r & (self.depth > 0)
        derr = float(np.median(np.abs(depth[both] - self.depth[both]))) if both.sum() > 20 else DEPTH_NORM
        return iou - W_DEPTH * min(derr / DEPTH_NORM, 1.0), iou, derr

    def scores(self):
        seg, names, depth = self.render()
        return {k: self.score(k, seg, names, depth) for k in self.objects}

    def pose(self, key):
        p, q = self.objects[key].get_position_orientation()
        return _np(p).astype(np.float64), _np(q).astype(np.float64)

    def set_pose(self, key, pos, quat):
        o = self.objects[key]
        o.set_position_orientation(th.tensor(pos, dtype=th.float), th.tensor(quat, dtype=th.float))
        o.keep_still()

    def _descend(self, k, start, sm, sd, max_shift, max_yaw, stat):
        """좌표 하강 한 번: 축(x, y, yaw)마다 +-step 을 시험해 J 가 오르면 옮긴다. 더 안 오를 때까지."""
        p0, q0 = start
        best_j = self.score(k)[0]
        while True:
            improved = False
            for axis, delta in (("x", sm), ("x", -sm), ("y", sm), ("y", -sm), ("yaw", sd), ("yaw", -sd)):
                pos, quat = self.pose(k)
                if axis == "yaw":
                    quat_n, pos_n = _with_yaw(quat, delta), pos
                    dyaw = Rotation.from_quat(quat_n) * Rotation.from_quat(q0).inv()
                    if abs(dyaw.as_euler("xyz")[2]) > max_yaw:
                        continue
                else:
                    pos_n, quat_n = pos.copy(), quat
                    pos_n["xy".index(axis)] += delta
                    if np.linalg.norm(pos_n[:2] - p0[:2]) > max_shift:
                        continue
                self.set_pose(k, pos_n, quat_n)
                j = self.score(k)[0]
                stat["evals"] = stat.get("evals", 0) + 1
                if j > best_j + 1e-4:
                    best_j, improved = j, True
                else:
                    self.set_pose(k, pos, quat)
            if not improved:
                return best_j

    def refine(self, keys, rounds=3, step_m=0.01, step_deg=8.0, min_step_m=0.002, min_step_deg=1.0,
               max_shift_m=0.06, max_yaw_deg=25.0, flips=True, log=print):
        """keys 물체들의 xy/yaw 를 맞춘다. 반환: {key: {j0, j1, iou0, iou1, dx, dy, dyaw_deg, flip_deg, evals}}."""
        out = {k: {"j0": self.score(k)[0], "iou0": self.score(k)[1], "evals": 0, "flip_deg": 0} for k in keys}
        if flips:
            # 앞뒤/옆이 뒤집힌 정렬(실루엣이 비슷한 상자형 기구)은 작은 yaw 탐색으로 못 고친다. 90도 단위로 먼저 본다
            # 회전마다 그 자리에서 xy/yaw 를 조금 맞춘 뒤 비교한다 (90 도 돌리면 중심이 어긋나 실루엣 점수가 불리하다)
            for k in keys:
                pos, quat = self.pose(k)
                cands = []
                for deg in (0, 90, 180, 270):
                    self.set_pose(k, pos, _with_yaw(quat, np.radians(deg)))
                    if deg:
                        self._descend(k, (pos, _with_yaw(quat, np.radians(deg))), 0.01, np.radians(8), 0.06,
                                      np.radians(25), {"evals": 0})
                    j, iou, _ = self.score(k)
                    app = self.appearance(k)
                    total = j + W_APPEAR * app - (FLIP_MARGIN if deg else 0.0)
                    cands.append((total, deg, j, iou, app, self.pose(k)))
                    log(f"[refine] {k}: yaw +{deg:3d} deg  IoU {iou:.3f}  appearance {app:+.3f}  total {total:.3f}")
                best = max(cands, key=lambda c: c[0])
                self.set_pose(k, *best[5])
                out[k]["flip_deg"] = best[1]
                out[k]["flip_candidates"] = [{"deg": c[1], "total": c[0], "iou": c[3], "appearance": c[4]}
                                             for c in cands]
                if best[1]:
                    log(f"[refine] {k}: yaw {best[1]} deg 돌림 (IoU {cands[0][3]:.3f} -> {best[3]:.3f}, "
                        f"appearance {cands[0][4]:+.3f} -> {best[4]:+.3f})")
        start = {k: self.pose(k) for k in keys}
        for rnd in range(rounds):
            for k in keys:
                sm, sd = step_m / (2 ** rnd), np.radians(step_deg) / (2 ** rnd)
                sm, sd = max(sm, min_step_m), max(sd, np.radians(min_step_deg))
                self._descend(k, start[k], sm, sd, max_shift_m, np.radians(max_yaw_deg), out[k])
            log(f"[refine] round {rnd + 1}/{rounds}: " + ", ".join(f"{k} {self.score(k)[1]:.3f}" for k in keys))
        for k in keys:
            (p0, q0), (p1, q1) = start[k], self.pose(k)
            j1, iou1, derr = self.score(k)
            dyaw = (Rotation.from_quat(q1) * Rotation.from_quat(q0).inv()).as_euler("xyz")[2]   # 뒤집기 뒤 기준
            out[k].update({"j1": j1, "iou1": iou1, "depth_err1_m": derr, "dx_m": float(p1[0] - p0[0]),
                           "dy_m": float(p1[1] - p0[1]), "dyaw_deg": float(np.degrees(dyaw))})
        return out
