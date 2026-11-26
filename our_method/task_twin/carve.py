"""carve: SAM3D 가 지어낸, 입력 사진으로 보아 비어 있어야 할 메시 부분을 깎는다 (free-space carving).

SAM3D 는 보이지 않는 뒤쪽을 상상해 채운다 (사진 입력 커피 머신: 뒤에 큰 블록이 붙어 앞뒤 0.52 m).
입력 depth 는 그 픽셀에서 뒤 벽까지 비어 있다고 말한다.

정합 pose(빌더 align + yaw 보정: yaw, t_place)로 메시를 입력 카메라에 투영한다. 정점이
  - 물체 마스크(물체 크기에 비례해 넓힘) 밖에 떨어지고
  - 그 픽셀의 관측 depth 보다 TOL 넘게 앞에 있으면
빈 공간을 차지한 것이다. 세 꼭짓점이 모두 그런 면만 지운다. 마스크 안(물체 뒤로 가려진 쪽)은 판단할 수 없으므로 둔다.

pose 가 틀리면 멀쩡한 부분이 빈 공간으로 보인다 (yaw 가 90 도 틀린 커피 머신에서 드립 트레이가 지워졌다).
그래서 먼저 메시의 보이는 실루엣(면을 투영해 z-buffer, 사진 depth 뒤로 가려지는 곳 제외)과 마스크의 IoU 가 MIN_IOU 이상인지 보고, 지울 면이 MAX_REMOVE 를
넘으면 손대지 않는다. 빌더 align 뒤, usd 전에 _build/<model>.npz 를 고친다.
기록 그림 <pool>/carve_<검출>.png: [입력 + 마스크(초록) + 지울 면(빨강) | 깎기 전 실루엣 | 깎기 후 실루엣]
"""
import cv2
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

TOL = 0.03               # 관측 depth 보다 이만큼 넘게 앞이면 빈 공간 (m)
DILATE_MIN = 8           # 마스크를 넓히는 최소 픽셀 (1280 폭 기준)
DILATE_FRAC = 0.06       # 마스크를 넓히는 폭 = 마스크 bbox 긴 변의 이 비율 (정렬 오차 여유)
MIN_IOU = 0.8            # 보이는 실루엣과 마스크 IoU 가 이보다 낮으면 pose 를 믿지 않고 깎지 않는다
                         # (0.62 에서 깎았더니 몇 cm 어긋난 커피 머신의 왼쪽 옆면·트레이가 지워졌다)
MAX_REMOVE = 0.15        # 면을 이 비율 넘게 지워야 하면 정합이 틀린 것으로 보고 손대지 않는다


def project(V_local, reg, inputs):
    """정합 pose 의 메시 정점 -> 입력 이미지 픽셀 (u, v) 와 카메라 거리 z."""
    R = Rotation.from_euler("z", reg["yaw"]).as_matrix()
    Pw = V_local @ R.T + np.asarray(reg["t_place"])
    T = inputs.T_world_cam()
    Pc = (Pw - T[:3, 3]) @ T[:3, :3]                  # opengl 카메라 좌표 (-z 전방)
    z = -Pc[:, 2]
    K = inputs.K
    zs = np.maximum(z, 1e-6)
    return np.stack([K[0, 0] * Pc[:, 0] / zs + K[0, 2], K[1, 1] * -Pc[:, 1] / zs + K[1, 2]], 1), z


def silhouette(uv, F, hw):
    s = np.zeros(hw, np.uint8)
    cv2.fillPoly(s, [t for t in np.round(uv[F]).astype(np.int32)], 1)
    return s.astype(bool)


def zbuffer(uv, z, F, hw):
    """면을 먼 것부터 칠해 픽셀마다 가장 가까운 면의 거리 (면 평균 z). 빈 곳은 inf."""
    zb = np.full(hw, np.inf, np.float32)
    tri = np.round(uv[F]).astype(np.int32)
    zf = z[F].mean(1)
    for i in np.argsort(-zf):
        cv2.fillPoly(zb, [tri[i]], float(zf[i]))
    return zb


def carve_npz(npz_path, reg, inputs, mask, vis_path=None):
    """npz 를 제자리에서 깎는다. 반환: {applied, reason, iou, removed_faces, total_faces, extent_*}."""
    d = dict(np.load(npz_path))
    V, F = d["verts"], d["faces"]
    depth = inputs.depth()
    H, W = depth.shape
    uv, z = project(V, reg, inputs)
    # 보이는 실루엣: 사진 depth 보다 뒤(캐비닛·벽 뒤로 가려지는 곳)는 빼고 마스크와 비교한다
    zb = zbuffer(uv, z, F, (H, W))
    sil = np.isfinite(zb) & ((depth <= 0) | (zb <= depth + TOL))
    iou = float((sil & mask).sum() / max((sil | mask).sum(), 1))

    ys, xs = np.nonzero(mask)
    r = max(int(round(DILATE_MIN * W / 1280)), int(DILATE_FRAC * max(np.ptp(xs), np.ptp(ys))))
    near = cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)) > 0
    ui, vi = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    inside = (z > 0) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    bad = np.zeros(len(V), bool)
    idx = np.nonzero(inside)[0]
    d_obs = depth[vi[idx], ui[idx]]
    bad[idx] = ~near[vi[idx], ui[idx]] & (d_obs > 0) & (z[idx] < d_obs - TOL)
    drop = bad[F].all(1)
    rep = {"applied": False, "iou": iou, "dilate_px": r, "removed_faces": int(drop.sum()), "total_faces": int(len(F)),
           "extent_before": np.ptp(V, 0).tolist()}

    if iou < MIN_IOU:
        rep["reason"] = f"메시 실루엣 IoU {iou:.2f} < {MIN_IOU}: pose 를 믿을 수 없다"
    elif drop.mean() > MAX_REMOVE:
        rep["reason"] = f"지울 면 {drop.mean() * 100:.0f}% > {MAX_REMOVE * 100:.0f}%: 정합이 틀린 것으로 본다"
    elif not drop.any():
        rep["reason"] = "지울 면 없음"
    else:
        rep["applied"], rep["reason"] = True, "applied"

    if vis_path is not None:
        img = inputs.rgb()[:, :, ::-1].copy()
        cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cs, -1, (0, 255, 0), 2)
        rm = silhouette(uv, F[drop], (H, W)) if drop.any() else np.zeros((H, W), bool)
        img[rm] = (0.4 * img[rm] + [0, 0, 150]).astype(np.uint8)
        after = (np.isfinite(zb2 := zbuffer(uv, z, F[~drop], (H, W))) & ((depth <= 0) | (zb2 <= depth + TOL))) \
            if rep["applied"] else sil

        def panel(s, title):
            p = np.full((H, W, 3), 255, np.uint8)
            p[s] = (60, 60, 60)
            p[mask & ~s] = (0, 200, 0)
            cv2.putText(p, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
            return p
        cv2.putText(img, f"IoU {iou:.2f}  remove {drop.sum()}/{len(F)}  {rep['reason']}"[:90], (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(vis_path, np.hstack([img, panel(sil, "before (green = mask not covered)"),
                                         panel(after, "after")]))

    if not rep["applied"]:
        return rep
    F = F[~drop]
    used = np.unique(F)
    remap = -np.ones(len(V), int)
    remap[used] = np.arange(len(used))
    d["verts"], d["faces"] = V[used], remap[F]
    if len(d["uvs"]):
        d["uvs"] = d["uvs"][used]
    if len(d["colors"]):
        d["colors"] = d["colors"][used]
    hull = ConvexHull(d["verts"])
    d["col_verts"], d["col_faces"] = d["verts"][hull.vertices], np.searchsorted(hull.vertices, hull.simplices)
    np.savez(npz_path, **d)
    rep["extent_after"] = np.ptp(d["verts"], 0).tolist()
    return rep
