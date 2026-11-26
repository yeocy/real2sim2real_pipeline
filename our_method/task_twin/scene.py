"""scene: SAM3D 에셋을 입력 카메라 월드에 놓고, 입력 사진에 맞춰 다듬고, 물리 안착, 입력 카메라로 렌더해 배경과 합성한다.

Isaac 을 띄우므로 파이프라인이 별도 프로세스로 부른다:
    python -m our_method.task_twin.scene --run_dir <run> --input_dir <inputs>

  1 배치    registration.pose_world (빌더 align 이 물체마다 정한 입력 월드 pose). 카메라/바닥을 다시 추정하지 않는다
  2 받침면  배경 단계의 받침면 평면(물체 둘레 RANSAC) 하나를 쓴다. 받침면 높이가 평면에서 SNAP_TOL 안인 물체는
            바닥을 평면에 붙인다 (물체별 받침 추정은 뒤 벽/기구 윗면이 섞여 수 cm 틀린다: 커피 머신 +5 cm).
            평면 아래에 보이지 않는 고정 판 하나를 깐다. 다른 복원 물체 위에 놓인 물체(빵 위 치즈)는 그 물체 위에,
            평면과 먼 물체는 자기 받침 높이에 작은 판을 깐다. --fixed 물체(목적지)는 고정한다
  3 정렬    씬 전체를 입력 카메라로 렌더해 물체마다 xy/yaw 를 입력 마스크·depth 에 맞춘다 (refine.py)
  4 안착    중력으로 steps. xy/yaw 가 허용치 넘게 움직이면 되돌리고 높이만 쓴다 (씬 재로드 없음: segfault 났다)
  5 정렬    안착 뒤 다시 맞추고, 짧게 한 번 더 안착시켜 물리적으로 성립하는지 본다
  6 렌더    입력 시점 rgb/depth/instance, 단계별 IoU. 배경 GS 가 있으면 GS 학습 시점마다 전경 레이어를 저장한다
            (scene/layers/<view>.npz) -> composite 단계가 GS 배경과 depth 로 합성
결과: scene/{scene.json, report.json, overlay_final.png, overlay_compare.png, render_rgb.png, render_depth.npy, layers/}
"""
import argparse
import functools
import json
import os
import sys

os.environ.setdefault("OMNIGIBSON_HEADLESS", "1")

# og.launch() 뒤에 PIL/cv2 를 처음 import 하면 Isaac 번들 PIL 과 섞여 죽는다. 먼저 import 한다
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch as th  # noqa: E402
from PIL import Image  # noqa: F401,E402
from scipy.spatial.transform import Rotation  # noqa: E402

from our_method.task_twin.common import TEST_DIR, Inputs, RunDir, draw_contours, dump, load_mask  # noqa: E402
from our_method.task_twin.assets import load_rows  # noqa: E402
from our_method.task_twin.refine import SceneMatcher  # noqa: E402
from our_method.utils.asset_pool import use_pool_usd  # noqa: E402

sys.path.insert(0, TEST_DIR)
from render_with_extrinsic import set_intensity, setup_mujoco_lighting  # noqa: E402

print = functools.partial(print, flush=True)  # noqa: A001  Isaac 이 죽어도 로그가 남게

SLAB_THICK = 0.05
SLAB_MARGIN = 0.6        # 받침판 = 물체들 xy 범위 + 이 여유 (m)
SNAP_TOL = 0.06          # 받침 높이가 평면에서 이 안이면 평면에 붙인다
LIFT = 0.002             # 안착 전 물체를 받침면에서 띄우는 높이


def np_(x):
    return x.detach().cpu().numpy() if isinstance(x, th.Tensor) else np.asarray(x)


def yaw_of(quat):
    m = Rotation.from_quat(quat).as_matrix()
    return float(np.arctan2(m[1, 0], m[0, 0]))


def support_plane(run, inputs):
    """배경 단계 받침면 (입력 카메라 opencv 좌표) -> 월드 (n, d): n.x + d = 0, n_z > 0. 없으면 None."""
    p = os.path.join(run.background, "background_info.json")
    if not os.path.exists(p):
        return None
    pl = json.load(open(p))["plane_cam_opencv"]
    T = inputs.T_world_cam()
    R = T[:3, :3] @ np.diag([1.0, -1.0, -1.0])            # opencv 카메라 -> 월드
    n_c = np.array(pl["normal"])
    n = R @ n_c
    x0 = R @ (-pl["c"] * n_c) + T[:3, 3]                  # 평면 위 한 점
    if n[2] < 0:
        n = -n
    return n, -float(n @ x0)


def plane_z(plane, xy):
    n, d = plane
    return float(-(d + n[0] * xy[0] + n[1] * xy[1]) / n[2])


def resting_on(rows, z_tol=0.01):
    """다른 복원 물체 위에 놓인 물체 -> 그 물체 (빵 위의 치즈). 받침 높이가 그 물체 바닥보다 높고 윗면 근처이며,
    xy 가 그 물체 범위 안이면 그 위에 놓인 것으로 본다."""
    out = {}
    for a in rows:
        pa = np.array(a["registration"]["pose_world"])[:3, 3]
        for b in rows:
            if b is a:
                continue
            pb, eb = np.array(b["registration"]["pose_world"])[:3, 3], np.array(b["extent"])
            sz = a["registration"]["support_z"]
            if pb[2] - eb[2] / 2 + z_tol < sz < pb[2] + eb[2] / 2 + z_tol \
                    and np.linalg.norm(pa[:2] - pb[:2]) < eb[:2].max() / 2:
                out[a["detection"]] = b["detection"]
    return out


def plan_supports(rows, plane):
    """물체마다 (바닥 높이, 받침 종류). 받침 종류: 'plane' | 'on:<key>' | 'own'."""
    on_top = resting_on(rows)
    plan = {}
    for r in rows:
        key, reg = r["detection"], r["registration"]
        xy = np.array(reg["pose_world"])[:2, 3]
        if key in on_top:
            plan[key] = (reg["support_z"], f"on:{on_top[key]}")
        elif plane is not None and abs(reg["support_z"] - plane_z(plane, xy)) < SNAP_TOL:
            plan[key] = (plane_z(plane, xy), "plane")
        else:
            plan[key] = (reg["support_z"], "own")
    return plan


def add_box(scene, PrimitiveObject, name, center, size):
    box = PrimitiveObject(name=name, primitive_type="Cube", fixed_base=True, visible=False, scale=list(size))
    scene.add_object(box)
    box.set_position_orientation(th.tensor(center, dtype=th.float), th.tensor([0, 0, 0, 1], dtype=th.float))
    return box


def setup_camera(og, inputs, n_warm=3):
    W, H = inputs.size
    K = inputs.K
    cam = og.sim.viewer_camera
    cam.image_width, cam.image_height = W, H
    h_ap = float(cam.horizontal_aperture)
    cam.focal_length = float(K[0, 0]) * h_ap / W
    # 세로 화각도 명시한다 (정사각형 픽셀). horizontal 만 바꾸면 세로가 이전 해상도 비율로 남을 수 있다
    cam.set_attribute("verticalAperture", h_ap * H / W * float(K[0, 0]) / float(K[1, 1]))
    cam.clipping_range = (0.01, 100.0)
    T = inputs.T_world_cam()
    cam.set_position_orientation(th.tensor(T[:3, 3], dtype=th.float),
                                 th.tensor(Rotation.from_matrix(T[:3, :3]).as_quat(), dtype=th.float))
    for m in ("depth_linear", "seg_semantic", "seg_instance"):   # seg_instance 는 seg_semantic 이 있어야 한다
        if m not in cam.modalities:
            cam.add_modality(m)
    for _ in range(n_warm):
        og.sim.render()
    return cam


def settle(og, matcher, keys, steps, xy_tol, yaw_tol_deg, tag):
    """중력 안착. 많이 움직인 물체는 xy/yaw 를 되돌리고 높이만 쓴다."""
    before = {k: matcher.pose(k) for k in keys}
    for k in keys:
        matcher.objects[k].keep_still()
    for _ in range(steps):
        og.sim.step()
    rep = {}
    for k in keys:
        (p0, q0), (p1, q1) = before[k], matcher.pose(k)
        dxy = float(np.linalg.norm(p1[:2] - p0[:2]))
        dyaw = float(np.degrees(abs((yaw_of(q1) - yaw_of(q0) + np.pi) % (2 * np.pi) - np.pi)))
        reverted = dxy > xy_tol or dyaw > yaw_tol_deg
        if reverted:
            matcher.set_pose(k, np.array([p0[0], p0[1], p1[2]]), q0)
        else:
            matcher.objects[k].keep_still()
        rep[k] = {"dxy_m": dxy, "dz_m": float(p1[2] - p0[2]), "dyaw_deg": dyaw, "reverted": reverted}
        print(f"[scene] {tag} {k:16s} dxy {dxy * 100:5.1f} cm  dz {(p1[2] - p0[2]) * 1000:+6.1f} mm  "
              f"dyaw {dyaw:5.1f} deg" + ("  -> xy/yaw 되돌림" if reverted else ""))
    return rep


def save_layers(og, cam, keys, inputs, views_json, out):
    """GS 학습 시점(views.json)마다 전경 레이어: rgb, depth(카메라 평면 거리), alpha(복원 물체 픽셀).
    배경 GS 와의 합성은 composite_layers.py (bgsplat env). GS 월드 = 입력 카메라 opencv 좌표라
    시점 pose(월드, opengl) = T_world_cam_gl @ Fl @ T_in_view_cv @ Fl (Fl = diag(1,-1,-1,1))."""
    Fl = np.diag([1.0, -1.0, -1.0, 1.0])
    T_in = inputs.T_world_cam()
    os.makedirs(out, exist_ok=True)
    for v in json.load(open(views_json))["views"]:
        T = T_in @ Fl @ np.array(v["T_in_view"]) @ Fl
        cam.set_position_orientation(th.tensor(T[:3, 3], dtype=th.float),
                                     th.tensor(Rotation.from_matrix(T[:3, :3]).as_quat(), dtype=th.float))
        for _ in range(30):
            og.sim.render()
        obs, info = cam.get_obs()
        rgb = np_(obs["rgb"])[:, :, :3]
        rgb = rgb if rgb.dtype == np.uint8 else (rgb * 255).astype(np.uint8)
        seg = np_(obs["seg_instance"]).astype(np.int64)
        names = {int(k): str(n) for k, n in info["seg_instance"].items()}
        alpha = np.isin(seg, [i for i, n in names.items() if n in keys])
        np.savez_compressed(os.path.join(out, f"{v['name']}.npz"), rgb=rgb, depth=np_(obs["depth_linear"]),
                            alpha=alpha, T_world_cam_gl=T)
        print(f"[scene] layer {v['name']:10s} fg {alpha.mean() * 100:.1f}%")


def save_overlay(path, in_rgb, rgb, imasks, rmasks, ious, title):
    ov = cv2.addWeighted(in_rgb, 0.5, rgb, 0.5, 0)
    ov = draw_contours(ov, imasks, colors={k: (0, 255, 0) for k in imasks})
    ov = draw_contours(ov, rmasks, labels={k: f"{k} {ious[k]:.2f}" for k in rmasks},
                       colors={k: (255, 60, 60) for k in rmasks})
    cv2.putText(ov, title, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(path, ov[:, :, ::-1])
    return ov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--input_dir", required=True)
    ap.add_argument("--fixed", default="", help="쉼표 구분. 고정(fixed_base)할 물체 key (목적지 물체)")
    ap.add_argument("--settle_steps", type=int, default=300)
    ap.add_argument("--xy_tol", type=float, default=0.02)
    ap.add_argument("--yaw_tol_deg", type=float, default=5.0)
    ap.add_argument("--refine_rounds", type=int, default=4, help="안착 전 정렬 라운드 (0 이면 끔)")
    ap.add_argument("--post_refine_rounds", type=int, default=2, help="안착 뒤 정렬 라운드 (0 이면 끔)")
    ap.add_argument("--dome", type=float, default=300.0)
    ap.add_argument("--key", type=float, default=1500.0)
    args = ap.parse_args()
    run, inputs = RunDir(args.run_dir), Inputs(os.path.abspath(args.input_dir))
    os.makedirs(run.scene, exist_ok=True)
    rows = load_rows(run.pool)
    assert rows, f"SAM3D 풀이 없다: {run.pool}"
    fixed = {k for k in args.fixed.split(",") if k}
    plane = support_plane(run, inputs)
    plan = plan_supports(rows, plane)
    if plane is not None:
        tilt = np.degrees(np.arccos(min(plane[0][2], 1.0)))
        print(f"[scene] 받침면 평면: 기울기 {tilt:.1f} deg" + ("  (기울어짐: 받침판은 수평으로 깐다)" if tilt > 3 else ""))

    import omnigibson as og
    from omnigibson.objects import DatasetObject, LightObject, PrimitiveObject
    from omnigibson.scenes import Scene

    og.launch()
    use_pool_usd(run.pool)
    scene = Scene(use_floor_plane=False, use_skybox=True)
    og.sim.import_scene(scene)
    T_cam = inputs.T_world_cam()

    objects, meta = {}, {}
    with og.sim.stopped():
        for r in rows:
            key, reg = r["detection"], r["registration"]
            Tw = np.array(reg["pose_world"])
            bottom, kind = plan[key]
            pos = Tw[:3, 3] + [0, 0, bottom - reg["support_z"] + LIFT]
            quat = Rotation.from_matrix(Tw[:3, :3]).as_quat()
            if kind == "plane" and plane is not None:
                # 받침면이 기울었으면 물체 위쪽(+z)을 평면 법선에 맞춘다 (바닥면이 평면에 붙게)
                tilt = Rotation.align_vectors([plane[0]], [[0, 0, 1]])[0]
                if tilt.magnitude() > np.radians(1.0):
                    quat = (tilt * Rotation.from_quat(quat)).as_quat()
            obj = DatasetObject(name=key, category=r["category"], model=r["model"], fixed_base=key in fixed)
            scene.add_object(obj)
            obj.set_position_orientation(th.tensor(pos, dtype=th.float), th.tensor(quat, dtype=th.float))
            objects[key] = obj
            meta[key] = {"row": r, "support": kind, "bottom_z": bottom, "snap_dz_m": bottom - reg["support_z"]}
            print(f"[scene] {key:16s} 받침 {kind:12s} 바닥 {bottom:.3f} m (정합 추정 {reg['support_z']:.3f}, "
                  f"{(bottom - reg['support_z']) * 100:+.1f} cm)" + ("  [고정]" if key in fixed else ""))
            if kind == "own":
                ext = np.array(r["extent"])
                add_box(scene, PrimitiveObject, f"support_{key}", [pos[0], pos[1], bottom - SLAB_THICK / 2],
                        [ext[0] * 1.5, ext[1] * 1.5, SLAB_THICK])
        on_plane = [k for k in objects if meta[k]["support"] == "plane"]
        if on_plane:
            xy = np.array([np.array(meta[k]["row"]["registration"]["pose_world"])[:2, 3] for k in on_plane])
            lo, hi = xy.min(0) - SLAB_MARGIN, xy.max(0) + SLAB_MARGIN
            c = (lo + hi) / 2
            add_box(scene, PrimitiveObject, "support_plane", [c[0], c[1], plane_z(plane, c) - SLAB_THICK / 2],
                    [hi[0] - lo[0], hi[1] - lo[1], SLAB_THICK])
        key_light = setup_mujoco_lighting(og, scene, LightObject, th.tensor(T_cam[:3, 3], dtype=th.float),
                                          th.tensor(Rotation.from_matrix(T_cam[:3, :3]).as_quat(), dtype=th.float))
    # 카메라(해상도, modality)는 시뮬레이션을 돌리기 전에 맞춘다. 멈춘 상태에서 annotator 를 붙이고 렌더하면 죽었다
    cam = setup_camera(og, inputs)
    og.sim.play()
    set_intensity(og, key_light, args.dome, args.key)
    for o in objects.values():
        o.keep_still()

    W, H = inputs.size
    imasks = {k: load_mask(run.mask_path(k), (H, W)) for k in objects}
    bg_depth_path = os.path.join(run.background, "background_depth.npy")
    bg_depth = np.load(bg_depth_path).astype(np.float64) if os.path.exists(bg_depth_path) else None
    matcher = SceneMatcher(og, cam, objects, imasks, inputs.depth(), bg_depth, input_rgb=inputs.rgb())
    in_rgb = inputs.rgb()
    keys = list(objects)
    movable = [k for k in keys if k not in fixed]
    report = {"supports": {k: {kk: v for kk, v in m.items() if kk != "row"} for k, m in meta.items()},
              "iou": {}, "refine": {}, "settle": {}}

    def snapshot(tag):
        s = matcher.scores()
        report["iou"][tag] = {k: round(v[1], 4) for k, v in s.items()}
        print(f"[scene] IoU {tag:14s} " + "  ".join(f"{k} {v[1]:.3f}" for k, v in s.items()))
        return s

    snapshot("initial")
    if args.refine_rounds:
        # 고정 물체(목적지)도 pose 는 맞춘다. 고정은 물리에서만이다
        report["refine"]["pre_settle"] = matcher.refine(keys, rounds=args.refine_rounds)
        snapshot("refined")
    report["settle"]["main"] = settle(og, matcher, movable, args.settle_steps, args.xy_tol, args.yaw_tol_deg,
                                      "settle")
    snapshot("settled")
    if args.post_refine_rounds and movable:
        report["refine"]["post_settle"] = matcher.refine(movable, rounds=args.post_refine_rounds, step_m=0.005,
                                                         step_deg=4.0, max_shift_m=0.03, max_yaw_deg=10.0,
                                                         flips=False)
        report["settle"]["check"] = settle(og, matcher, movable, args.settle_steps // 3, args.xy_tol,
                                           args.yaw_tol_deg, "check ")
    final = snapshot("final")

    # 최종 렌더, 합성
    for _ in range(30):
        og.sim.render()
    obs, info = cam.get_obs()
    rgb = np_(obs["rgb"])[:, :, :3]
    rgb = rgb if rgb.dtype == np.uint8 else (rgb * 255).astype(np.uint8)
    depth = np_(obs["depth_linear"]).astype(np.float32)
    rmasks = matcher.render_masks(np_(obs["seg_instance"]).astype(np.int64),
                                  {int(k): str(v) for k, v in info["seg_instance"].items()}, depth)
    overlay = save_overlay(os.path.join(run.scene, "overlay_final.png"), in_rgb, rgb, imasks, rmasks,
                           {k: v[1] for k, v in final.items()}, "final (green = input mask, red = render visible over background)")
    cv2.imwrite(os.path.join(run.scene, "render_rgb.png"), rgb[:, :, ::-1])
    np.save(os.path.join(run.scene, "render_depth.npy"), depth)
    cv2.imwrite(os.path.join(run.scene, "overlay_compare.png"), np.hstack([in_rgb, rgb, overlay])[:, :, ::-1])
    views_json = os.path.join(run.background, "gs", "views.json")
    if os.path.exists(views_json):
        save_layers(og, cam, keys, inputs, views_json, os.path.join(run.scene, "layers"))

    T_ref = {k: matcher.pose(k) for k in keys}
    dump(os.path.join(run.scene, "report.json"), report)
    dump(os.path.join(run.scene, "scene.json"), {
        "frame": "입력 camera_info.json 의 월드 (z-up). 물체 pose = 에셋 원점(AABB 중심), quat xyzw",
        "camera": inputs.info["camera"], "intrinsics": inputs.info["intrinsics"], "pool": run.pool,
        "support_plane": None if plane is None else {"normal": plane[0].tolist(), "d": plane[1]},
        "objects": {k: {"category": meta[k]["row"]["category"], "model": meta[k]["row"]["model"],
                        "position": T_ref[k][0].tolist(), "orientation": T_ref[k][1].tolist(),
                        "extent": meta[k]["row"]["extent"], "fixed": k in fixed, "support": meta[k]["support"],
                        "iou": final[k][1]}
                    for k in keys},
    })
    print(f"[scene] saved -> {run.scene}")
    og.shutdown()


if __name__ == "__main__":
    main()
