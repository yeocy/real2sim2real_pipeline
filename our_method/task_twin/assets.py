"""assets: 복원할 물체만 SAM3D 로 만든다 (our_method_test/sam3d_asset_builder.py 를 그대로 쓴다).

[gpt_image: GPT 가 물체를 다시 그린 이미지를 SAM3D 입력으로] -> 빌더 단계 sam3d(마스크 -> GLB) -> mesh(실치수, 텍스처) -> [upright: 바닥면 수평] -> [orient: GPT 가 yaw 렌더 후보 중 사진과 같은 방향 선택] -> align(depth 정합으로 받침면 위
위치·축별 크기, 입력 카메라 render-and-compare 로 yaw. yaw 는 메시 앞면이 카메라를 보는 쪽 +-45 도에서만) -> [carve: 입력 depth 로 보아 빈 공간을 차지한 메시를 깎는다, carve.py] -> usd. retrieval 용 100장 렌더는 쓰지 않으므로 돌리지 않는다.
결과: assets/pool/sam3d_assets.json (행마다 detection = key, registration.pose_world = 입력 월드 기준 에셋 pose),
      assets/pool/og_dataset/objects/<category>/<model>/usd/, assets/pool/alignment.png
"""
import json
import os
import subprocess
import sys

import cv2
import numpy as np
import yaml
from loguru import logger as log

from our_method.task_twin.common import REPO, TEST_DIR, model_name, slug

BUILDER = os.path.join(TEST_DIR, "sam3d_asset_builder.py")
IMAGE_STEM = "scene"


def build_assets(objects, masks, inputs, run, title="", gpus="auto", sam3d_image=None, mass=0.3,
                 coacd_roles=("target",), carve=True, gpt_image=None, orient="photo", orient_window=15.0,
                 measure_scale=True):
    """objects: 복원할 task.json 물체들. masks: {key: bool HxW (입력 해상도)}. 반환: sam3d_assets.json 행 목록."""
    src = sam3d_image or inputs.rgb_path
    img = cv2.imread(src)
    h, w = img.shape[:2]
    mask_dir = os.path.join(run.sam3d_dir, "sam3", IMAGE_STEM)
    os.makedirs(mask_dir, exist_ok=True)
    img_path = os.path.join(run.sam3d_dir, f"{IMAGE_STEM}.png")
    cv2.imwrite(img_path, img)
    assets = []
    for o in objects:
        m = cv2.resize(masks[o["key"]].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        np.save(os.path.join(mask_dir, f"{o['key']}.npy"), m[None])
        a = {"instance": f"{o['key']}_0", "detection": o["key"], "category": slug(o["name"]),
             "model": model_name(o["key"]), "mass": mass}
        # yaw 기준: 메시 앞면(-y, SAM3D 입력 그림이 본 쪽)이 실제 카메라를 보는 방향. align 은 이 +-45 도에서만 찾는다
        # (상자형 기구는 실루엣이 90 도마다 같아서 전 범위를 찾으면 옆면이 앞으로 온다: 커피 머신 +96 deg)
        a["yaw_prior_deg"], a["yaw_window_deg"] = _camera_facing_yaw(masks[o["key"]], inputs), 45.0
        # 크기 정합 거리항의 clip 을 물체 크기에 비례하게 (큰 물체에서 고정 1.5 cm 면 포화돼 크기를 못 맞춘다)
        a["pc_clip_rel"] = 0.04
        if o["role"] in coacd_roles:
            # 목적지 물체(커피 머신, 그릇)는 볼록 껍질 하나로 만들면 오목한 곳(디스펜서 아래, 그릇 안)이 막혀
            # 거기 놓인 물체가 튀어 오른다 (CoffeeSetupMug: 머그 +4.9 cm). CoACD 볼록 분해로 만든다
            a["collision"] = "coacd"
        assets.append(a)
    obj_inputs = None
    if gpt_image and gpt_image.get("enabled"):
        obj_inputs = _gpt_inputs(objects, img, {a["detection"]: np.load(os.path.join(mask_dir, f"{a['detection']}.npy"))[0]
                                                for a in assets}, run, title, gpt_image)
    spec = {
        "pool": run.pool, "inputs": os.path.abspath(inputs.dir), "sam3d_dir": run.sam3d_dir,
        "image_stem": IMAGE_STEM, "title": title, "elevation": 40.0,
        "sam3d": {"image": img_path, "from_masks": True, "gpus": gpus, "object_inputs": obj_inputs},
        "depth_file": "camera_depth.npy", "link_categories": [], "assets": assets,
    }
    spec_path = os.path.join(run.sam3d_dir, "spec.yaml")
    with open(spec_path, "w") as f:
        yaml.safe_dump(spec, f, allow_unicode=True, sort_keys=False)
    log.info(f"[assets] SAM3D {len(assets)}개: {[a['category'] + '/' + a['model'] for a in assets]}")

    env = dict(os.environ, PYTHONPATH=REPO + os.pathsep + os.environ.get("PYTHONPATH", ""))

    def builder(stages):
        return subprocess.run([sys.executable, BUILDER, "--spec", spec_path, "--stages", stages], env=env).returncode

    ret = builder("sam3d,mesh")
    _upright(assets, run)           # 1) 바닥면을 수평으로 (roll/pitch)
    if orient:
        # 2) 방향. photo: 사진으로 SAM3D 를 한 번 더 돌려 그 pose 로 (RoboSnap 방식, photo_pose.py).
        #    gpt: yaw 를 돌린 렌더 중 사진과 같은 것을 GPT 가 고른다 (orient.py). align 은 그 방향 +-orient_window 안에서
        if orient == "gpt":
            from our_method.task_twin.orient import orient_objects
            yaws = orient_objects(objects, masks, inputs, run)
        else:
            from our_method.task_twin.photo_pose import orient_from_photo
            yaws = orient_from_photo(objects, masks, inputs, run, gpus=gpus)
        for a in assets:
            a["yaw_prior_deg"], a["yaw_window_deg"] = yaws[a["detection"]], orient_window
        with open(spec_path, "w") as f:
            yaml.safe_dump(spec, f, allow_unicode=True, sort_keys=False)
    ret = builder("align")           # 3) depth 정합: 받침면 위 위치, 축별 크기 (yaw 는 2) 의 범위 안)
    rows = load_rows(run.pool)
    if len(rows) != len(assets) or any("pose_world" not in (r.get("registration") or {}) for r in rows):
        raise RuntimeError(f"[assets] 빌더 실패 (sam3d/mesh/align, exit {ret})")
    if measure_scale:
        if orient:
            _refine_yaw(rows, masks, inputs, run, yaws, half_deg=orient_window * 0.75)   # 4) GPT 방향 +-15 도 안에서만
        _scale_from_observation(rows, masks, inputs, run)   # 5) 정해진 방향에서 사진으로 크기/위치
    if carve:
        _carve_all(rows, masks, inputs, run)
    ret = builder("usd")
    # Isaac 은 종료 때 segfault(139)를 내기도 한다. 산출물로 판단한다
    missing = [a["model"] for a in assets if not os.path.exists(usd_path(run.pool, a["category"], a["model"]))]
    if missing:
        raise RuntimeError(f"[assets] 빌더 실패 (usd, exit {ret}), 빠진 모델 {missing}")
    for r in rows:
        reg = r["registration"]
        log.info(f"[assets] {r['detection']:16s} extent {np.round(r['extent'], 3).tolist()} m  "
                 f"IoU {reg['terms']['iou']:.2f}  yaw {np.degrees(reg['yaw']):+.0f} deg")
    return rows


def _gpt_inputs(objects, img, masks, run, task, cfg):
    """GPT 로 물체를 다시 그려 SAM3D 입력으로 쓴다 (our_method/pipeline/gpt_image_inputs.py).
    사진의 물체는 가려지거나 작거나(1280x720 의 머그 3000 px) 뒤가 안 보여 SAM3D 가 형태를 추측한다
    (커피 머신: 드립 트레이가 빠지고 뒤에 블록). GPT 가 정체를 판단하고 gpt-image 가 가려짐 없는 3/4 뷰로 다시 그린
    후보 n 장 중 하나를 고른다. 크기/위치(mesh, align, carve)는 그대로 사진의 보이는 마스크와 depth 로 맞춘다.
    빌더 레이아웃 <sam3d_dir>/object_inputs/<key>/scene.png + <key>.npy. 입력이 바뀐 물체는 SAM3D GLB 를 지워 다시 만든다."""
    from our_method.pipeline.gpt_image_inputs import DEFAULTS
    from our_method.task_twin.gpt_redraw import VerifiedGPTImageInputs
    c = {**DEFAULTS, **cfg, "enabled": True}
    hints = {o["key"]: f"{o['name']} ({o['description']})" for o in objects}
    # 고른 그림이 사진 확대 크롭과 다르면 고칠 점을 넣어 다시 그린다 (gpt_redraw.py)
    gen = VerifiedGPTImageInputs(os.environ["OPENAI_API_KEY"], c, task, run.path("assets", "gpt_image"),
                                 max_rounds=cfg.get("max_rounds", 3))(img, masks, {k: "object" for k in masks}, hints)
    d = os.path.join(run.sam3d_dir, "object_inputs")
    tag_path = os.path.join(d, "inputs.json")
    prev = json.load(open(tag_path)) if os.path.exists(tag_path) else {}
    tags = {}
    for k in masks:
        tags[k] = f"{gen[k][2]['key']}:{gen[k][2]['best']}:{os.path.basename(gen[k][2]['image'])}" if k in gen else "photo"
        if prev.get(k, "photo") != tags[k]:
            glb = os.path.join(run.sam3d_dir, f"mesh_{IMAGE_STEM}_{k}_0.glb")
            if os.path.exists(glb):
                os.remove(glb)
                log.info(f"[assets] {k}: SAM3D 입력이 바뀌어 메시를 다시 만든다")
        od = os.path.join(d, k)
        if k in gen:
            os.makedirs(od, exist_ok=True)
            cv2.imwrite(os.path.join(od, f"{IMAGE_STEM}.png"), gen[k][0])
            np.save(os.path.join(od, f"{k}.npy"), gen[k][1][None])
            log.info(f"[assets] {k}: GPT 재생성 입력 '{gen[k][2].get('name')}' (후보 {gen[k][2]['best']}, "
                     f"사진 일치 점수 {gen[k][2].get('verify_score')}/10)")
        elif os.path.isdir(od):
            import shutil
            shutil.rmtree(od)
    os.makedirs(d, exist_ok=True)
    json.dump(tags, open(tag_path, "w"), indent=1)
    return d


def _upright(assets, run, max_tilt_deg=30.0):
    """메시를 세운다: 볼록 껍질의 안정 자세(trimesh stable poses) 중 지금 위(+z)에 가장 가까운 것의 바닥면이
    수평이 되도록 기울기(roll/pitch)만 돌린다. yaw 는 건드리지 않는다 (뒤 align 이 맞춘다).
    SAM3D 메시의 위쪽은 입력 이미지 카메라 기준이라 위에서 본 3/4 뷰(GPT 재생성)면 기울 수 있다.
    바닥 z=0, xy 중심 규약을 다시 맞추고 볼록 껍질 충돌체를 다시 만든다."""
    import trimesh
    from scipy.spatial import ConvexHull
    from scipy.spatial.transform import Rotation
    for a in assets:
        npz = os.path.join(run.pool, "_build", f"{a['model']}.npz")
        d = dict(np.load(npz))
        V = d["verts"]
        poses, _ = trimesh.poses.compute_stable_poses(trimesh.Trimesh(V, d["faces"], process=False), n_samples=1)
        ups = [np.linalg.inv(T[:3, :3]) @ np.array([0.0, 0.0, 1.0]) for T in poses]   # 메시에서 위가 될 방향
        tilts = [np.degrees(np.arccos(np.clip(u[2], -1, 1))) for u in ups]
        i = int(np.argmin(tilts))
        if tilts[i] < 0.5 or tilts[i] > max_tilt_deg:
            log.info(f"[assets] upright {a['detection']:16s} 기울기 {tilts[i]:.1f} deg -> 그대로")
            continue
        R = Rotation.align_vectors([[0, 0, 1]], [ups[i]])[0].as_matrix()
        V = V @ R.T
        V[:, :2] -= (V[:, :2].max(0) + V[:, :2].min(0)) / 2
        V[:, 2] -= V[:, 2].min()
        hull = ConvexHull(V)
        d["verts"], d["col_verts"] = V, V[hull.vertices]
        d["col_faces"] = np.searchsorted(hull.vertices, hull.simplices)
        np.savez(npz, **d)
        log.info(f"[assets] upright {a['detection']:16s} 기울기 {tilts[i]:.1f} deg 바로 세움")


def _refine_yaw(rows, masks, inputs, run, gpt_yaws, half_deg=15.0, step_deg=2.5):
    """GPT 가 고른 방향 +-half_deg 안에서 렌더 비교(실루엣/깊이/색)로 yaw 를 다듬는다. 메시 크기는 mesh 단계 그대로.
    빌더 align 의 미세 조정(Nelder-Mead, 크기 정합의 yaw 여유 +-20 도)은 범위를 벗어나 GPT 방향에서 멀어졌다
    (커피 머신: GPT 0 deg -> align -33 deg)."""
    import cv2
    from our_method.task_twin.orient import Orienter
    for r in rows:
        d = np.load(os.path.join(run.pool, "_build", f"{r['model']}.npz"))
        k = np.asarray(d["align_scale"]) if "align_scale" in d.files else np.ones(3)
        tex = str(d["tex"]) if "tex" in d.files else ""
        tex = cv2.imread(tex)[:, :, ::-1] if tex and os.path.exists(tex) else None
        o = Orienter(None, d["verts"] / k, d["faces"], d["uvs"] if len(d["uvs"]) else None, tex, inputs,
                     masks[r["detection"]])
        c = gpt_yaws[r["detection"]]
        cands = np.arange(c - half_deg, c + half_deg + 1e-6, step_deg)
        costs = [o.cost(np.radians(y)) for y in cands]
        y = float(cands[int(np.argmin(costs))])
        old = np.degrees(r["registration"]["yaw"])
        r["registration"]["yaw"] = float(np.radians(((y + 180) % 360) - 180))
        r["registration"]["yaw_source"] = f"gpt {c:+.0f} deg, render-compare +-{half_deg:.0f}"
        log.info(f"[assets] yaw   {r['detection']:16s} 시작 {c:+.0f} -> {y:+.1f} deg (align 은 {old:+.1f})")


def _scale_from_observation(rows, masks, inputs, run, front=(0.0, -1.0)):
    """방향(yaw)이 정해진 뒤, 사진 depth 점을 물체 좌표계로 돌려 크기와 위치를 직접 잰다.

    빌더 align 의 축별 크기 정합(표면 거리)은 생성 메시와 실물 형태가 조금만 달라도 크기를 엉뚱하게 줄였다
    (커피 머신: 사진 높이 0.465 m 를 0.30~0.37 m 로). 한 시점에서 믿을 수 있는 것만 쓴다:
      가로(물체 x) = 보이는 점의 x 폭 (p2..p98),  높이 = 점 z 의 p99 - 받침면,
      깊이(물체 y) = kx 의 0.8~1.6 배 후보마다 위치를 맞춰 렌더 비교 비용이 가장 낮은 것 (점의 y 폭은 부풀었다).
    위치: 렌더에서 보이는 면의 중심을 관측 점 중심에 맞춘다 (CropRenderer.center_xy).
    바닥 = 받침면 (빌더 추정과 물체 점 p1 중 낮은 것).
    yaw 는 align 결과 그대로 둔다."""
    from our_method.utils.sam3d_pose_alignment import asset_pose, backproject, drop_outliers
    from scipy.spatial import ConvexHull
    from scipy.spatial.transform import Rotation
    info, depth = inputs.info, inputs.depth()
    for r in rows:
        reg = r["registration"]
        mask = masks[r["detection"]]
        P = drop_outliers(backproject(depth, info, mask))
        R = Rotation.from_euler("z", reg["yaw"]).as_matrix()
        # 받침면: 둘레 띠 depth 중앙값(빌더 추정)은 뒤 벽이 섞이면 높게 나온다 (커피 머신 +5 cm). 물체 점의 가장
        # 낮은 높이(p1)가 더 낮으면 그것을 쓴다 (물체 바닥이 받침면에 닿아 있으므로)
        support = float(min(reg["support_z"], np.percentile(P[:, 2], 1)))
        Q = (P - [reg["t_place"][0], reg["t_place"][1], 0.0]) @ R          # 물체 좌표 (회전만)
        width = float(np.percentile(Q[:, 0], 98) - np.percentile(Q[:, 0], 2))
        height = float(np.percentile(P[:, 2], 99) - support)
        npz = os.path.join(run.pool, "_build", f"{r['model']}.npz")
        d = dict(np.load(npz))
        k_old = np.asarray(d.get("align_scale", np.ones(3)), dtype=np.float64)
        V0, C0 = d["verts"] / k_old, d["col_verts"] / k_old                  # mesh 단계 크기
        e0 = np.ptp(V0, 0)
        kx, kz = width / e0[0], height / e0[2]
        # 깊이(앞뒤): 보이는 점의 y 폭은 부풀었다 (커피 머신 0.58 m -> 메시가 실물보다 깊어 윗면 뒤끝이 화면에서
        # 74 px 위로). 메시 비율만 따르면(ky = kx) 이번엔 트레이가 덜 나왔다. 그래서 가로/높이는 고정하고
        # ky 후보마다 위치를 맞춰 렌더 비교 비용(가림 반영 실루엣 + 깊이 + 색)이 가장 낮은 것을 고른다
        depth_obs = float(np.percentile(Q[:, 1], 98) - np.percentile(Q[:, 1], 2))
        rd, t0 = _renderer(d, V0, support, inputs, mask)
        best = None
        for f in np.linspace(0.8, 1.6, 9):
            kk = np.array([kx, kx * f, kz])
            t = rd.center_xy(reg["yaw"], t0, iters=6, scale=kk)
            c = rd.score(rd.render(reg["yaw"], t, scale=kk))[0]
            if best is None or c < best[0]:
                best = (c, kk[1], t)
        ky, t_xy = float(best[1]), best[2][:2]
        k = np.array([kx, ky, kz])
        d["verts"], d["col_verts"], d["align_scale"] = V0 * k, C0 * k, k
        np.savez(npz, **d)
        e = np.ptp(d["verts"], 0)
        reg["t_place"] = [float(t_xy[0]), float(t_xy[1]), support]
        reg["support_z"] = support
        reg["scale"] = k.tolist()
        T_world, T_cam = asset_pose(d["verts"], reg["yaw"], reg["t_place"], info)
        reg["pose_world"], reg["pose_cam"] = T_world.tolist(), T_cam.tolist()
        r["extent"] = e.tolist()
        r["size_from"] = "observed_width_height_after_orient"
        log.info(f"[assets] scale {r['detection']:16s} 관측 가로 {width:.3f} m, 앞뒤 {depth_obs:.3f} m, 높이 {height:.3f} m -> "
                 f"배율 x{kx:.2f} y{ky:.2f} z{kz:.2f}, 크기 {np.round(e, 3).tolist()} m (align 은 "
                 f"{np.round(k_old, 2).tolist()})")
    with open(os.path.join(run.pool, "sam3d_assets.json"), "w") as f:
        json.dump(rows, f, indent=2)


def _renderer(d, V, support, inputs, mask):
    """V 메시로 CropRenderer 를 만들고 관측 중심/받침 높이를 채운다. 반환 (renderer, 초기 t)."""
    import cv2
    from our_method.utils.sam3d_pose_alignment import CropRenderer, backproject, drop_outliers
    tex = str(d["tex"]) if "tex" in d else ""
    tex = cv2.imread(tex)[:, :, ::-1] if tex and os.path.exists(tex) else None
    depth, info = inputs.depth(), inputs.info
    rd = CropRenderer(V, d["faces"], d["uvs"] if len(d["uvs"]) else None, tex, depth, info, inputs.rgb(), mask)
    P = drop_outliers(backproject(depth, info, mask))
    obs = rd.cam_pos + rd.dw * (rd.obs_depth / rd.fwd_len)[:, None]
    ov = rd.obs_mask & rd.obs_valid
    rd.obs_points_mean = obs[ov].mean(0) if ov.sum() > 10 else P.mean(0)
    rd.z_range = (support, support)
    return rd, np.array([np.median(P[:, 0]), np.median(P[:, 1]), support])


def _center_on_observation(d, yaw, support, inputs, mask):
    """CropRenderer.center_xy: 렌더에서 보이는 면의 중심이 관측 점(마스크 depth)의 중심에 오도록 xy 를 옮긴다."""
    import cv2
    from our_method.utils.sam3d_pose_alignment import CropRenderer, backproject, drop_outliers
    tex = str(d["tex"]) if "tex" in d else ""
    tex = cv2.imread(tex)[:, :, ::-1] if tex and os.path.exists(tex) else None
    depth, info = inputs.depth(), inputs.info
    rd = CropRenderer(d["verts"], d["faces"], d["uvs"] if len(d["uvs"]) else None, tex, depth, info, inputs.rgb(),
                      mask)
    P = drop_outliers(backproject(depth, info, mask))
    obs = rd.cam_pos + rd.dw * (rd.obs_depth / rd.fwd_len)[:, None]
    ov = rd.obs_mask & rd.obs_valid
    rd.obs_points_mean = obs[ov].mean(0) if ov.sum() > 10 else P.mean(0)
    rd.z_range = (support, support)
    t = rd.center_xy(yaw, np.array([np.median(P[:, 0]), np.median(P[:, 1]), support]), iters=6)
    return t[:2]


def _camera_facing_yaw(mask, inputs):
    """마스크 depth 점의 월드 xy 중앙값에서 카메라를 향하는 yaw (deg): R(yaw) @ (0, -1) 이 카메라 쪽."""
    from our_method.utils.sam3d_pose_alignment import backproject
    P = backproject(inputs.depth(), inputs.info, mask)
    to_cam = inputs.T_world_cam()[:2, 3] - np.median(P[:, :2], 0)
    return float(np.degrees(np.arctan2(to_cam[0], -to_cam[1])))


def _carve_all(rows, masks, inputs, run):
    """빈 공간을 차지한 메시를 깎고(carve.py), 바뀐 AABB 로 배치 pose(에셋 원점 = AABB 중심)와 크기를 고친다."""
    from our_method.task_twin.carve import carve_npz
    from our_method.utils.sam3d_pose_alignment import asset_pose
    info = inputs.info
    for r in rows:
        reg = r["registration"]
        npz = os.path.join(run.pool, "_build", f"{r['model']}.npz")
        rep = carve_npz(npz, reg, inputs, masks[r["detection"]],
                        vis_path=os.path.join(run.pool, f"carve_{r['detection']}.png"))
        r["carve"] = rep
        if not rep["applied"]:
            log.info(f"[assets] carve {r['detection']:16s} 안 깎음: {rep['reason']} "
                     f"(실루엣 IoU {rep['iou']:.2f}, 해당 면 {rep['removed_faces']}/{rep['total_faces']})")
            continue
        V = np.load(npz)["verts"]
        T_world, T_cam = asset_pose(V, reg["yaw"], reg["t_place"], info)
        reg["pose_world"], reg["pose_cam"] = T_world.tolist(), T_cam.tolist()
        r["extent"] = np.ptp(V, 0).tolist()
        log.info(f"[assets] carve {r['detection']:16s} 면 {rep['removed_faces']}/{rep['total_faces']} 지움 "
                 f"(실루엣 IoU {rep['iou']:.2f}), "
                 f"크기 {np.round(rep['extent_before'], 3).tolist()} -> {np.round(r['extent'], 3).tolist()} m")
    with open(os.path.join(run.pool, "sam3d_assets.json"), "w") as f:
        json.dump(rows, f, indent=2)


def load_rows(pool):
    p = os.path.join(pool, "sam3d_assets.json")
    return json.load(open(p)) if os.path.exists(p) else []


def usd_path(pool, category, model):
    return os.path.join(pool, "og_dataset", "objects", category, model, "usd", f"{model}.encrypted.usd")
