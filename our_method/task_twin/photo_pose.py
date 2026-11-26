"""photo_pose: 실제 사진으로 SAM3D 를 한 번 더 돌려, SAM3D 가 예측한 물체 pose 로 방향(yaw)을 정한다 (RoboSnap 방식).

SAM3D 는 메시와 함께 입력 카메라 기준 pose(rotation quat wxyz, translation, scale)를 낸다. 사진을 보고 학습된 모델이
정한 방향이라, 실루엣이 90 도마다 같은 상자형 기구(커피 머신)도 앞면을 맞힌다. RoboSnap 이 이 pose + ICP 를 쓴다.
메시 형태는 GPT 가 다시 그린 이미지로 만든 것(깨끗함)을 쓰고, 방향만 사진 SAM3D 에서 가져온다:
  1) 사진 + 마스크 -> SAM3D (sam3d_from_mask.sh, 드라이버가 pose_<name>.json 을 남긴다) -> assets/sam3d_photo/<key>/
  2) 사진 메시를 pose 로 카메라(OpenCV)에 놓는다 (RoboSnap run_sam3d_vggt_icp 와 같은 규약):
       p_zup = (v_glb * s) @ T_yup_to_zup^T,  p_cam = diag(-1,-1,1) (p_zup @ R_row + t)
     -> 월드 (camera_info). SAM3D 의 깊이 스케일은 실측과 조금 다르므로 회전만 쓴다.
  3) 바로 세운 GPT 메시를 yaw 로 돌려 가며 사진 메시와 겹쳐 본다 (둘 다 중심·크기 정규화, 양방향 chamfer) -> 최소 yaw.
기록: assets/sam3d_photo/<key>/{pose_*.json, mesh_*.glb, photo_pose.json}
"""
import json
import os
import sys

import numpy as np
import trimesh
from loguru import logger as log
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from our_method.task_twin.common import TEST_DIR

T_YUP_TO_ZUP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
N_POINTS = 4000
YAW_STEP = 5.0


def run_photo_sam3d(key, mask, inputs, out_dir, gpus="auto"):
    """사진 + 마스크로 SAM3D. 이미 결과가 있으면 다시 돌리지 않는다. 반환 (glb, pose json)."""
    glb = os.path.join(out_dir, f"mesh_scene_{key}_0.glb")
    pose = os.path.join(out_dir, f"pose_scene_{key}_0.json")
    if os.path.exists(glb) and os.path.exists(pose):
        return glb, pose
    os.makedirs(out_dir, exist_ok=True)
    img, m = os.path.join(out_dir, "scene.png"), os.path.join(out_dir, f"{key}.npy")
    import shutil
    shutil.copy(inputs.rgb_path, img)
    np.save(m, mask[None])
    sys.path.insert(0, TEST_DIR)
    from sam3d_asset_builder import SAM3D_FROM_MASK, _run_sam3d
    _run_sam3d([SAM3D_FROM_MASK, img, m, out_dir, key], {"gpus": gpus})
    if not (os.path.exists(glb) and os.path.exists(pose)):
        raise RuntimeError(f"[photo_pose] {key}: SAM3D 결과(pose) 없음 ({out_dir})")
    return glb, pose


def photo_mesh_world(glb, pose_path, inputs):
    """사진 SAM3D 메시를 pose 로 월드에 놓은 표면 점 (N,3)."""
    p = json.load(open(pose_path))
    q = np.asarray(p["rotation"]).reshape(-1)                # wxyz
    t = np.asarray(p["translation"]).reshape(3)
    s = np.asarray(p["scale"]).reshape(-1)
    R_row = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    mesh = trimesh.load(glb, force="mesh")
    pts = np.asarray(trimesh.sample.sample_surface(mesh, N_POINTS, seed=0)[0])
    p_cam = (((pts * s) @ T_YUP_TO_ZUP.T) @ R_row + t) * np.array([-1.0, -1.0, 1.0])     # OpenCV 카메라
    T = inputs.T_world_cam()
    R_cv = T[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    return p_cam @ R_cv.T + T[:3, 3]


def _normalize(P):
    c = (P.max(0) + P.min(0)) / 2
    Q = P - c
    return Q / (np.linalg.norm(np.ptp(Q, 0)) + 1e-9)


def yaw_from_photo(V, F, Pw):
    """바로 세운 메시(V, F: z-up, 로컬)를 z 축으로 돌려 사진 메시 점 Pw 와 가장 잘 겹치는 yaw (deg)와 chamfer 곡선."""
    src = np.asarray(trimesh.sample.sample_surface(trimesh.Trimesh(V, F, process=False), N_POINTS, seed=0)[0])
    tgt = _normalize(Pw)
    tree = cKDTree(tgt)
    yaws = np.arange(-180.0, 180.0, YAW_STEP)
    costs = []
    for y in yaws:
        S = _normalize(src @ Rotation.from_euler("z", y, degrees=True).as_matrix().T)
        costs.append(float(tree.query(S)[0].mean() + cKDTree(S).query(tgt)[0].mean()))
    i = int(np.argmin(costs))
    return float(yaws[i]), yaws.tolist(), costs


def orient_from_photo(objects, masks, inputs, run, gpus="auto"):
    """복원할 물체마다 사진 SAM3D pose 로 yaw (deg). mesh 단계(+ upright) 뒤의 npz 를 쓴다."""
    from our_method.task_twin.common import model_name
    out = {}
    for o in objects:
        k = o["key"]
        d = run.path("assets", "sam3d_photo", k)
        glb, pose = run_photo_sam3d(k, masks[k], inputs, d, gpus=gpus)
        Pw = photo_mesh_world(glb, pose, inputs)
        npz = np.load(os.path.join(run.pool, "_build", f"{model_name(k)}.npz"))
        V = npz["verts"] / (np.asarray(npz["align_scale"]) if "align_scale" in npz.files else 1.0)
        yaw, yaws, costs = yaw_from_photo(V, npz["faces"], Pw)
        json.dump({"yaw_deg": yaw, "yaws": yaws, "chamfer": costs, "photo_points_extent": np.ptp(Pw, 0).tolist()},
                  open(os.path.join(d, "photo_pose.json"), "w"), indent=1)
        srt = sorted(costs)
        log.info(f"[photo_pose] {k:16s} yaw {yaw:+.0f} deg (chamfer {srt[0]:.4f}, 다음 극소와 차 "
                 f"{srt[min(len(srt) - 1, 18)] - srt[0]:.4f})")
        out[k] = yaw
    return out
