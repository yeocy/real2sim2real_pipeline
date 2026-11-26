"""
view_twin_bg.py — twin 씬 + 로봇 + 배경 메시(background_mesh.py)를 OmniGibson GUI 로 띄운다.

배경은 시각 전용(충돌 없음) 메시이고, 사진 색이 조명에 상관없이 보이도록 emissive 텍스처 재질(UsdPreviewSurface)을 쓴다.
테이블 높이에 있는 흰 바닥 평면은 보이지 않게만 하고 충돌은 남긴다 (물체가 그 위에 놓여 있다).
카메라는 원본 LIBERO 카메라 시점에서 시작한다. 뷰포트에서 마우스로 돌려 본다. 창을 닫거나 Ctrl+C 로 끝낸다.

실행 (acdc env, PYTHONPATH 에 airlab_twin, 디스플레이 필요):
  python view_twin_bg.py --task_dir libero_twin_scene/00_... --input_dir inputs_libero_twin_scene/00_...
"""
import os
import sys
import json
import math
import argparse

import cv2  # noqa: F401  (og.launch() 전에 import: Isaac 번들 PIL 충돌 방지)
import numpy as np
import torch as th
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from our_method.utils.asset_pool import use_pool_usd  # noqa: E402


def mat(pose):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(pose["orientation"]).as_matrix()
    T[:3, 3] = pose["position"]
    return T


def add_background(stage, mesh_dir, emissive=1.0):
    from pxr import Usd, UsdGeom, UsdShade, Sdf, Gf, Vt
    d = np.load(os.path.join(mesh_dir, "parts.npz"))
    root = "/World/background"
    UsdGeom.Xform.Define(stage, root)
    for name in d["names"]:
        name = str(name)
        P, F, uv = d[f"{name}_verts"], d[f"{name}_faces"], d[f"{name}_uvs"]
        mesh = UsdGeom.Mesh.Define(stage, f"{root}/{name}")
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(P.astype(np.float32)))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(F)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(F.reshape(-1).astype(np.int32)))
        mesh.CreateDoubleSidedAttr(True)
        mesh.CreateSubdivisionSchemeAttr("none")
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                                     UsdGeom.Tokens.vertex)
        st.Set(Vt.Vec2fArray.FromNumpy(uv.astype(np.float32)))
        # emissive 텍스처: 조명/그림자와 무관하게 사진 색 그대로
        mpath = f"{root}/Looks/{name}"
        mat_ = UsdShade.Material.Define(stage, mpath)
        sh = UsdShade.Shader.Define(stage, f"{mpath}/surface")
        sh.CreateIdAttr("UsdPreviewSurface")
        tex = UsdShade.Shader.Define(stage, f"{mpath}/tex")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(os.path.join(mesh_dir, f"tex_{name}.png"))
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        rd = UsdShade.Shader.Define(stage, f"{mpath}/st")
        rd.CreateIdAttr("UsdPrimvarReader_float2")
        rd.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), "result")
        tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(emissive, emissive, emissive, 1))
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
        sh.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
        sh.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
        sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
        mat_.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat_)
        print(f"[view] background part {name}: {len(P)} verts, {len(F)} faces")


def hide_floor_visual(stage):
    from pxr import UsdGeom
    prim = stage.GetPrimAtPath("/World/ground_plane")   # og.sim.add_ground_plane 의 경로. 보이지 않게만 (충돌 유지)
    if prim.IsValid():
        UsdGeom.Imageable(prim).MakeInvisible()
    print(f"[view] 바닥 평면 숨김: {prim.IsValid()} (충돌은 유지)")


def snapshot(cam, out, cam_pos, cam_quat):
    """원본 카메라 시점과 pivot(시선 1.3 m 앞) 기준 좌우 15도 시점을 찍어 저장한 뒤 원본 시점으로 되돌린다."""
    import omnigibson as og
    from PIL import Image
    os.makedirs(out, exist_ok=True)
    R0 = Rotation.from_quat(cam_quat)
    p0 = np.array(cam_pos)
    pivot = p0 + R0.apply([0, 0, -1.3])                      # opengl: -z 전방
    up = np.array([0, 0, 1.0])
    for name, yaw in [("view_input", 0), ("view_left15", -15), ("view_right15", 15)]:
        Rz = Rotation.from_rotvec(np.radians(yaw) * up)
        p = pivot + Rz.apply(p0 - pivot)
        q = (Rz * R0).as_quat()
        cam.set_position_orientation(th.tensor(p, dtype=th.float), th.tensor(q, dtype=th.float))
        for _ in range(60):
            og.sim.render()
        rgb = cam.get_obs()[0]["rgb"][:, :, :3].cpu().numpy()
        Image.fromarray(rgb if rgb.dtype == np.uint8 else (rgb * 255).astype(np.uint8)).save(
            os.path.join(out, f"{name}.png"))
    cam.set_position_orientation(th.tensor(cam_pos, dtype=th.float), th.tensor(cam_quat, dtype=th.float))
    print(f"[view] snapshot -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task_dir", required=True, help="libero_twin_scene/<NN>_...")
    ap.add_argument("--input_dir", required=True, help="inputs_libero_twin_scene/<NN>_...")
    ap.add_argument("--scene_info", default=None, help="Augmentation 씬 JSON. 생략하면 task_dir의 원본 씬")
    ap.add_argument("--no_robot", action="store_true")
    ap.add_argument("--emissive", type=float, default=1.0)
    ap.add_argument("--snapshot_dir", default=None, help="주면 원본 시점 + 좌우 15도 시점 렌더를 저장한다 (확인용)")
    args = ap.parse_args()
    td = os.path.abspath(args.task_dir)
    scene_info = json.load(open(args.scene_info or os.path.join(td, "step_3_output", "scene_0", "scene_0_info.json")))
    ci = json.load(open(os.path.join(args.input_dir, "camera_info.json")))
    rp = json.load(open(os.path.join(args.input_dir, "robot_pose.json")))

    import omnigibson as og
    from omnigibson.robots import FrankaPanda
    from our_method.utils.physics_settle import load_scene

    og.launch()
    use_pool_usd(scene_info.get("asset_pool_root") or os.path.join(td, "sam3d_pool"))
    scene = load_scene(scene_info, "static", [])
    cam_pos, cam_quat = scene_info["cam_pose"]
    T_scene_cam = mat({"position": cam_pos, "orientation": cam_quat})
    robot = None
    if not args.no_robot:
        T = T_scene_cam @ np.linalg.inv(mat(rp["camera"])) @ mat(rp["robot0_link0"])
        with og.sim.stopped():
            robot = FrankaPanda(name="robot0", fixed_base=True, obs_modalities=[])
            scene.add_object(robot)
    og.sim.play()
    if robot is not None:
        robot.set_position_orientation(th.tensor(T[:3, 3], dtype=th.float),
                                       th.tensor(Rotation.from_matrix(T[:3, :3]).as_quat(), dtype=th.float))
        j = rp["joints"]
        arm = [j[f"robot0_joint{i}"] for i in range(1, 8)]
        fingers = [abs(j.get("gripper0_finger_joint1", 0.04)), abs(j.get("gripper0_finger_joint2", 0.04))]
        names = robot.arm_joint_names[robot.default_arm] + robot.finger_joint_names[robot.default_arm]
        idx = [list(robot.joints).index(n) for n in names]
        robot.set_joint_positions(th.tensor(arm + fingers, dtype=th.float), indices=th.tensor(idx))

    stage = og.sim.stage
    if not scene_info.get("background_mesh_dir"):
        add_background(stage, os.path.join(td, "background", "gs", "mesh"), args.emissive)
    hide_floor_visual(stage)

    cam = og.sim.viewer_camera
    fovy = ci["intrinsics"].get("fovy_deg", 45.0)
    cam.horizontal_aperture = 2 * cam.focal_length * math.tan(math.radians(fovy) / 2)
    cam.set_position_orientation(th.tensor(cam_pos, dtype=th.float), th.tensor(cam_quat, dtype=th.float))
    if args.snapshot_dir:
        snapshot(cam, args.snapshot_dir, cam_pos, cam_quat)
    print("[view] 준비 완료. 뷰포트에서 마우스로 카메라를 움직여 본다 (창을 닫으면 끝).")
    try:
        while og.app.is_running():
            og.sim.render()
    except KeyboardInterrupt:
        pass
    og.shutdown()


if __name__ == "__main__":
    main()
