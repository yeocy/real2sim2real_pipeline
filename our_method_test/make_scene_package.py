"""
make_scene_package.py — 결과 폴더(libero_twin_scene/NN_*)를 남에게 줄 수 있는 씬 패키지(zip)로 만든다.

받는 사람은 zip 을 풀고 `python load_scene.py` 만 돌리면 씬(물체 + 로봇 + 카메라)이 뜬다. airlab_twin 저장소,
SAM3D, GPT 는 필요 없고 OmniGibson 만 있으면 된다. 단계별 결과(Step 1~3, GS 배경)는 pipeline/ 에 기록용으로 넣는다
(SAM3D 원본 GLB/PLY 는 넣지 않는다).

  python make_scene_package.py                       # libero_twin_scene 의 완료된 태스크 전부
  python make_scene_package.py --tasks 07 08
  python make_scene_package.py --root libero_twin_scene --out libero_twin_scene/packages

패키지 (zip 하나 = 태스크 하나):
  <task>/README.md, load_scene.py, scene.json
  <task>/assets/<category>/<model>/usd/<model>.usd + textures/   (평문 USD, 텍스처 상대경로)
  <task>/preview/   compare.png(원본|twin+로봇|겹침), twin_with_robot.png, overview.png, overlay_refine_after.png
  <task>/inputs/    입력 카메라 사진/깊이/camera_info.json (로봇 포함 원본 사진 포함)
  <task>/raw/       파이프라인 원본 scene_0_info.json, task_info.json, sam3d_assets.json
  <task>/pipeline/  step_1_output, step_1_5_output, step_2_output, step_3_output, background(GS), robot_extrinsic(_bg)
"""
import os
import json
import glob
import shutil
import argparse
import zipfile

import numpy as np
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(HERE, "scene_package")
PIPELINE_DIRS = ["step_1_output", "step_1_5_output", "step_2_output", "step_3_output",
                 "background", "robot_extrinsic", "robot_extrinsic_bg", "scene_render", "scene_bg", "input_review"]


def pose_mat(pos, quat_xyzw):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(quat_xyzw).as_matrix()
    T[:3, 3] = pos
    return T


def _arr(a, fmt):
    return ", ".join(fmt % tuple(r) if np.ndim(r) else fmt % r for r in a)


def write_background_usda(mesh_dir, dst_dir):
    """background_mesh.py 의 배경 메시(parts.npz + tex_<view>.png, 씬 월드 좌표)를 USD(usda)로 쓴다.

    배경 GS 의 색은 사진의 조명이 이미 들어간 값이라 시뮬레이터 조명으로 다시 음영을 주면 어두워진다. 그래서
    재질은 텍스처를 emissive 로 내고 diffuse 는 검정으로 둔다 (조명과 무관하게 GS 색 그대로 보인다).
    시각 전용이다 (충돌 없음). 텍스처는 ./textures/ 상대경로.
    """
    parts = np.load(os.path.join(mesh_dir, "parts.npz"))
    names = [str(n) for n in parts["names"]]
    os.makedirs(os.path.join(dst_dir, "textures"), exist_ok=True)
    lines = ['#usda 1.0', '(', '    defaultPrim = "Background"', '    metersPerUnit = 1', '    upAxis = "Z"', ')',
             '', 'def Xform "Background"', '{']
    for n in names:
        P, F, uv = parts[f"{n}_verts"], parts[f"{n}_faces"], parts[f"{n}_uvs"]
        shutil.copy2(os.path.join(mesh_dir, f"tex_{n}.png"), os.path.join(dst_dir, "textures", f"tex_{n}.png"))
        lines += [
            f'    def Mesh "part_{n}" (prepend apiSchemas = ["MaterialBindingAPI"])', '    {',
            '        uniform bool doubleSided = 1',
            '        uniform token subdivisionScheme = "none"',
            f'        int[] faceVertexCounts = [{", ".join(["3"] * len(F))}]',
            f'        int[] faceVertexIndices = [{", ".join(map(str, F.reshape(-1).tolist()))}]',
            f'        point3f[] points = [{_arr(P, "(%.5f, %.5f, %.5f)")}]',
            f'        texCoord2f[] primvars:st = [{_arr(uv, "(%.5f, %.5f)")}] (interpolation = "vertex")',
            f'        rel material:binding = </Background/Looks/mat_{n}>',
            '    }']
    lines += ['    def Scope "Looks"', '    {']
    for n in names:
        m = f"/Background/Looks/mat_{n}"
        lines += [
            f'        def Material "mat_{n}"', '        {',
            f'            token outputs:surface.connect = <{m}/Surface.outputs:surface>',
            '            def Shader "Surface"', '            {',
            '                uniform token info:id = "UsdPreviewSurface"',
            '                color3f inputs:diffuseColor = (0, 0, 0)',
            f'                color3f inputs:emissiveColor.connect = <{m}/Tex.outputs:rgb>',
            '                float inputs:roughness = 1', '                float inputs:metallic = 0',
            '                token outputs:surface', '            }',
            '            def Shader "Tex"', '            {',
            '                uniform token info:id = "UsdUVTexture"',
            f'                asset inputs:file = @./textures/tex_{n}.png@',
            '                token inputs:sourceColorSpace = "sRGB"',
            f'                float2 inputs:st.connect = <{m}/ST.outputs:result>',
            '                float3 outputs:rgb', '            }',
            '            def Shader "ST"', '            {',
            '                uniform token info:id = "UsdPrimvarReader_float2"',
            '                token inputs:varname = "st"',
            '                float2 outputs:result', '            }',
            '        }']
    lines += ['    }', '}', '']
    open(os.path.join(dst_dir, "background.usda"), "w").write("\n".join(lines))
    return sum(len(parts[f"{n}_faces"]) for n in names)


def build(task_dir, out_root):
    name = os.path.basename(task_dir.rstrip("/"))
    scene_dir = os.path.join(task_dir, "step_3_output", "scene_0")
    si = json.load(open(os.path.join(scene_dir, "scene_0_info.json")))
    ti = json.load(open(os.path.join(scene_dir, "task_info.json")))
    pool = os.path.join(task_dir, "sam3d_pool", "og_dataset", "objects")
    dst = os.path.join(out_root, name)
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(dst)
    from write_libero_info import write_libero_info, dataset_intrinsics
    libero_info = write_libero_info(os.path.join(task_dir, "inputs"), task_dir)
    if libero_info:
        shutil.copy2(libero_info, os.path.join(dst, "LIBERO.json"))

    # 물체: tf_from_cam(입력 카메라 기준) -> 월드 pose. USD 와 텍스처만 복사한다
    T_wc = pose_mat(*si["cam_pose"])
    objects = []
    for n, o in si["objects"].items():
        src = os.path.join(pool, o["category"], o["model"], "usd")
        rel = os.path.join("assets", o["category"], o["model"], "usd")
        if not os.path.isdir(os.path.join(dst, rel)):
            os.makedirs(os.path.join(dst, rel))
            shutil.copy2(os.path.join(src, f"{o['model']}.usd"), os.path.join(dst, rel))
            if os.path.isdir(os.path.join(src, "textures")):
                shutil.copytree(os.path.join(src, "textures"), os.path.join(dst, rel, "textures"))
        T = T_wc @ np.array(o["tf_from_cam"])
        objects.append({"name": n, "category": o["category"], "model": o["model"],
                        "usd": os.path.join(rel, f"{o['model']}.usd"),
                        "position": T[:3, 3].tolist(),
                        "quaternion_xyzw": Rotation.from_matrix(T[:3, :3]).as_quat().tolist(),
                        "scale": list(np.asarray(o["scale"], dtype=float).tolist()),
                        "bbox_extent": o.get("bbox_extent")})
        if o.get("pose_preservation"):
            objects[-1]["pose_preservation"] = o["pose_preservation"]
    # 배경 (twin + GS 배경): background_mesh.py 가 만든 배경 메시가 있으면 시각 전용 USD 로 넣는다
    background = None
    mesh_dir = os.path.join(task_dir, "background", "gs", "mesh")
    if os.path.exists(os.path.join(mesh_dir, "parts.npz")):
        nf = write_background_usda(mesh_dir, os.path.join(dst, "assets", "background"))
        background = {"usd": os.path.join("assets", "background", "background.usda"),
                      "source": "background 3DGS (background_gs.py) converted to textured mesh (background_mesh.py)",
                      "faces": int(nf)}
    spec = {
        "task": name,
        "language_instruction": ti.get("language_instruction"),
        "frame": "twin scene world frame, z-up, meters. Object pose = USD origin (mesh AABB center), xyzw",
        "objects": objects,
        "background": background,
        "robot": ti.get("robot"),
        "camera": ti.get("camera"),
    }
    if spec["camera"] and libero_info:
        with open(os.path.join(task_dir, "inputs", "camera_info.json")) as f:
            intr = dataset_intrinsics(json.load(f))
        spec["camera"] = dict(spec["camera"], image_width=256, image_height=256,
                              intrinsics=intr)
    json.dump(spec, open(os.path.join(dst, "scene.json"), "w"), indent=2, ensure_ascii=False)
    shutil.copy2(os.path.join(TEMPLATE, "load_scene.py"), dst)
    readme = open(os.path.join(TEMPLATE, "README.md")).read()
    objs = "\n".join(f"| {o['name']} | {o['category']} | {' x '.join(f'{v:.3f}' for v in (o['bbox_extent'] or []))} |"
                     for o in objects)
    open(os.path.join(dst, "README.md"), "w").write(
        readme.replace("{TASK}", name).replace("{LANGUAGE}", spec["language_instruction"] or "")
        .replace("{OBJECTS}", objs))

    # 확인용 그림, 입력, 원본 메타데이터
    os.makedirs(os.path.join(dst, "preview"))
    for src, fn in [(os.path.join(task_dir, "robot_extrinsic", "compare.png"), "compare.png"),
                    (os.path.join(task_dir, "robot_extrinsic", "twin_with_robot.png"), "twin_with_robot.png"),
                    (os.path.join(task_dir, "sam3d_pool", "overview.png"), "overview.png"),
                    (os.path.join(scene_dir, "overlay_refine", "after.png"), "overlay_refine_after.png"),
                    (os.path.join(task_dir, "robot_extrinsic_bg", "composite", "composite_input.png"),
                     "twin_robot_gs_bg.png"),
                    (os.path.join(task_dir, "scene_render", "twin.png"), "twin.png"),
                    (os.path.join(task_dir, "color_match", "before.png"), "color_match_before.png"),
                    (os.path.join(task_dir, "color_match", "after.png"), "color_match_after.png"),
                    (os.path.join(task_dir, "scene_bg", "composite", "composite_input.png"),
                     "twin_gs_bg.png")]:
        if os.path.exists(src):
            if fn == "overlay_refine_after.png" and os.path.exists(os.path.join(task_dir, "color_match", "report.json")):
                report_file = os.path.join(scene_dir, "overlay_refine", "report.json")
                corrected = os.path.exists(report_file) and json.load(open(report_file)).get("color_corrected_previews", False)
                if not corrected:
                    fn = "overlay_refine_before_color_match.png"
            shutil.copy2(src, os.path.join(dst, "preview", fn))
    if os.path.isdir(os.path.join(task_dir, "inputs")):
        shutil.copytree(os.path.join(task_dir, "inputs"), os.path.join(dst, "inputs"),
                        ignore=shutil.ignore_patterns("LIBERO.txt"))
    os.makedirs(os.path.join(dst, "raw"))
    for src in [os.path.join(scene_dir, "scene_0_info.json"), os.path.join(scene_dir, "task_info.json"),
                os.path.join(task_dir, "sam3d_pool", "sam3d_assets.json"),
                os.path.join(task_dir, "color_match", "report.json")]:
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(dst, "raw"))

    # 파이프라인 단계별 결과 그대로 (Step 1 검출/마스크, 1.5 필터, 2 매칭, 3 배치, GS 배경, 로봇 배치/합성).
    # 씬을 띄우는 데는 필요 없고 기록/분석용이다. 안의 json 에 적힌 경로는 원래 생성한 컴퓨터 기준이다
    for sub in PIPELINE_DIRS:
        if os.path.isdir(os.path.join(task_dir, sub)):
            shutil.copytree(os.path.join(task_dir, sub), os.path.join(dst, "pipeline", sub))

    zpath = dst + ".zip"
    # Publish atomically so existing deliveries (and hard-linked archives) stay intact.
    temporary_zip = zpath + ".partial"
    with zipfile.ZipFile(temporary_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(dst):
            for f in files:
                p = os.path.join(root, f)
                z.write(p, os.path.relpath(p, out_root))
    os.replace(temporary_zip, zpath)
    shutil.rmtree(dst)
    print(f"[package] {name}: 물체 {len(objects)}개, 배경 {'O' if background else 'X'} -> {zpath} ({os.path.getsize(zpath) / 1e6:.1f} MB)")
    return zpath


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(HERE, "libero_twin_scene"))
    ap.add_argument("--out", default=os.path.join(HERE, "libero_twin_scene/packages"))
    ap.add_argument("--tasks", nargs="*", help="태스크 번호 (예: 07 08). 없으면 완료된 태스크 전부")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for d in sorted(glob.glob(os.path.join(args.root, "[0-9][0-9]_*"))):
        if not os.path.isdir(d) or (args.tasks and os.path.basename(d)[:2] not in args.tasks):
            continue
        if not os.path.exists(os.path.join(d, "step_3_output", "scene_0", "task_info.json")):
            print(f"[package] 건너뜀 (씬/로봇 배치 미완료): {os.path.basename(d)}")
            continue
        build(d, args.out)


if __name__ == "__main__":
    main()
