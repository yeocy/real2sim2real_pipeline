"""
background_layer.py — RoboSnap 식 배경 레이어(visual-only)를 만든다. 3DGS(Lyra/Marble) 대신 이미지 API inpainting + depth.

twin 씬은 Step 1.5 필터가 keep 한 물체만 시뮬레이터에 넣는다(테이블은 규칙 D0 으로 만들지 않는다).
그래서 배경 이미지는 "keep 물체만 지운 원본 사진" 이다. 테이블/벽은 배경에 남는다.

  1. 마스크: keep 물체들의 Step 1 마스크 합집합 + dilation
  2. inpainting: OpenAI 이미지 편집(gpt-image-*)으로 마스크 영역을 테이블/배경으로 채운다.
     API 는 이미지 전체를 다시 그리므로 마스크 밖은 원본 픽셀을 다시 붙인다 (경계는 feather).
  3. 배경 depth D_bg: 원본 depth 를 쓰고, 마스크 영역(물체가 가리던 곳)은 테이블 평면(RANSAC)과
     카메라 ray 의 교점으로 채운다 (RoLA 의 supported-plane ray casting).
  4. 출력 (<out>/): mask.png, background_rgb.png, background_depth.npy, background_depth.png,
     background_points.ply(배경 point cloud, 카메라 좌표계), inpaint_raw.png, background_overview.png

합성은 place_robot_from_extrinsic.py --background_dir <out> 이 한다:
  m = (alpha_fg > 0) & (D_fg <= D_bg),  I = m * I_fg + (1 - m) * I_bg        (RoboSnap eq. 3)

실행 (acdc env, OPENAI_API_KEY 필요):
  python background_layer.py --save_dir libero_twin_scene/04_... --input_dir inputs_libero_twin_scene/04_...
"""
import os
import io
import json
import base64
import argparse

import cv2
import numpy as np
from PIL import Image

PROMPT = ("Remove the objects inside the masked region ({objects}) and fill the region with exactly the "
          "surface that is underneath and behind them: continue the {support} texture, wood grain, color and "
          "lighting seamlessly from the surrounding area. Do not add any new objects, shadows of removed "
          "objects, or text. Keep everything outside the masked region unchanged. "
          "Completely fill every masked area with opaque background pixels. "
          "Do not leave transparent areas, solid black holes, or mask-shaped placeholders. "
          "Continue the wall and tabletop separately where each surface belongs.")


def keep_names(save_dir):
    flt = json.load(open(os.path.join(save_dir, "step_1_5_output", "object_filter.json")))
    if "decisions" not in flt:
        # 미리 만든 풀 모드(existing_pool): 풀에 있는 물체 + 그 풀의 조각 그룹 멤버(Step 3 이 떨어뜨리는 조각들)
        # erase: 에셋으로 만들지 않고 배경에서만 지우는 검출 (입력 사진에 찍힌 로봇)
        keep = list(flt.get("keep", [])) + list(flt.get("erase", []))
        dg = os.path.join(flt.get("existing_pool", ""), "drop_groups.json")
        if os.path.exists(dg):
            keep += [m for g in json.load(open(dg)) for m in g["members"] if m not in keep]
        return keep, []
    keep = [d["name"] for d in flt["decisions"] if d["decision"] == "keep"]
    support = [d["name"] for d in flt["decisions"] if d.get("rule") == "D0"]
    return keep, support


def load_mask(seg_dir, name, hw):
    m = cv2.imread(os.path.join(seg_dir, f"{name}_nonprojected_mask.png"), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(m, (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST) > 127


def inpaint(rgb, mask, prompt, model, api_key=None, reference_rgb=None):
    """OpenAI 이미지 편집. mask 의 투명(alpha=0) 픽셀이 편집 영역이다.
    model="lama" 면 API 없이 로컬 LaMa(simple-lama-inpainting, bgsplat env) 로 채운다 (프롬프트 무시)."""
    H, W = mask.shape
    if model == "lama":
        from simple_lama_inpainting import SimpleLama
        print(f"[bg] inpaint model=lama (local) size={W}x{H}")
        out = np.array(SimpleLama()(Image.fromarray(rgb), Image.fromarray(mask.astype(np.uint8) * 255)))
        return out[:H, :W]
    if model == 'gpt-image-2':
        import subprocess
        import sys
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory(prefix='augmentation_bg_') as temp:
            temp=Path(temp)
            Image.fromarray(rgb).save(temp/'input.png')
            (temp/'prompt.txt').write_text(prompt)
            output=temp/'changed.png'
            isolated_python=Path.home()/'.cache/prism-imagegen/bin/python'
            image_python=str(isolated_python) if isolated_python.exists() else sys.executable
            cmd=[image_python,str(Path.home()/'.codex/skills/.system/imagegen/scripts/image_gen.py'),
                 'edit','--model',model,'--image',str(temp/'input.png'),'--prompt-file',str(temp/'prompt.txt'),
                 '--size','1024x1024','--quality','medium','--out',str(output),'--no-augment']
            if reference_rgb is not None:
                Image.fromarray(reference_rgb).save(temp/'reference.png')
                cmd += ['--image',str(temp/'reference.png')]
            env=dict(os.environ)
            if api_key:env['OPENAI_API_KEY']=api_key
            subprocess.run(cmd,env=env,check=True)
            changed=np.array(Image.open(output).convert('RGB'))
            return cv2.resize(changed,(W,H),interpolation=cv2.INTER_CUBIC)
    from openai import OpenAI
    # 이미지 API 가 받는 크기는 1024x1024, 1536x1024, 1024x1536 뿐이다 (실측 카메라 1280x720 등).
    # 가장 가까운 비율로 늘려 보내고 결과를 원래 크기로 되돌린다 (늘렸다 되돌리므로 비율은 원본 그대로)
    sizes = [(1024, 1024), (1536, 1024), (1024, 1536)]
    aW, aH = min(sizes, key=lambda s: abs(np.log((s[0] / s[1]) / (W / H))))
    if (aW, aH) != (W, H):
        rgb = cv2.resize(rgb, (aW, aH), interpolation=cv2.INTER_CUBIC)
        mask = cv2.resize(mask.astype(np.uint8), (aW, aH), interpolation=cv2.INTER_NEAREST) > 0
    img_buf = io.BytesIO()
    Image.fromarray(rgb).save(img_buf, format="PNG")
    rgba = np.dstack([rgb, np.where(mask, 0, 255).astype(np.uint8)])
    mask_buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(mask_buf, format="PNG")
    img_buf.name, mask_buf.name = "image.png", "mask.png"
    img_buf.seek(0)
    mask_buf.seek(0)
    print(f"[bg] inpaint model={model} size={aW}x{aH} (원본 {W}x{H})")
    images = img_buf
    if reference_rgb is not None:
        ref_buf = io.BytesIO()
        ref_buf.name = "reference.png"
        Image.fromarray(reference_rgb).save(ref_buf, format="PNG")
        ref_buf.seek(0)
        images = [img_buf, ref_buf]
    r = OpenAI(api_key=api_key).images.edit(model=model, image=images, mask=mask_buf, prompt=prompt,
                             size=f"{aW}x{aH}", extra_body={"background": "opaque"}, n=1)
    edited = Image.open(io.BytesIO(base64.b64decode(r.data[0].b64_json)))
    if "A" in edited.getbands() and np.any(np.array(edited.getchannel("A")) < 255):
        raise ValueError("Background inpaint returned transparency; refusing black holes in the scene")
    out = np.array(edited.convert("RGB"))
    if out.shape[:2] != (H, W):
        out = cv2.resize(out, (W, H), interpolation=cv2.INTER_CUBIC)
    return out


PASTE_MODE = os.environ.get("BG_PASTE_MODE", "color_match")    # raw | color_match | poisson (예전 방식)


def paste_inpaint(raw, base, mask, feather=7):
    """API inpaint 결과 raw 의 mask 영역만 base 에 붙인다. API 는 이미지 전체 톤을 조금 바꾸므로 단순 alpha 합성은
    경계에 얼룩이 남는다. 마스크 덩어리마다 Poisson blending(seamlessClone)으로 경계 색을 base 에 맞춘다."""
    H, W = mask.shape
    if PASTE_MODE == "raw":
        # 물체 자리는 API 결과를 톤 보정 없이 그대로 쓰고 경계만 feather 로 섞는다
        mk = mask.astype(np.float32)
        a = np.maximum(cv2.GaussianBlur(mk, (0, 0), feather), mk)[..., None]
        return (a * raw + (1 - a) * base).round().astype(np.uint8)
    if PASTE_MODE == "color_match":
        # 마스크 둘레(고리)에서 API 결과와 원본의 채널별 밝기 비를 재서 결과 톤만 원본에 맞추고 feather 로 섞는다.
        # Poisson(seamlessClone)은 마스크 바로 바깥의 어두운 픽셀(검은 인덕션 가장자리, 그림자)을 안쪽 전체로 번지게 한다
        mk = mask.astype(np.uint8)
        ring = (cv2.dilate(mk, np.ones((31, 31), np.uint8)) - cv2.dilate(mk, np.ones((11, 11), np.uint8))).astype(bool)
        gain = (base[ring].astype(np.float64).mean(0) + 1) / (raw[ring].astype(np.float64).mean(0) + 1) if ring.any() \
            else np.ones(3)
        adj = np.clip(raw.astype(np.float64) * gain, 0, 255)
        a = cv2.GaussianBlur(mk.astype(np.float32), (0, 0), feather)[..., None]
        a = np.maximum(a, mk[..., None].astype(np.float32))
        return (a * adj + (1 - a) * base).round().astype(np.uint8)
    out = base.copy()
    n_cc, cc = cv2.connectedComponents(mask.astype(np.uint8))
    for i in range(1, n_cc):
        m = cv2.dilate((cc == i).astype(np.uint8), np.ones((3, 3), np.uint8)) * 255
        x, y, w, h = cv2.boundingRect(m)
        if x == 0 or y == 0 or x + w >= W or y + h >= H:   # 이미지 경계에 닿으면 seamlessClone 불가 -> alpha
            a = cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), feather)[..., None]
            a = np.maximum(a, (m > 0)[..., None].astype(np.float32))
            out = (a * raw + (1 - a) * out).round().astype(np.uint8)
            continue
        out = cv2.seamlessClone(raw, out, m, (x + w // 2, y + h // 2), cv2.NORMAL_CLONE)
    return out


def backproject(depth, K, ys, xs):
    z = depth[ys, xs]
    return np.stack([(xs - K[0, 2]) * z / K[0, 0], (ys - K[1, 2]) * z / K[1, 1], z], -1)


def ransac_plane(P, iters=500, thr=0.005, seed=0):
    rng = np.random.default_rng(seed)
    best, best_n = None, -1
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        inl = np.abs((P - a) @ n) < thr
        if inl.sum() > best_n:
            best, best_n = inl, inl.sum()
    Q = P[best]                                   # 최소제곱 정제
    ctr = Q.mean(0)
    n = np.linalg.svd(Q - ctr, full_matrices=False)[2][-1]
    return n, -n @ ctr, best.mean()


def save_ply(path, P, C):
    with open(path, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(P)}\n"
                 "property float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
        rec = np.empty(len(P), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
        rec["p"], rec["c"] = P, C
        f.write(rec.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save_dir", required=True, help="파이프라인 출력 폴더 (step_1_output, step_1_5_output)")
    ap.add_argument("--input_dir", required=True, help="camera_rgb.png, camera_depth.npy, camera_info.json")
    ap.add_argument("--out", default=None, help="기본: <save_dir>/background")
    ap.add_argument("--model", default="gpt-image-1.5")
    ap.add_argument("--dilation", type=int, default=9, help="마스크 dilation (px, 1024 기준)")
    ap.add_argument("--feather", type=int, default=7, help="원본 붙이기 경계 blur (px)")
    ap.add_argument("--force", action="store_true", help="inpaint_raw.png 가 있어도 API 를 다시 부른다")
    ap.add_argument("--background_image", default=None,
                    help="완성된 빈 배경 이미지. API 호출/부분 합성 없이 이 이미지를 쓰고 depth/점군을 생성")
    args = ap.parse_args()
    out = args.out or os.path.join(args.save_dir, "background")
    os.makedirs(out, exist_ok=True)

    rgb = np.array(Image.open(os.path.join(args.input_dir, "camera_rgb.png")).convert("RGB"))
    # 실측 depth 의 구멍을 채운 파일이 있으면 쓴다 (our_method/utils/depth_fill.py). 0 은 남은 구멍 (평면으로 채운다)
    # 배경은 OMNI-DC 예측을 버리지 않고 구멍을 전부 채운 depth (camera_depth_filled_full.npy) 를 먼저 쓴다.
    # (camera_depth_filled.npy 는 물체 크기 측정용으로 주변과 크게 다른 예측을 0 으로 남겨 먼 배경에 구멍이 많다)
    dfile = next((f for f in ("camera_depth_filled_full.npy", "camera_depth_filled.npy", "camera_depth.npy")
                  if os.path.exists(os.path.join(args.input_dir, f))))
    depth = np.load(os.path.join(args.input_dir, dfile))[..., 0].astype(np.float64)
    print(f"[bg] depth: {dfile}")
    K = np.array(json.load(open(os.path.join(args.input_dir, "camera_info.json")))["intrinsics"]["matrix"])
    H, W = depth.shape
    seg_dir = os.path.join(args.save_dir, "step_1_output", "segmented_objects")

    # 1. 마스크
    keep, support = keep_names(args.save_dir)
    obj = np.zeros((H, W), bool)
    for n in keep:
        obj |= load_mask(seg_dir, n, (H, W))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * args.dilation + 1,) * 2)
    mask = cv2.dilate(obj.astype(np.uint8), k) > 0
    cv2.imwrite(os.path.join(out, "mask.png"), mask.astype(np.uint8) * 255)
    print(f"[bg] keep={keep} support={support}  mask {mask.mean() * 100:.1f}% of image")

    # 2. inpainting (+ 마스크 밖 원본 복원)
    raw_path = os.path.join(out, "inpaint_raw.png")
    if args.background_image:
        raw = np.array(Image.open(args.background_image).convert("RGB"))
        if raw.shape[:2] != (H, W):
            raw = cv2.resize(raw, (W, H), interpolation=cv2.INTER_CUBIC)
        Image.fromarray(raw).save(raw_path)
        print(f"[bg] complete empty background: {args.background_image}")
    elif os.path.exists(raw_path) and not args.force:
        raw = np.array(Image.open(raw_path).convert("RGB"))
        print("[bg] inpaint_raw.png 재사용 (--force 로 다시 생성)")
    else:
        objects = ", ".join(sorted({n.rsplit("_", 1)[0].replace("_", " ") for n in keep}))
        sup = support[0].rsplit("_", 1)[0].replace("_", " ") if support else "table"
        prompt = PROMPT.format(objects=objects, support=sup)
        print(f"[bg] prompt: {prompt}")
        raw = inpaint(rgb, mask, prompt, args.model)
        Image.fromarray(raw).save(raw_path)
    check_rgb = cv2.resize(raw, (W, H), interpolation=cv2.INTER_CUBIC)
    missing = mask & (check_rgb.max(axis=-1) < 3)
    if missing.sum() > max(1000, int(mask.sum() * 0.02)):
        raise ValueError(f"Background still contains {missing.sum()} black placeholder pixels in removed-object regions")
    bg = raw if args.background_image else paste_inpaint(raw, rgb, mask, args.feather)
    Image.fromarray(bg).save(os.path.join(out, "background_rgb.png"))

    # 3. 배경 depth: 마스크 영역은 테이블 평면 ray casting
    sup_mask = np.zeros((H, W), bool)
    for n in support:
        sup_mask |= load_mask(seg_dir, n, (H, W))
    sup_mask &= ~cv2.dilate(mask.astype(np.uint8), k).astype(bool)
    if sup_mask.sum() < 2000:
        # 지지면(D0) 검출이 없으면(05, 06, 08) 물체 바로 둘레 띠를 지지면으로 본다 (물체가 놓인 면이 대부분)
        ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (81, 81))
        sup_mask = (cv2.dilate(mask.astype(np.uint8), ring) > 0) & ~cv2.dilate(mask.astype(np.uint8), k).astype(bool)
        print(f"[bg] 지지면 검출 없음 -> 물체 둘레 띠 {sup_mask.sum()} px 로 평면 추정")
    ys, xs = np.nonzero(sup_mask)
    sel = np.random.default_rng(0).choice(len(ys), min(len(ys), 50000), replace=False)
    ys, xs = ys[sel], xs[sel]
    nrm, c, inl = ransac_plane(backproject(depth, K, ys, xs))
    vs, us = np.nonzero(mask)
    rays = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones_like(us, float)], -1)
    z = -c / (rays @ nrm)
    d_bg = depth.copy()
    ok = z > 0
    d_bg[vs[ok], us[ok]] = z[ok]
    print(f"[bg] table plane n={nrm.round(4)} c={c:.4f} inlier={inl * 100:.1f}%  "
          f"filled {ok.sum()} px, depth change mean {np.abs(d_bg - depth)[mask].mean() * 100:.1f} cm")
    np.save(os.path.join(out, "background_depth.npy"), d_bg.astype(np.float32))
    dv = ((d_bg - d_bg.min()) / (d_bg.max() - d_bg.min()) * 255).astype(np.uint8)
    cv2.imwrite(os.path.join(out, "background_depth.png"), cv2.applyColorMap(255 - dv, cv2.COLORMAP_TURBO))

    # 배경 point cloud (카메라 좌표계, +z 전방) — 나중에 시점을 바꿀 때 메시/스플랫의 초기값
    yy, xx = np.mgrid[0:H:2, 0:W:2]
    P = backproject(d_bg, K, yy.ravel(), xx.ravel())
    save_ply(os.path.join(out, "background_points.ply"), P.astype(np.float32), bg[yy.ravel(), xx.ravel()])

    # overview
    vis = rgb.copy()
    vis[mask] = (0.5 * vis[mask] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
    tiles = [(vis, "input + mask"), (raw, "inpaint raw (API)"), (bg, "background_rgb"),
             (cv2.cvtColor(cv2.applyColorMap(255 - dv, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB), "D_bg")]
    row = []
    for im, t in tiles:
        im = cv2.resize(im, (512, 512)).copy()
        cv2.putText(im, t, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        row.append(im)
    Image.fromarray(np.hstack(row)).save(os.path.join(out, "background_overview.png"))
    json.dump({"keep": keep, "support": support, "model": args.model, "dilation": args.dilation,
               "plane_cam": {"normal": nrm.tolist(), "c": float(c), "inlier_ratio": float(inl)},
               "depth_convention": "planar z (m), same as camera_depth.npy"},
              open(os.path.join(out, "background_info.json"), "w"), indent=2)
    print(f"[bg] saved -> {out}")


if __name__ == "__main__":
    main()
