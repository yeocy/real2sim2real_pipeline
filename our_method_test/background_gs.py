"""
background_gs.py — 배경 레이어를 3D Gaussian Splatting 으로 복원한다 (RoboSnap visual layer, 생성형 world model 대체).

RoboSnap: inpaint 이미지 -> Marble/Lyra-2 (영상 생성) -> VIPE+DA3 -> 3DGS -> 입력 카메라 정렬.
여기서는 video diffusion 대신 이미지 API 로 "시점 생성" 을 한다 (render -> inpaint -> lift 반복):

  1. 초기화: background_rgb.png + background_depth.npy(D_bg) 로 픽셀마다 Gaussian (입력 카메라 좌표계 = GS 월드,
     OpenCV 규약 +x 오른쪽 +y 아래 +z 전방). 그래서 입력 카메라와의 정렬은 항등이다 (ICP 불필요).
  2. 시점 생성: 입력 카메라를 pivot(화면 중앙 테이블 점) 기준으로 zoom-out / orbit / zoom-in 한 시점들에서
     현재 GS 를 렌더 -> 빈 곳(alpha 낮음, disocclusion·화면 밖) 을 GPT image 로 inpaint ->
     mono depth(Depth-Anything-V2) 를 렌더 depth 에 affine(disparity) 정렬 -> 새 픽셀을 Gaussian 으로 추가.
  3. 최적화: 입력 시점 + 생성 시점 전부로 GS 최적화 (L1 + 입력 시점 depth).
  4. 출력 (<bg_dir>/gs/): background_gs.ply (표준 3DGS ply, GS 월드 = 입력 카메라 OpenCV 좌표계),
     views.json (생성 시점 pose, T_in_view OpenCV), views/ (시점별 render/hole/inpaint/target),
     train_views.png (학습 뒤 렌더 vs target), orbit.mp4 (학습 시점 사이를 도는 렌더).

씬 월드로 올리기: T_scene_gs = T_scene_cam_gl @ diag(1,-1,-1,1)  (scene_info["cam_pose"], RoboSnap 의 T_{F_M->W}).
합성은 composite_layers.py.

실행 (bgsplat env, OPENAI_API_KEY 필요):
  python background_gs.py --bg_dir libero_twin_scene/04_.../background --camera_info inputs_libero_twin_scene/04_.../camera_info.json
"""
import os
import sys
import json
import math
import argparse

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from gsplat import rasterization

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from background_layer import inpaint, paste_inpaint  # noqa: E402

C0 = 0.28209479177387814
DEV = "cuda"
VIEW_PROMPT = ("This image is a new camera view of the same indoor scene, rendered from a partial 3D reconstruction. "
               "The masked regions were not visible before and are missing. Fill them so they continue the "
               "surrounding surfaces and structures (table, floor, walls, furniture) with consistent perspective, "
               "texture and lighting. Do not add any new objects, people, or text. Keep everything outside the masked "
               "region unchanged.")


# ---------------------------------------------------------------------------- camera
def rot(axis, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def view_pose(pivot, yaw=0.0, pitch=0.0, dolly=0.0):
    """입력 카메라(원점, OpenCV) 를 pivot 기준으로 yaw(카메라 y축)/pitch(카메라 x축) 회전, dolly(+ 는 앞으로) 이동한
    카메라의 c2w (GS 월드 = 입력 카메라 좌표계)."""
    R = rot("y", yaw) @ rot("x", pitch)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = pivot - R @ pivot
    D = np.eye(4)
    D[2, 3] = dolly
    return T @ D


DEFAULT_VIEWS = [  # 가까운 것부터. 앞 시점이 채운 Gaussian 을 뒤 시점이 다시 쓴다
    ("zoom_out", dict(dolly=-0.30)),
    ("yaw_l10", dict(yaw=-10)), ("yaw_r10", dict(yaw=10)),
    ("pitch_u8", dict(pitch=8)), ("pitch_d8", dict(pitch=-8)),
    ("yaw_l20", dict(yaw=-20, dolly=-0.15)), ("yaw_r20", dict(yaw=20, dolly=-0.15)),
    ("zoom_in", dict(dolly=0.25)),
]


# ---------------------------------------------------------------------------- gaussians
class GS:
    def __init__(self):
        self.means = torch.zeros(0, 3, device=DEV)
        self.log_scales = torch.zeros(0, 3, device=DEV)
        self.quats = torch.zeros(0, 4, device=DEV)
        self.logit_op = torch.zeros(0, device=DEV)
        self.logit_rgb = torch.zeros(0, 3, device=DEV)

    def add(self, P, rgb, footprint):
        n = len(P)
        logit = lambda x: torch.log(x / (1 - x))
        self.means = torch.cat([self.means, torch.as_tensor(P, dtype=torch.float32, device=DEV)])
        s = torch.as_tensor(np.log(np.maximum(footprint, 1e-4)), dtype=torch.float32, device=DEV)
        self.log_scales = torch.cat([self.log_scales, s[:, None].repeat(1, 3)])
        q = torch.zeros(n, 4, device=DEV)
        q[:, 0] = 1
        self.quats = torch.cat([self.quats, q])
        self.logit_op = torch.cat([self.logit_op, torch.full((n,), float(logit(torch.tensor(0.95))), device=DEV)])
        c = torch.as_tensor(rgb / 255.0, dtype=torch.float32, device=DEV).clamp(0.02, 0.98)
        self.logit_rgb = torch.cat([self.logit_rgb, logit(c)])

    def params(self):
        return [self.means, self.log_scales, self.quats, self.logit_op, self.logit_rgb]

    def render(self, c2w, K, W, H):
        viewmat = torch.linalg.inv(torch.as_tensor(c2w, dtype=torch.float32, device=DEV))[None]
        Ks = torch.as_tensor(K, dtype=torch.float32, device=DEV)[None]
        out, alpha, _ = rasterization(self.means, F.normalize(self.quats, dim=-1), torch.exp(self.log_scales),
                                      torch.sigmoid(self.logit_op), torch.sigmoid(self.logit_rgb), viewmat, Ks,
                                      W, H, render_mode="RGB+ED", near_plane=0.05, far_plane=20.0)
        return out[0, ..., :3], out[0, ..., 3], alpha[0, ..., 0]   # rgb [H,W,3], depth [H,W], alpha [H,W]

    def save_ply(self, path, T=None):
        """표준 3DGS ply (f_dc, opacity logit, log scale, rot wxyz). T(4x4) 를 주면 그 좌표계로 옮겨 쓴다."""
        P = self.means.detach().cpu().numpy()
        q = F.normalize(self.quats.detach(), dim=-1).cpu().numpy()
        if T is not None:
            from scipy.spatial.transform import Rotation
            P = P @ T[:3, :3].T + T[:3, 3]
            r = Rotation.from_matrix(T[:3, :3]) * Rotation.from_quat(q[:, [1, 2, 3, 0]])
            q = r.as_quat()[:, [3, 0, 1, 2]]
        n = len(P)
        rgb = torch.sigmoid(self.logit_rgb.detach()).cpu().numpy()
        cols = {"x": P[:, 0], "y": P[:, 1], "z": P[:, 2], "nx": np.zeros(n), "ny": np.zeros(n), "nz": np.zeros(n),
                "f_dc_0": (rgb[:, 0] - 0.5) / C0, "f_dc_1": (rgb[:, 1] - 0.5) / C0, "f_dc_2": (rgb[:, 2] - 0.5) / C0,
                "opacity": self.logit_op.detach().cpu().numpy()}
        ls = self.log_scales.detach().cpu().numpy()
        for i in range(3):
            cols[f"scale_{i}"] = ls[:, i]
        for i in range(4):
            cols[f"rot_{i}"] = q[:, i]
        rec = np.empty(n, dtype=[(k, "<f4") for k in cols])
        for k, v in cols.items():
            rec[k] = v
        with open(path, "wb") as f:
            f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n).encode())
            f.write("".join(f"property float {k}\n" for k in cols).encode())
            f.write(b"end_header\n")
            f.write(rec.tobytes())


def lift(rgb, depth, valid, K, c2w, stride):
    """픽셀(valid, stride 간격) -> GS 월드 점, 색, footprint."""
    H, W = depth.shape
    yy, xx = np.mgrid[0:H:stride, 0:W:stride]
    sel = valid[yy, xx]
    ys, xs = yy[sel], xx[sel]
    z = depth[ys, xs]
    Pc = np.stack([(xs - K[0, 2]) * z / K[0, 0], (ys - K[1, 2]) * z / K[1, 1], z], -1)
    P = Pc @ c2w[:3, :3].T + c2w[:3, 3]
    return P, rgb[ys, xs], 0.6 * stride * z / K[0, 0]


def input_view_consistent(P, d0, K, margin=0.01):
    """입력 시점에서 보이는 표면은 D_bg 로 확정돼 있다. 새 점이 입력 카메라에 투영돼 D_bg 보다 앞에 오면
    (입력 사진에서 보였어야 할 점) 잘못 놓인 것이므로 버린다. 입력 화면 밖이거나 D_bg 뒤(가려진 곳)면 통과."""
    H, W = d0.shape
    z = P[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.round(K[0, 0] * P[:, 0] / z + K[0, 2]).astype(np.int64)
        v = np.round(K[1, 1] * P[:, 1] / z + K[1, 2]).astype(np.int64)
    inside = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    ok = np.ones(len(P), bool)
    ok[inside] = z[inside] >= d0[v[inside], u[inside]] - margin
    return ok


# ---------------------------------------------------------------------------- depth
_DA = None


def mono_disparity(rgb):
    global _DA
    if _DA is None:
        from transformers import pipeline
        _DA = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf", device=0)
    pred = _DA(Image.fromarray(rgb))["predicted_depth"]
    pred = pred[0] if pred.ndim == 3 else pred
    return cv2.resize(pred.float().cpu().numpy(), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)


def aligned_depth(rgb, d_render, known, hole, ring=40):
    """Depth-Anything 상대 disparity 를 렌더 depth 에 맞춘다: 1/d = a*disp + b (hole 주변 ring 의 known 픽셀로
    최소제곱, 이상치 제거 2회)."""
    disp = mono_disparity(rgb)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring + 1,) * 2)
    fit = known & (cv2.dilate(hole.astype(np.uint8), k) > 0)
    if fit.sum() < 500:
        fit = known
    x, y = disp[fit], 1.0 / d_render[fit]
    keep = np.ones_like(x, bool)
    for _ in range(3):
        A = np.stack([x[keep], np.ones(keep.sum())], -1)
        a, b = np.linalg.lstsq(A, y[keep], rcond=None)[0]
        r = np.abs(a * x + b - y)
        keep = r < max(np.percentile(r, 80), 1e-4)
    inv = np.clip(a * disp + b, 1 / 8.0, 1 / 0.15)
    err = np.median(np.abs(1 / inv[fit] - d_render[fit]))
    return 1.0 / inv, err


# ---------------------------------------------------------------------------- main
def to_np(t):
    return t.detach().cpu().numpy()


def u8(x):
    return (np.clip(x, 0, 1) * 255).round().astype(np.uint8)


def label(im, t):
    im = im.copy()
    cv2.putText(im, t, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(im, t, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 1, cv2.LINE_AA)
    return im


def train(gs, views, K, W, H, iters, d_in):
    for p in gs.params():
        p.requires_grad_(True)
    opt = torch.optim.Adam([
        {"params": [gs.means], "lr": 2e-4}, {"params": [gs.log_scales], "lr": 2e-3},
        {"params": [gs.quats], "lr": 1e-3}, {"params": [gs.logit_op], "lr": 3e-2},
        {"params": [gs.logit_rgb], "lr": 1e-2}])
    tgts = [torch.as_tensor(v["target"] / 255.0, dtype=torch.float32, device=DEV) for v in views]
    d_in = torch.as_tensor(d_in, dtype=torch.float32, device=DEV)
    rng = np.random.default_rng(0)
    max_ls = gs.log_scales.detach().clone() + math.log(4.0)
    for it in range(iters):
        i = 0 if rng.random() < 0.3 else int(rng.integers(len(views)))   # 입력 시점 30%
        rgb, dep, alpha = gs.render(views[i]["c2w"], K, W, H)
        loss = (rgb - tgts[i]).abs().mean() + 0.1 * (1 - alpha).mean()
        if i == 0:
            # 실측 depth 의 빈 픽셀(0/NaN)은 뺀다. 0 으로 나누면 loss 가 NaN 이 되어 그 픽셀의 Gaussian 이 망가진다.
            ok = torch.isfinite(d_in) & (d_in > 1e-3)
            if ok.any():
                loss = loss + 0.2 * ((dep[ok] - d_in[ok]).abs() / d_in[ok]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():   # 길게 늘어난 sheet 방지: 초기 footprint 의 4배까지만
            gs.log_scales.copy_(torch.minimum(gs.log_scales, max_ls))
        if it % 200 == 0 or it == iters - 1:
            print(f"[gs] iter {it:5d} view {views[i]['name']:9s} loss {loss.item():.4f}  N={len(gs.means)}")
    for p in gs.params():
        p.requires_grad_(False)


def psnr(a, b):
    return float(10 * np.log10(1.0 / max(np.mean((a.astype(np.float64) / 255 - b.astype(np.float64) / 255) ** 2),
                                         1e-10)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bg_dir", required=True, help="background_layer.py 출력 (background_rgb.png, background_depth.npy)")
    ap.add_argument("--camera_info", required=True)
    ap.add_argument("--out", default=None, help="기본: <bg_dir>/gs")
    ap.add_argument("--model", default="gpt-image-1.5")
    ap.add_argument("--stride", type=int, default=2, help="Gaussian 초기화 픽셀 간격")
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--hole_alpha", type=float, default=0.6)
    ap.add_argument("--min_hole", type=float, default=0.002, help="이보다 작은 hole 비율이면 inpaint 생략")
    ap.add_argument("--force", action="store_true", help="저장된 inpaint 결과가 있어도 API 를 다시 부른다")
    args = ap.parse_args()
    out = args.out or os.path.join(args.bg_dir, "gs")
    # A full-scene runner may reach this stage while an independent background job
    # is still working. Serialize those calls to avoid duplicate paid inpainting.
    import fcntl
    os.makedirs(out, exist_ok=True)
    generation_lock = open(os.path.join(out, ".generation.lock"), "a")
    fcntl.flock(generation_lock, fcntl.LOCK_EX)
    if not args.force and all(os.path.exists(os.path.join(out, name)) for name in
                              ("background_gs.ply", "views.json", "report.json", "train_views.png")):
        print(f"[gs] completed background already available -> {out}")
        return
    vdir = os.path.join(out, "views")
    os.makedirs(vdir, exist_ok=True)

    ci = json.load(open(args.camera_info))
    K = np.array(ci["intrinsics"]["matrix"], dtype=np.float64)
    W, H = ci["intrinsics"]["image_width"], ci["intrinsics"]["image_height"]
    rgb0 = np.array(Image.open(os.path.join(args.bg_dir, "background_rgb.png")).convert("RGB"))
    d0 = np.load(os.path.join(args.bg_dir, "background_depth.npy")).astype(np.float64)
    pivot = np.array([0.0, 0.0, float(np.median(d0[H // 2 - 8:H // 2 + 8, W // 2 - 8:W // 2 + 8]))])
    print(f"[gs] pivot (입력 카메라 좌표계) = {pivot.round(3)}")

    # 1. 초기화
    gs = GS()
    gs.add(*lift(rgb0, d0, np.isfinite(d0) & (d0 > 0), K, np.eye(4), args.stride))
    views = [{"name": "input", "c2w": np.eye(4), "target": rgb0}]
    print(f"[gs] init N={len(gs.means)}")

    # 2. 시점 생성: render -> hole inpaint -> lift
    for name, kw in DEFAULT_VIEWS:
        c2w = view_pose(pivot, **kw)
        with torch.no_grad():
            r, d, a = (to_np(x) for x in gs.render(c2w, K, W, H))
        ren = u8(r)
        hole = a < args.hole_alpha
        hole = cv2.morphologyEx(hole.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        hole = cv2.dilate(hole.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        known = (a > 0.95) & ~hole
        frac = hole.mean()
        Image.fromarray(ren).save(os.path.join(vdir, f"{name}_render.png"))
        cv2.imwrite(os.path.join(vdir, f"{name}_hole.png"), hole.astype(np.uint8) * 255)
        if frac < args.min_hole:
            print(f"[gs] view {name}: hole {frac * 100:.2f}% -> inpaint 생략")
            target = ren
        else:
            raw_path = os.path.join(vdir, f"{name}_inpaint_raw.png")
            if os.path.exists(raw_path) and not args.force:
                raw = np.array(Image.open(raw_path).convert("RGB"))
            else:
                base = ren.copy()
                base[hole] = 0
                raw = inpaint(base, hole, VIEW_PROMPT, args.model)
                Image.fromarray(raw).save(raw_path)
            target = paste_inpaint(raw, ren, hole)
            dz, err = aligned_depth(target, np.where(known, d, 1.0), known, hole)
            P, C, fp = lift(target, dz, hole, K, c2w, args.stride)
            ok = input_view_consistent(P, d0, K)
            gs.add(P[ok], C[ok], fp[ok])
            print(f"[gs] view {name}: hole {frac * 100:.1f}% -> inpaint, depth 정렬 오차(median) "
                  f"{err * 100:.1f} cm, +{ok.sum()} Gaussians (입력 시점 z-test 로 {(~ok).sum()} 버림)")
        Image.fromarray(target).save(os.path.join(vdir, f"{name}_target.png"))
        views.append({"name": name, "c2w": c2w, "target": target, "hole_frac": float(frac)})

    # 3. 최적화
    train(gs, views, K, W, H, args.iters, d0)

    # 4. 저장
    gs.save_ply(os.path.join(out, "background_gs.ply"))
    json.dump({"frame": "GS world = input camera, OpenCV (+x right, +y down, +z forward), m",
               "K": K.tolist(), "width": W, "height": H, "pivot": pivot.tolist(), "model": args.model,
               "n_gaussians": len(gs.means),
               "views": [{"name": v["name"], "T_in_view": v["c2w"].tolist(), "hole_frac": v.get("hole_frac", 0.0)}
                         for v in views]},
              open(os.path.join(out, "views.json"), "w"), indent=2)
    rows, report = [], {}
    with torch.no_grad():
        for v in views:
            r, d, a = (to_np(x) for x in gs.render(v["c2w"], K, W, H))
            report[v["name"]] = psnr(u8(r), v["target"])
            row = [label(cv2.resize(v["target"], (384, 384)), f"{v['name']} target"),
                   label(cv2.resize(u8(r), (384, 384)), f"GS {report[v['name']]:.1f}dB")]
            rows.append(np.hstack(row))
        pairs = [np.hstack(rows[i:i + 3]) if len(rows[i:i + 3]) == 3 else
                 np.hstack(rows[i:i + 3] + [np.zeros_like(rows[0])] * (3 - len(rows[i:i + 3])))
                 for i in range(0, len(rows), 3)]
        Image.fromarray(np.vstack(pairs)).save(os.path.join(out, "train_views.png"))
        # 학습 시점 사이를 도는 궤적 (yaw -20 -> 20, pitch 사인)
        import imageio
        frames = []
        for t in np.linspace(0, 1, 90):
            c2w = view_pose(pivot, yaw=-20 + 40 * t, pitch=6 * math.sin(2 * math.pi * t), dolly=-0.15)
            frames.append(cv2.resize(u8(to_np(gs.render(c2w, K, W, H)[0])), (512, 512)))
        imageio.mimsave(os.path.join(out, "orbit.mp4"), frames + frames[::-1], fps=30)
    json.dump({"psnr_vs_target": report}, open(os.path.join(out, "report.json"), "w"), indent=2)
    print(f"[gs] PSNR(학습 뒤 렌더 vs target): {json.dumps({k: round(v, 1) for k, v in report.items()})}")
    print(f"[gs] saved -> {out}")


if __name__ == "__main__":
    main()
