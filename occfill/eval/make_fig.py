"""
Verification figure: per case, input / manual-mask result (비교 기준) / automatic result (★, photo + depth + camera only),
colour and depth, plus the automatic occlusion judgement. Reads the outputs of verify_previous.py / verify_auto.py.
python eval/make_fig.py <previous_paths.json> <work_dir> <out.png> [--font <ttc>]
"""
import json
import os
import sys

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

P = {k: os.path.expanduser(v) for k, v in json.load(open(sys.argv[1])).items()}
WORK, OUT = os.path.abspath(sys.argv[2]), sys.argv[3]
FONT = sys.argv[sys.argv.index("--font") + 1] if "--font" in sys.argv else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FB = FONT.replace("Regular", "Bold")
f = lambda s, b=False: ImageFont.truetype(FB if b and os.path.exists(FB) else FONT, s, index=1 if FONT.endswith(".ttc") else 0)
GREEN = (0, 160, 60)
J = lambda *a: os.path.join(*a)
L = lambda p: np.array(Image.open(p).convert("RGB"))
M = lambda p: np.array(Image.open(p)) > 127
va = json.load(open(J(WORK, "verify_auto.json")))
vp = json.load(open(J(WORK, "verify_previous.json")))
turbo = matplotlib.colormaps["turbo"]
inp = P["inputs_kist_twin_full"]
rows = []
for case, tname, label, occ_txt in (("case_A_induction", "induction", "인덕션", "냄비"), ("case_B_bowl", "bowl", "그릇", "라면")):
    e = va["kist_team_step1_live"][case]
    man, auto = J(WORK, f"manual_{case}", "objects", tname), J(WORK, "auto_kist_team_step1_live", "objects", e["matched_object"])
    am = M(J(man, "amodal_mask.png")) | M(J(man, "filled_depth_mask.png"))
    ys, xs = np.nonzero(am)
    c = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    h = int(max(np.ptp(ys), np.ptp(xs)) * 0.75) + 20
    cr = lambda a: a[max(c[0] - h, 0):c[0] + h, max(c[1] - h, 0):c[1] + h]
    dm, da = np.load(J(man, "depth_filled.npy")), np.load(J(auto, "depth_filled.npy"))
    lo, hi = np.percentile(cr(dm), [2, 98])
    dv = lambda d: (turbo(np.clip((cr(d) - lo) / (hi - lo + 1e-9), 0, 1))[..., :3] * 255).astype(np.uint8)
    fv = e.get("fill_vs_manual", {})
    occ = ", ".join(f"{n} {s:.0%}" for n, s in e["occluders"])
    rows.append((f"{label}\n(가린 것: {occ_txt})", [
        ("입력", "plain", cr(L(J(inp, "camera_rgb.png"))), []),
        ("수동 마스크 (비교 기준)", "base", cr(L(J(man, "rgb_filled.png"))), [("이전 결과와 동일" if vp[case]["rgb"]["max_abs"] == 0 else
                                                                         f"이전 결과와 최대 {vp[case]['rgb']['max_abs']}/255 차이", False)]),
        ("★ 자동 (사진+깊이만)", "ours", cr(L(J(auto, "rgb_filled.png"))), [(f"완성 윤곽 IoU(수동 대비) {fv.get('amodal_iou', float('nan')):.2f}", True),
                                                                        (f"색 PSNR(수동 대비) {fv.get('rgb_psnr_db_on_union_hole', float('nan')):.1f} dB", True)]),
        ("수동: 깊이", "base", dv(dm), []),
        ("★ 자동: 깊이", "ours", dv(da), [(f"깊이 RMSE(수동 대비) {fv.get('depth_rmse_cm_on_union_hole', float('nan')):.1f} cm", True)]),
        ("자동 판단", "text", None, [(f"대상: {e['matched_object']}", False), (f"가림: {'예' if e['occluded'] else '아니오'}", True),
                                   (f"가린 물체: {occ}", True), (f"잘림: {'예' if e['truncated'] else '아니오'}", False)])]))
rb = va["robot_scene1"]
A, B2 = J(P["robot_removal"], "A"), J(P["robot_removal"], "B2")
man, auto = J(WORK, "manual_robot_clickmask", "scene"), J(WORK, "auto_robot_team_step1", "scene")
model = M(J(A, "gt", "robot_mask_model.png"))
ys, xs = np.nonzero(model)
cr = lambda a: a[max(ys.min() - 40, 0):ys.max() + 40, max(xs.min() - 40, 0):xs.max() + 40]
dm, da, gd = np.load(J(man, "depth_filled.npy")), np.load(J(auto, "depth_filled.npy")), np.load(J(A, "gt", "depth.npy"))
lo, hi = np.percentile(cr(gd), [2, 98])
dv = lambda d: (turbo(np.clip((cr(d) - lo) / (hi - lo), 0, 1))[..., :3] * 255).astype(np.uint8)
kj = rb["ketchup_judgement"]
rows.append(("로봇 지우기\n장면 1", [
    ("입력", "plain", cr(L(J(B2, "run", "input", "camera_rgb_with_robot.png"))), []),
    ("수동 클릭 마스크 (비교 기준)", "base", cr(L(J(man, "rgb_filled.png"))), [(f"정답 대비 PSNR {rb['manual_click_vs_gt']['robot_psnr_db']:.1f} dB", False)]),
    ("★ 자동: --remove \"robot arm\"", "ours", cr(L(J(auto, "rgb_filled.png"))), [(f"정답 대비 PSNR {rb['auto_vs_gt']['robot_psnr_db']:.1f} dB", True),
                                                                              (f"지울 영역 IoU(수동 대비) {rb['removal_iou_vs_manual_click']:.3f}", True)]),
    ("수동: 깊이 (OMNI-DC)", "base", dv(dm), [(f"정답 대비 RMSE {rb['manual_click_vs_gt']['robot_depth_rmse_cm']:.1f} cm", False)]),
    ("★ 자동: 깊이 (OMNI-DC)", "ours", dv(da), [(f"정답 대비 RMSE {rb['auto_vs_gt']['robot_depth_rmse_cm']:.1f} cm", True)]),
    ("자동 판단", "text", None, [(f"대상: {rb['ketchup_object']}", False), (f"가림: {'예' if kj['occluded'] else '아니오'}", True),
                               ("가린 물체: " + ", ".join(f"{o['name']} {o['ring_share']:.0%}" for o in kj["occluders"]), True),
                               (f"잘림: {'예' if kj['truncated'] else '아니오'}", False)])]))
T, left, gap, th, nl = 300, 150, 12, 34, 3
W = left + 6 * (T + gap) + 10
foot = ["비교 기준 = 같은 모듈에 수동 마스크를 준 결과 (이전 실험 결과와 같은 값). ★ = 같은 모듈을 사진+깊이+카메라만으로 실행 (팀 Step 1 코드로 마스크)",
        "판단 규칙: 물체 마스크 바깥 5 px 띠에서 물체보다 1 cm 이상 앞인 픽셀 → 그 픽셀을 덮은 마스크가 가린 물체 (덮은 마스크가 없으면 unknown)",
        "★ 초록 = 자동 실행 (우리 모듈 기본)  /  (비교 기준) = 수동 마스크"]
H = 10 + len(rows) * (th + T + nl * 24 + 20) + 28 * len(foot) + 10
cv = Image.new("RGB", (W, H), "white")
dw = ImageDraw.Draw(cv)
for r, (rn, cols) in enumerate(rows):
    y0 = 10 + r * (th + T + nl * 24 + 20)
    dw.multiline_text((left // 2, y0 + th + T // 2), rn, font=f(19, True), fill="black", anchor="mm", align="center")
    for k, (title, role, a, notes) in enumerate(cols):
        x = left + k * (T + gap)
        col = GREEN if role == "ours" else "black"
        dw.text((x + T // 2, y0 + th // 2), title, font=f(15, True), fill=col, anchor="mm")
        if a is not None:
            cv.paste(Image.fromarray(a).resize((T, T), Image.LANCZOS), (x, y0 + th))
            if role == "ours":
                dw.rectangle([x - 4, y0 + th - 4, x + T + 3, y0 + th + T + 3], outline=GREEN, width=6)
            else:
                dw.rectangle([x, y0 + th, x + T - 1, y0 + th + T - 1], outline=(195, 195, 195))
            for i, (t, b) in enumerate(notes):
                dw.text((x + T // 2, y0 + th + T + 14 + 24 * i), t, font=f(14, b), fill=GREEN if b else "black", anchor="mm")
        else:
            dw.rectangle([x, y0 + th, x + T - 1, y0 + th + T - 1], outline=(195, 195, 195))
            for i, (t, b) in enumerate(notes):
                dw.text((x + 12, y0 + th + 30 + 34 * i), t, font=f(15, b), fill="black", anchor="lm")
for k, t in enumerate(foot):
    dw.text((left, H - 16 - 28 * (len(foot) - 1 - k)), t, font=f(16, k == len(foot) - 1), fill=GREEN if k == len(foot) - 1 else (60, 60, 60), anchor="lm")
cv.save(OUT)
print("saved", OUT, cv.size)
