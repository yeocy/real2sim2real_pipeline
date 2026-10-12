"""
Re-runs occfill with the MANUAL masks of the earlier experiments and compares with their saved results.
Paths of the earlier data come from a small JSON (see eval/previous_paths.example.json); nothing is hard-coded.
  case_A_induction, case_B_bowl : objects mode (SynergyAmodal -> LaMa -> OMNI-DC), given target + occluder masks
      vs results/synergyamodal/<case>/amodal_mask.png, results/lama/<case>/{hole_mask, composite_rgb}.png,
         results/lama/<case>/completed_depth_omnidc.npy
  robot_scene1                  : remove mode with the v1 automatic robot mask
      omnidc : LaMa + OMNI-DC                         vs B2 fill/lama.png, A dc pred_robot_lama.npy (inside the mask)
      final  : MoGe + table plane + SAM 3D render depth vs A/occ/final/depth.npy (MoGe re-run here, earlier on SERAPH)
python eval/verify_previous.py <previous_paths.json> <work_dir> [--config config.yaml] [--skip-run]
-> <work_dir>/verify_previous.json
"""
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image

P = {k: os.path.expanduser(v) for k, v in json.load(open(sys.argv[1])).items()}
WORK = os.path.abspath(sys.argv[2])
CFG = sys.argv[sys.argv.index("--config") + 1] if "--config" in sys.argv else "config.yaml"
SKIP = "--skip-run" in sys.argv
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = lambda *a: os.path.join(*a)
L = lambda p: np.array(Image.open(p))


def occfill(out, *args):
    if SKIP and os.path.exists(J(out, "summary.json")):
        return
    cmd = [sys.executable, "-m", "occfill", "--config", os.path.abspath(CFG), "--out", out] + list(args)
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REPO, check=True)


def cmp_mask(a, b):
    return {"diff_px": int((a ^ b).sum()), "ref_px": int(b.sum()), "iou": float((a & b).sum() / max((a | b).sum(), 1))}


def cmp_rgb(a, b, m=None):
    m = np.ones(a.shape[:2], bool) if m is None else m
    d = np.abs(a.astype(int) - b.astype(int))[m]
    mse = (d.astype(float) ** 2).mean()
    return {"max_abs": int(d.max()) if d.size else 0, "px_differing": int((d.max(-1) > 0).sum()) if d.size else 0,
            "psnr_db": float(10 * np.log10(255 ** 2 / mse)) if mse > 0 else "identical"}


def cmp_depth(a, b, m):
    e = (a - b)[m]
    return {"max_abs_m": float(np.abs(e).max()), "rmse_cm": float(np.sqrt((e ** 2).mean()) * 100),
            "px_over_1mm": int((np.abs(e) > 1e-3).sum()), "px": int(m.sum())}


res = {}
inp = P["inputs_kist_twin_full"]
for case, tname in (("case_A_induction", "induction"), ("case_B_bowl", "bowl")):
    D = J(P["occlusion_data"], case)
    out = J(WORK, f"manual_{case}")
    occfill(out, "--rgb", J(inp, "camera_rgb.png"), "--depth", J(inp, "camera_depth.npy"), "--camera", J(inp, "camera_info.json"),
            "--mask", f"{tname}={J(D, 'target_visible_mask.png')}", "--mask", f"occluder={J(D, 'occluder_mask.png')}",
            "--target", tname, "--occluder-mask", J(D, "occluder_mask.png"))
    o = J(out, "objects", tname)
    R = P["results"]
    hole = L(J(o, "filled_rgb_mask.png")) > 127
    dh = L(J(o, "filled_depth_mask.png")) > 127
    res[case] = {
        "amodal_mask": cmp_mask(L(J(o, "amodal_mask.png")) > 127, L(J(R, "synergyamodal", case, "amodal_mask.png")) > 127),
        "lama_hole": cmp_mask(hole, L(J(R, "lama", case, "hole_mask.png")) > 127),
        "rgb": cmp_rgb(L(J(o, "rgb_filled.png")), L(J(R, "lama", case, "composite_rgb.png"))),
        "depth_in_hole": cmp_depth(np.load(J(o, "depth_filled.npy")), np.load(J(R, "lama", case, "completed_depth_omnidc.npy")), dh),
        "judgement": json.load(open(J(out, "occlusion.json")))["objects"][tname]}
    print(case, {k: v for k, v in res[case].items() if k != "judgement"}, flush=True)

rb = P["robot_removal"]
A, B2 = J(rb, "A"), J(rb, "B2")
common = ["--rgb", J(B2, "run", "input", "camera_rgb_with_robot.png"), "--depth", J(A, "gt", "depth_with_robot.npy"),
          "--camera", J(A, "gt", "camera_info.json"), "--remove-mask", J(B2, "run", "robot_mask.png"),
          "--mask", f"ketchup={J(A, 'occ', 'data', 'occlusion', 'ketchup_bottle', 'target_visible_mask.png')}",
          "--ring-exclude-mask", J(B2, "sam3_mask", "objects.png")]
hole = L(J(B2, "run", "robot_mask.png")) > 127
dr = np.load(J(A, "gt", "depth_with_robot.npy"))
out1 = J(WORK, "manual_robot_omnidc")
occfill(out1, *common, "--depth-bg", "omnidc")
pred = np.load(J(A, "dc", "out", "libero_t0", "pred_robot_lama.npy"))
res["robot_scene1_omnidc"] = {
    "rgb": cmp_rgb(L(J(out1, "scene", "rgb_filled.png")), L(J(B2, "run", "fill", "lama.png"))),
    "depth_in_hole": cmp_depth(np.load(J(out1, "scene", "depth_filled.npy")), np.where(hole, pred, dr), hole),
    "judgement": json.load(open(J(out1, "occlusion.json")))["objects"]["ketchup"]}
rd = J(A, "occ", "render", "ketchup_bottle", "fill_hybrid")
out2 = J(WORK, "manual_robot_final")
occfill(out2, *common, "--depth-bg", "moge", "--plane-mask", J(A, "occ", "final", "table_mask.png"),
        "--object-depth", J(rd, "depth.npy"), "--object-depth-mask", J(rd, "mask.png"), "--keep-work")
d2 = np.load(J(out2, "scene", "depth_filled.npy"))
fin = np.load(J(A, "occ", "final", "depth.npy"))
lab = L(J(A, "occ", "final", "labels.png"))
src = {"object_render": (lab[..., 0] == 220), "table_plane": (lab[..., 0] == 200), "moge": (lab[..., 0] == 90)}
mg_new, mg_old = np.load(J(out2, "work", "moge_scene.npy")), np.load(J(A, "occ", "moge_lama.npy"))
res["robot_scene1_final"] = {"depth_in_hole": cmp_depth(d2, fin, hole),
                             "by_source": {k: cmp_depth(d2, fin, m & hole) for k, m in src.items()},
                             "moge_raw_local_vs_seraph": {"rmse_m_moge_units": float(np.sqrt(((mg_new - mg_old)[hole] ** 2).mean())),
                                                          "max_abs": float(np.abs(mg_new - mg_old)[hole].max())},
                             "summary_depth": json.load(open(J(out2, "summary.json")))["scene"]["depth"]}
print("robot", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "judgement"} for k, v in res.items() if k.startswith("robot")}, indent=1))
json.dump(res, open(J(WORK, "verify_previous.json"), "w"), indent=2)
