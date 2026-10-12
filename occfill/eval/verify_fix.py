"""
Check of the two rules added after the induction auto-mask failure (2 px gap to known occluders on the SynergyAmodal
input; stage-1 fallback when stage 2 loses the completion). Re-uses the masks saved by verify_auto.py (no GPT call).
  induction : automatic masks and manual masks, SynergyAmodal seeds 0-3
  bowl      : automatic and manual masks, seed 0, vs the results before the fix
  ketchup   : remove mode (SynergyAmodal not used) - automatic and manual runs vs the results before the fix
Metrics vs GT: amodal IoU, share of the GT hidden part covered; vs before: amodal IoU, RGB PSNR, depth RMSE.
python eval/verify_fix.py <previous_paths.json> <verify_dir> <work_dir> [--config config.yaml]
-> <work_dir>/verify_fix.json
"""
import glob
import json
import os
import subprocess
import sys

import numpy as np
import yaml
from PIL import Image

P = {k: os.path.expanduser(v) for k, v in json.load(open(sys.argv[1])).items()}
VER, WORK = os.path.abspath(sys.argv[2]), os.path.abspath(sys.argv[3])
CFG = os.path.abspath(sys.argv[sys.argv.index("--config") + 1] if "--config" in sys.argv else "config.yaml")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = lambda *a: os.path.join(*a)
L = lambda p: np.array(Image.open(p))
M = lambda p: L(p) > 127
iou = lambda a, b: float((a & b).sum() / max((a | b).sum(), 1))
os.makedirs(WORK, exist_ok=True)


def cfg_seed(seed):
    c = yaml.safe_load(open(CFG))
    c.setdefault("fill", {})["synergy_seed"] = seed
    p = J(WORK, f"config_seed{seed}.yaml")
    yaml.safe_dump(c, open(p, "w"))
    return p


def occfill(out, cfg, *args):
    if os.path.exists(J(out, "summary.json")):
        return
    cmd = [sys.executable, "-m", "occfill", "--config", cfg, "--out", out] + list(args)
    print("$", " ".join(cmd[3:8]), "...", flush=True)
    subprocess.run(cmd, cwd=REPO, check=True)


def psnr(a, b, m):
    mse = ((a[m].astype(float) - b[m].astype(float)) ** 2).mean()
    return float(10 * np.log10(255 ** 2 / mse)) if mse > 0 else "identical"


inp = P["inputs_kist_twin_full"]
base = ["--rgb", J(inp, "camera_rgb.png"), "--depth", J(inp, "camera_depth.npy"), "--camera", J(inp, "camera_info.json")]
auto_dir = J(VER, "auto_kist_team_step1_live")
auto_masks = []
for f in sorted(glob.glob(J(auto_dir, "masks", "*.png"))):
    n = os.path.basename(f)[:-4]
    if not n.startswith("_"):
        auto_masks += ["--mask", f"{n}={f}"]
va = json.load(open(J(VER, "verify_auto.json")))["kist_team_step1_live"]
res = {}
for case, tname, seeds in (("case_A_induction", "induction", (0, 1, 2, 3)), ("case_B_bowl", "bowl", (0,))):
    D = J(P["occlusion_data"], case)
    gta, vis_m = M(J(D, "gt_amodal_mask.png")), M(J(D, "target_visible_mask.png"))
    hidden = gta & ~vis_m
    an = va[case]["matched_object"]
    for kind in ("auto", "manual"):
        for sd in seeds:
            out = J(WORK, f"{kind}_{case}_seed{sd}")
            if kind == "auto":
                occfill(out, cfg_seed(sd), *base, *auto_masks, "--target", an)
                o, before = J(out, "objects", an), J(auto_dir, "objects", an)
            else:
                occfill(out, cfg_seed(sd), *base, "--mask", f"{tname}={J(D, 'target_visible_mask.png')}",
                        "--mask", f"occluder={J(D, 'occluder_mask.png')}", "--target", tname, "--occluder-mask", J(D, "occluder_mask.png"))
                o, before = J(out, "objects", tname), J(VER, f"manual_{case}", "objects", tname)
            am = M(J(o, "amodal_mask.png"))
            s = json.load(open(J(out, "summary.json")))["per_object"][an if kind == "auto" else tname]
            r = {"amodal_iou_gt": iou(am, gta), "hidden_cov": float((am & hidden).sum() / hidden.sum()), "synergy": s["synergy"]}
            if sd == 0:
                bam = M(J(before, "amodal_mask.png"))
                hole = M(J(o, "filled_rgb_mask.png")) | M(J(before, "filled_rgb_mask.png"))
                dh = M(J(o, "filled_depth_mask.png")) | M(J(before, "filled_depth_mask.png"))
                d1, d0 = np.load(J(o, "depth_filled.npy")), np.load(J(before, "depth_filled.npy"))
                r["before_fix"] = {"amodal_iou_gt_before": iou(bam, gta), "amodal_iou_new_vs_before": iou(am, bam),
                                   "rgb_psnr_new_vs_before": psnr(L(J(o, "rgb_filled.png")), L(J(before, "rgb_filled.png")), hole),
                                   "depth_rmse_cm_new_vs_before": float(np.sqrt(((d1 - d0)[dh] ** 2).mean()) * 100)}
            res[f"{kind}_{case}_seed{sd}"] = r
            print(f"{kind}_{case}_seed{sd}", json.dumps(r), flush=True)

# ketchup scene: remove mode, SynergyAmodal not used -> must be unchanged
rb = P["robot_removal"]
A, B, B2 = J(rb, "A"), J(rb, "B"), J(rb, "B2")
rbase = ["--rgb", J(B2, "run", "input", "camera_rgb_with_robot.png"), "--depth", J(A, "gt", "depth_with_robot.npy"),
         "--camera", J(A, "gt", "camera_info.json"), "--depth-bg", "omnidc"]
ra = J(VER, "auto_robot_team_step1")
rmasks = []
for f in sorted(glob.glob(J(ra, "masks", "*.png"))):
    n = os.path.basename(f)[:-4]
    if not n.startswith("_"):
        rmasks += ["--mask", f"{n}={f}"]
for tag, args, before in (("auto", rmasks + ["--remove-mask", J(ra, "masks", "_removal.png")], ra),
                          ("manual", ["--remove-mask", J(B, "robot_mask.png"), "--mask",
                                      f"ketchup={J(A, 'occ', 'data', 'occlusion', 'ketchup_bottle', 'target_visible_mask.png')}"],
                           J(VER, "manual_robot_clickmask"))):
    out = J(WORK, f"{tag}_robot")
    occfill(out, cfg_seed(0), *rbase, *args)
    a, b = L(J(out, "scene", "rgb_filled.png")), L(J(before, "scene", "rgb_filled.png"))
    da, db = np.load(J(out, "scene", "depth_filled.npy")), np.load(J(before, "scene", "depth_filled.npy"))
    oc = json.load(open(J(out, "occlusion.json")))["objects"]
    kn = max(oc, key=lambda n: oc[n]["occluding_share"] if any(o["name"].startswith("remove:") for o in oc[n]["occluders"]) else -1)
    res[f"{tag}_robot"] = {"rgb_max_abs_diff_vs_before": int(np.abs(a.astype(int) - b.astype(int)).max()),
                           "depth_max_abs_diff_m_vs_before": float(np.abs(da - db).max()),
                           "ketchup_object": kn, "ketchup_occluders": [(o["name"], round(o["ring_share"], 3)) for o in oc[kn]["occluders"]]}
    print(f"{tag}_robot", json.dumps(res[f"{tag}_robot"]), flush=True)
json.dump(res, open(J(WORK, "verify_fix.json"), "w"), indent=2)
