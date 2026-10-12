"""
Automatic runs (photo + depth + camera only) vs the manual-mask runs of verify_previous.py, and the occlusion judgement.
  kist scene (induction, bowl): masks from (a) an existing team Step 1 output (--step1-dir), (b) the team Step 1 code run
      live (--detector team_step1). The object matching each manual target = best IoU with the manual visible mask;
      the occluder name is checked against the manual occluder mask (IoU) and the expected text.
  robot scene 1: --remove "robot arm" (team Step 1 code), compared with a run on the manual click mask of robot removal B.
Fill difference auto vs manual: amodal-mask IoU; RGB PSNR on the union of both fill regions; depth RMSE on the union of
both depth holes. Robot scene: also vs the ground truth (robot-model region), as the earlier evaluation.
python eval/verify_auto.py <previous_paths.json> <work_dir> [--config config.yaml] [--skip-run]
-> <work_dir>/verify_auto.json
"""
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image

P = {k: os.path.expanduser(v) for k, v in json.load(open(sys.argv[1])).items()}
WORK = os.path.abspath(sys.argv[2])
CFG = os.path.abspath(sys.argv[sys.argv.index("--config") + 1] if "--config" in sys.argv else "config.yaml")
SKIP = "--skip-run" in sys.argv
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = lambda *a: os.path.join(*a)
L = lambda p: np.array(Image.open(p))
M = lambda p: L(p) > 127
iou = lambda a, b: float((a & b).sum() / max((a | b).sum(), 1))


def occfill(out, *args):
    if SKIP and os.path.exists(J(out, "summary.json")):
        return
    cmd = [sys.executable, "-m", "occfill", "--config", CFG, "--out", out] + list(args)
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REPO, check=True)


def psnr(a, b, m):
    mse = ((a[m].astype(float) - b[m].astype(float)) ** 2).mean()
    return float(10 * np.log10(255 ** 2 / mse)) if mse > 0 else float("inf")


def rmse_cm(a, b, m):
    return float(np.sqrt(((a[m] - b[m]) ** 2).mean()) * 100)


inp = P["inputs_kist_twin_full"]
base = ["--rgb", J(inp, "camera_rgb.png"), "--depth", J(inp, "camera_depth.npy"), "--camera", J(inp, "camera_info.json")]
runs = {"step1_output": base + ["--step1-dir", P["team_step1_output"]], "team_step1_live": base + ["--detector", "team_step1"]}
EXPECT = {"case_A_induction": ("induction", "pot"), "case_B_bowl": ("bowl", "noodle")}
res = {}
for rn, args in runs.items():
    out = J(WORK, f"auto_kist_{rn}")
    occfill(out, *args)
    oc = json.load(open(J(out, "occlusion.json")))
    names = list(oc["objects"])
    masks = {n: M(J(out, "masks", f"{n}.png")) for n in names}
    r = {"objects": names, "occluded": [n for n in names if oc["objects"][n]["occluded"]],
         "truncated": [n for n in names if oc["objects"][n]["truncated"]]}
    for case, (tname, occ_word) in EXPECT.items():
        D = J(P["occlusion_data"], case)
        vis, occm = M(J(D, "target_visible_mask.png")), M(J(D, "occluder_mask.png"))
        match = max(names, key=lambda n: iou(masks[n], vis))
        occ_match = max(names, key=lambda n: iou(masks[n], occm))
        j = oc["objects"][match]
        e = {"matched_object": match, "mask_iou_vs_manual": iou(masks[match], vis),
             "best_mask_for_manual_occluder": occ_match, "its_iou": iou(masks[occ_match], occm),
             "occluded": j["occluded"], "occluders": [(o["name"], round(o["ring_share"], 3)) for o in j["occluders"]],
             "truncated": j["truncated"]}
        names_occ = [o["name"] for o in j["occluders"]]
        e["expected_occluder_found"] = any(occ_word in n for n in names_occ) or (occ_match in names_occ and iou(masks[occ_match], occm) > 0.5)
        e["expected_note"] = f"expected occluder: {occ_word}"
        man = J(WORK, f"manual_{case}", "objects", tname)
        ao = J(out, "objects", match)
        if os.path.exists(J(ao, "rgb_filled.png")) and os.path.exists(J(man, "rgb_filled.png")):
            am, aa = M(J(man, "amodal_mask.png")), M(J(ao, "amodal_mask.png"))
            hr = M(J(man, "filled_rgb_mask.png")) | M(J(ao, "filled_rgb_mask.png"))
            hd = M(J(man, "filled_depth_mask.png")) | M(J(ao, "filled_depth_mask.png"))
            gta = M(J(D, "gt_amodal_mask.png"))
            e["fill_vs_manual"] = {"amodal_iou": iou(aa, am), "rgb_psnr_db_on_union_hole": psnr(L(J(ao, "rgb_filled.png")), L(J(man, "rgb_filled.png")), hr),
                                   "depth_rmse_cm_on_union_hole": rmse_cm(np.load(J(ao, "depth_filled.npy")), np.load(J(man, "depth_filled.npy")), hd),
                                   "amodal_iou_vs_gt_auto": iou(aa, gta), "amodal_iou_vs_gt_manual": iou(am, gta)}
        r[case] = e
        print(rn, case, json.dumps(e), flush=True)
    res[f"kist_{rn}"] = r

# robot scene 1
rb = P["robot_removal"]
A, B, B2 = J(rb, "A"), J(rb, "B"), J(rb, "B2")
rbase = ["--rgb", J(B2, "run", "input", "camera_rgb_with_robot.png"), "--depth", J(A, "gt", "depth_with_robot.npy"),
         "--camera", J(A, "gt", "camera_info.json"), "--depth-bg", "omnidc"]
out_a = J(WORK, "auto_robot_team_step1")
occfill(out_a, *rbase, "--detector", "team_step1", "--remove", "robot arm")
out_m = J(WORK, "manual_robot_clickmask")
occfill(out_m, *rbase, "--remove-mask", J(B, "robot_mask.png"),
        "--mask", f"ketchup={J(A, 'occ', 'data', 'occlusion', 'ketchup_bottle', 'target_visible_mask.png')}")
oc = json.load(open(J(out_a, "occlusion.json")))
model = M(J(A, "gt", "robot_mask_model.png"))
gt, gtd = L(J(A, "gt", "rgb.png")), np.load(J(A, "gt", "depth.npy"))
lab = np.load(J(A, "gt", "object_labels.npy"))
lnames = json.load(open(J(A, "gt", "object_label_names.json")))
ket = (lab == lnames.index("ketchup_1_main"))
ket_vis = M(J(A, "occ", "data", "occlusion", "ketchup_bottle", "target_visible_mask.png"))
names = list(oc["objects"])
masks = {n: M(J(out_a, "masks", f"{n}.png")) for n in names}
km = max(names, key=lambda n: iou(masks[n], ket_vis)) if names else None
rem_a, rem_m, rem_v1 = M(J(out_a, "masks", "_removal.png")), M(J(B, "robot_mask.png")), M(J(B2, "run", "robot_mask.png"))
r = {"removal": oc["removal"], "removal_iou_vs_manual_click": iou(rem_a, rem_m), "removal_iou_vs_v1_sam3": iou(rem_a, rem_v1),
     "robot_model_covered": float((rem_a & model).sum() / model.sum()),
     "ketchup_object": km, "ketchup_mask_iou": iou(masks[km], ket_vis) if km else None,
     "ketchup_judgement": oc["objects"].get(km), "objects": names}
hid = model & ket
for tag, o in (("auto", out_a), ("manual_click", out_m)):
    rgb, dep = L(J(o, "scene", "rgb_filled.png")), np.load(J(o, "scene", "depth_filled.npy"))
    r[f"{tag}_vs_gt"] = {"robot_psnr_db": psnr(rgb, gt, model), "robot_depth_rmse_cm": rmse_cm(dep, gtd, model),
                         "ketchup_hidden_psnr_db": psnr(rgb, gt, hid), "ketchup_hidden_depth_rmse_cm": rmse_cm(dep, gtd, hid)}
u = rem_a | rem_m
r["auto_vs_manual_click"] = {"rgb_psnr_db_on_union": psnr(L(J(out_a, "scene", "rgb_filled.png")), L(J(out_m, "scene", "rgb_filled.png")), u),
                             "depth_rmse_cm_on_union": rmse_cm(np.load(J(out_a, "scene", "depth_filled.npy")), np.load(J(out_m, "scene", "depth_filled.npy")), u)}
res["robot_scene1"] = r
print("robot", json.dumps({k: v for k, v in r.items() if k != "ketchup_judgement"}, indent=1), flush=True)
json.dump(res, open(J(WORK, "verify_auto.json"), "w"), indent=2, ensure_ascii=False)
