"""
occfill pipeline: photo + depth + camera -> masks -> occlusion / truncation judgement -> fill.

objects mode (default): every object judged occluded (or the --target objects) is completed separately
  1. SynergyAmodal (input RGB + the object's visible mask) -> completed (amodal) mask
  2. LaMa on hole = dilate(amodal - visible, lama_hole_dilate_px), composited inside the hole
  3. depth hole = dilate(occluder mask, depth_hole_dilate_px) (named occluders; for "unknown" occluders the hidden part
     dilate(amodal - visible)); depth there set unknown and refilled:
       omnidc (default): OMNI-DC with the LaMa RGB, measured depth kept elsewhere
       moge            : MoGe on the LaMa RGB, scale + shift fitted on a ring around the hole
     optional plane: hole pixels inside --plane-mask get a RANSAC plane fitted on the ring pixels inside that mask
remove mode (--remove "<text>" or --remove-mask): the removal region of the scene is filled
  LaMa on the region; depth as above (omnidc / moge, optional plane); objects touching the region are reported as
  occluded by it. --object-depth / --object-depth-mask paste an external depth (e.g. a SAM 3D render) last.
"""
import json
import os
import shutil
import time

import numpy as np
from PIL import Image
from scipy import ndimage

from . import masks as M
from .config import resolve
from .depthfill import fit_ring, moge_corrected, plane_depth, rays
from .envrun import run_worker
from .io import dump, load_camera, load_depth, load_mask, load_rgb, save_mask, save_rgb
from .occlusion import judge, occluder_mask

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _lama(cfg, img_path, hole, work, tag, log):
    hp, op = os.path.join(work, f"lama_hole_{tag}.png"), os.path.join(work, f"lama_out_{tag}.png")
    save_mask(hp, hole)
    env = {"LAMA_MODEL": resolve(cfg["weights"]["lama"])} if cfg["weights"].get("lama") else {}
    run_worker(cfg, "lama", "lama_worker.py", [img_path, hp, op], extra_env=env, log=log)
    return np.array(Image.open(op).convert("RGB"))


def _omnidc(cfg, rgb_path, depth_holes, work, tag, log):
    dp, op = os.path.join(work, f"omnidc_in_{tag}.npy"), os.path.join(work, f"omnidc_pred_{tag}.npy")
    np.save(dp, depth_holes.astype(np.float32))
    run_worker(cfg, "omnidc", "omnidc_worker.py", [cfg["weights"]["omnidc"], os.path.abspath(rgb_path), dp, op],
               cwd=os.path.join(resolve(cfg["repos"]["omnidc"]), "src"),
               extra_env={"PYTHONPATH": os.path.join(HERE, "stubs", "omnidc")}, log=log)
    return np.load(op).astype(np.float32)


def _moge(cfg, rgb_path, work, tag, log):
    op = os.path.join(work, f"moge_{tag}.npy")
    run_worker(cfg, "moge", "moge_worker.py", [cfg["weights"]["moge"], os.path.abspath(rgb_path), op], log=log)
    return np.load(op).astype(np.float64)


def fill_depth(cfg, a, depth, hole, rgb_filled_path, objects_union, work, tag, log, plane_mask=None, obj_depth=None):
    """returns filled depth (float32) and info; measured depth kept outside `hole`"""
    info = {"method": a.depth_bg, "hole_px": int(hole.sum())}
    din = np.where(hole, 0, depth).astype(np.float32)
    if a.depth_bg == "omnidc":
        pred = _omnidc(cfg, rgb_filled_path, din, work, tag, log)
        out = np.where(din > 0, din, pred)          # as the earlier runs: every unknown pixel takes the prediction
    else:
        mg = _moge(cfg, rgb_filled_path, work, tag, log)
        ring = fit_ring(hole, depth.astype(np.float64), objects_union, cfg["fill"])
        dm, info["moge"] = moge_corrected(mg, depth.astype(np.float64), ring)
        out = depth.astype(np.float64).copy()
        out[hole] = dm[hole]
    out = out.astype(np.float64)
    if plane_mask is not None:
        ray = rays(depth.shape, a.cam)
        ring = fit_ring(hole, depth.astype(np.float64), objects_union, cfg["fill"])
        pts = (ray * depth[..., None].astype(np.float64))[ring & plane_mask]
        if len(pts) >= 100:
            t, info["plane"] = plane_depth(pts, ray, cfg["fill"])
            use = hole & plane_mask & (t > 0)
            if obj_depth is not None:
                use &= ~obj_depth[1]
            out[use] = t[use]
            info["plane"]["px"] = int(use.sum())
    if obj_depth is not None:
        out[obj_depth[1] & hole] = obj_depth[0][obj_depth[1] & hole]
        info["object_depth_px"] = int((obj_depth[1] & hole).sum())
    return out.astype(np.float32), info


def run(cfg, a):
    t0 = time.time()
    out = os.path.abspath(a.out)
    work = os.path.join(out, "work")
    os.makedirs(work, exist_ok=True)
    log = os.path.join(out, "workers.log")
    rgb = load_rgb(a.rgb)
    depth = load_depth(a.depth)
    a.cam = load_camera(a.camera)
    shape = rgb.shape[:2]
    if depth.shape != shape:
        raise ValueError(f"depth {depth.shape} and RGB {shape} must have the same size")
    rgb_path = os.path.join(work, "input_rgb.png")
    save_rgb(rgb_path, rgb)

    # ---- masks
    extra = [a.remove] if a.remove else []
    if a.mask:
        objs, rec = M.from_manual(a.mask, shape)
    elif a.step1_dir:
        objs, rec = M.from_step1_dir(a.step1_dir, shape)
    elif a.masks_npz:
        objs, rec = M.from_npz(a.masks_npz, shape, extra=extra, min_score=0.5)   # v1 SAM3 rule: objects >= 0.5
    elif a.detector == "team_step1":
        objs, rec = M.from_team_step1(cfg, rgb_path, work, shape, extra=extra, log=log)
    else:
        objs, rec = M.from_gsam(cfg, rgb_path, work, shape, extra=extra, log=log)
    removal, rm_info = None, None
    if a.remove_mask:
        removal = load_mask(a.remove_mask, shape)
        rm_info = {"source": a.remove_mask, "final_px": int(removal.sum())}
    elif a.remove:
        objs, removal, rm_info = M.split_removal(objs, rec, a.remove, cfg["fill"]["remove_grow_px"])
    os.makedirs(os.path.join(out, "masks"), exist_ok=True)
    for n, m in objs.items():
        save_mask(os.path.join(out, "masks", f"{n}.png"), m)
    if removal is not None:
        save_mask(os.path.join(out, "masks", "_removal.png"), removal)

    # ---- judgement
    rname = f"remove:{a.remove or 'mask'}"
    judg = {}
    for n, m in objs.items():
        others = {k: v for k, v in objs.items() if k != n}
        if removal is not None:
            others[rname] = removal
        judg[n] = judge(n, m, others, depth, cfg["occlusion"])
    dump(os.path.join(out, "occlusion.json"), {"rules": cfg["occlusion"], "mask_source": {k: v for k, v in rec.items() if k != "objects"},
                                                "removal": rm_info, "objects": judg})
    summary = {"inputs": {"rgb": a.rgb, "depth": a.depth, "camera": a.camera}, "mode": "remove" if removal is not None else "objects",
               "objects": len(objs), "occluded": [n for n, r in judg.items() if r["occluded"]],
               "truncated": [n for n, r in judg.items() if r["truncated"]]}
    union = np.zeros(shape, bool)
    for m in objs.values():
        union |= m
    if a.ring_exclude_mask:
        union = load_mask(a.ring_exclude_mask, shape)
    plane_mask = load_mask(a.plane_mask, shape) if a.plane_mask else None
    obj_depth = None
    if a.object_depth:
        od = np.load(a.object_depth).astype(np.float64)
        obj_depth = (od, load_mask(a.object_depth_mask, shape) & np.isfinite(od))

    if removal is not None:
        # ---- remove mode
        sd = os.path.join(out, "scene")
        os.makedirs(sd, exist_ok=True)
        lama = _lama(cfg, rgb_path, removal, work, "scene", log)
        filled = np.where(removal[..., None], lama, rgb)
        fp = os.path.join(sd, "rgb_filled.png")
        save_rgb(fp, filled)
        if a.plane_text and plane_mask is None:
            pm, _ = (M.from_team_step1(cfg, fp, os.path.join(work, "plane"), shape, captions=[a.plane_text], log=log)
                     if a.detector == "team_step1" else
                     M.from_gsam(cfg, fp, os.path.join(work, "plane"), shape, objects=[a.plane_text], log=log))
            plane_mask = np.zeros(shape, bool)
            for m in pm.values():
                plane_mask |= m
            save_mask(os.path.join(sd, "plane_mask.png"), plane_mask)
        dep, dinfo = fill_depth(cfg, a, depth, removal, fp, union, work, "scene", log, plane_mask, obj_depth)
        np.save(os.path.join(sd, "depth_filled.npy"), dep)
        save_mask(os.path.join(sd, "filled_mask.png"), removal)
        summary["scene"] = {"filled_px": int(removal.sum()), "depth": dinfo,
                            "objects_occluded_by_removal": [n for n, r in judg.items() if any(o["name"] == rname for o in r["occluders"])]}
    else:
        # ---- objects mode
        targets = a.target or [n for n, r in judg.items() if r["occluded"]]
        summary["targets"] = targets
        if targets:
            jobs, gaps = [], {}
            for n in targets:
                # occfill addition (after the induction auto-mask failure): the SynergyAmodal input mask keeps a
                # `occluder_gap_px` gap to KNOWN occluder masks (named objects / removal region / --occluder-mask);
                # the visible mask itself (LaMa hole, outputs) is unchanged
                known = load_mask(a.occluder_mask, shape) if a.occluder_mask else occluder_mask(judg[n], {**objs, **({rname: removal} if removal is not None else {})})
                vin = objs[n]
                if known is not None and cfg["fill"]["occluder_gap_px"] > 0:
                    vin = vin & ~ndimage.binary_dilation(known, iterations=cfg["fill"]["occluder_gap_px"])
                gaps[n] = int((objs[n] & ~vin).sum())
                vp = os.path.join(work, f"synergy_in_{n}.png")
                save_mask(vp, vin)
                jobs.append(f"{n}:{rgb_path}:{vp}")
            sy = os.path.join(work, "synergy")
            run_worker(cfg, "synergy", "third_party/synergyamodal/synergy_worker.py",
                       [resolve(cfg["weights"]["synergy_sd2"]), resolve(cfg["weights"]["synergy_ldm"]),
                        resolve(cfg["weights"]["synergy_vae"]), sy] + jobs,
                       cwd=resolve(cfg["repos"]["synergyamodal"]), log=log, isolated=True,
                       extra_env={"OCCFILL_SYNERGY_SEED": str(cfg["fill"]["synergy_seed"]),
                                  "OCCFILL_SYNERGY_FALLBACK": str(cfg["fill"]["synergy_fallback_ratio"])})
        summary["per_object"] = {}
        for n in targets:
            od = os.path.join(out, "objects", n)
            os.makedirs(od, exist_ok=True)
            vis = objs[n]
            amodal = np.array(Image.open(os.path.join(work, "synergy", n, "amodal_mask.png"))) > 127
            hole = ndimage.binary_dilation(amodal & ~vis, iterations=cfg["fill"]["lama_hole_dilate_px"])
            lama = _lama(cfg, rgb_path, hole, work, n, log)
            filled = np.where(hole[..., None], lama, rgb)
            fp = os.path.join(od, "rgb_filled.png")
            save_rgb(fp, filled)
            if a.occluder_mask:
                occ = load_mask(a.occluder_mask, shape)
                occ_src = "given"
            else:
                occ = occluder_mask(judg[n], objs)
                occ_src = [o["name"] for o in judg[n]["occluders"]]
                if any(o["name"] == "unknown" for o in judg[n]["occluders"]) or occ is None:
                    occ = (occ if occ is not None else np.zeros(shape, bool)) | (amodal & ~vis)
            dhole = ndimage.binary_dilation(occ, iterations=cfg["fill"]["depth_hole_dilate_px"])
            dep, dinfo = fill_depth(cfg, a, depth, dhole, fp, union, work, n, log, plane_mask, obj_depth)
            np.save(os.path.join(od, "depth_filled.npy"), dep)
            save_mask(os.path.join(od, "amodal_mask.png"), amodal)
            save_mask(os.path.join(od, "visible_mask.png"), vis)
            save_mask(os.path.join(od, "filled_rgb_mask.png"), hole)
            save_mask(os.path.join(od, "filled_depth_mask.png"), dhole)
            shutil.copy(os.path.join(work, "synergy", n, "amodal_rgba.png"), os.path.join(od, "synergy_amodal_rgba.png"))
            sj = json.load(open(os.path.join(work, "synergy", n, "run.json")))
            summary["per_object"][n] = {"synergy": {"gap_px_removed_from_input": gaps[n], "used": sj["used"],
                                                    "added_px_stage1": sj["added_px_stage1"], "added_px_stage2": sj["added_px_stage2"],
                                                    "seed": sj["seed"]},
                                        "amodal_px": int(amodal.sum()), "visible_px": int(vis.sum()), "rgb_hole_px": int(hole.sum()),
                                        "depth_hole_px": int(dhole.sum()), "occluder_for_depth_hole": occ_src, "depth": dinfo}
    summary["seconds"] = round(time.time() - t0, 1)
    dump(os.path.join(out, "summary.json"), summary)
    if not a.keep_work:
        shutil.rmtree(work, ignore_errors=True)
    return summary
