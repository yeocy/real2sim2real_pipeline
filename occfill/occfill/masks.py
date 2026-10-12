"""
Object masks (visible) from one of the sources, and the removal region:
  manual      --mask name=path (any number)                              no model, no GPT
  step1_dir   an existing team Step 1 output (step_1_output/)            no model, no GPT
  team_step1  the team Step 1 code run on the image (workers/team_step1_detect.py)   GPT + GroundingDINO + SAM2
  gsam        fallback without the team code: GPT list -> GroundingDINO -> SAM2 (workers/gpt_objects.py, gsam_worker.py)
  npz         instances computed elsewhere, e.g. SAM3 text masks on SERAPH (seraph/sam3_text_worker.py)
Removal region (--remove "<text>"): instances of that text (score >= remove_min_score; if none, the single best one),
holes filled, objects lying >= 50 % inside it removed from the object set, minus the objects, grown `remove_grow_px`
only into non-object pixels (robot-removal B2 / v2 rule). Or --remove-mask (used as is).
"""
import glob
import json
import os

import numpy as np
from scipy import ndimage

from .config import resolve
from .envrun import run_worker
from .io import load_mask

SKIP_STEP1 = ("floor", "wall", "backsplash")


def from_manual(pairs, shape):
    out = {}
    for p in pairs:
        n, path = p.split("=", 1)
        out[n] = load_mask(path, shape)
    return out, {"source": "manual", "objects": [{"name": n, "px": int(m.sum())} for n, m in out.items()]}


def from_step1_dir(d, shape):
    d = d.rstrip("/")
    if os.path.isdir(os.path.join(d, "step_1_output")):
        d = os.path.join(d, "step_1_output")
    info = json.load(open(os.path.join(d, "step_1_detected_categories.json")))
    out, rec = {}, []
    for name, phrase in zip(info["names"], info.get("phrases", info["names"])):
        if any(name.startswith(s) for s in SKIP_STEP1):
            continue
        p = os.path.join(d, "segmented_objects", f"{name}_nonprojected_mask.png")
        if not os.path.exists(p):
            hits = glob.glob(os.path.join(d, "segmented_objects", name, "*nonprojected_mask.png"))
            if not hits:
                continue
            p = hits[0]
        out[name] = load_mask(p, shape)
        rec.append({"name": name, "phrase": phrase, "px": int(out[name].sum())})
    return out, {"source": f"team Step 1 output {d}", "objects": rec}


def _gpt_env(cfg):
    env = {}
    if cfg["gpt"].get("ledger"):
        env["OCCFILL_GPT_LEDGER"] = resolve(cfg["gpt"]["ledger"])
    env["OCCFILL_GPT_STOP_USD"] = str(cfg["gpt"].get("stop_usd", 1.0))
    return env


def from_team_step1(cfg, rgb_path, work, shape, extra=(), captions=None, log=None):
    d = os.path.join(work, "team_step1")
    os.makedirs(d, exist_ok=True)
    args = [resolve(cfg["repos"]["team"]), os.path.abspath(rgb_path), d, cfg["gpt"]["version"]]
    if extra:
        args += ["--extra", ",".join(extra)]
    if captions:
        args += ["--captions", ",".join(captions)]
    run_worker(cfg, "team_step1", "team_step1_detect.py", args, cwd=d, extra_env=_gpt_env(cfg), log=log)
    det = json.load(open(os.path.join(d, "detections.json")))
    out = {o["name"]: load_mask(os.path.join(d, f"{o['name']}.png"), shape) for o in det["objects"]}
    for o in det["objects"]:
        o["score"] = o["logit"]
    return out, {"source": "team Step 1 code (GPT -> GroundingDINO -> SAM2)", **det}


def from_gsam(cfg, rgb_path, work, shape, extra=(), objects=None, log=None):
    d = os.path.join(work, "gsam")
    os.makedirs(d, exist_ok=True)
    if objects is None:
        run_worker(cfg, "gsam", "gpt_objects.py", [os.path.abspath(rgb_path), "gpt-" + cfg["gpt"]["version"],
                                                     os.path.join(d, "gpt_objects.json")], cwd=d, extra_env=_gpt_env(cfg), log=log)
        objects = json.load(open(os.path.join(d, "gpt_objects.json")))["objects"]
    prompts = list(dict.fromkeys(list(objects) + list(extra)))
    run_worker(cfg, "gsam", "gsam_worker.py", [os.path.abspath(rgb_path), d, cfg["weights"]["gdino"], resolve(cfg["weights"]["sam2"])] + prompts,
               log=log)
    out, info = from_npz(d, shape, prompts, extra, prefix="gsam_")
    return out, {"source": "fallback GPT -> GroundingDINO -> SAM2", **info}


def from_npz(d, shape, prompts=None, extra=(), prefix="", min_score=0.0):
    """instances saved as <d>/<prefix><prompt>.npz (masks, scores), e.g. by gsam_worker.py or seraph/sam3_text_worker.py;
    team Step 1 overlap pruning (> 0.8 of the smaller mask inside another -> the smaller one is dropped)"""
    if prompts is None:
        prompts = [os.path.basename(f)[len(prefix):-4].replace("_", " ") for f in sorted(glob.glob(os.path.join(d, f"{prefix}*.npz")))]
    inst = []
    for p in prompts:
        z = np.load(os.path.join(d, f"{prefix}{p.replace(' ', '_')}.npz"))
        for m, s in zip(z["masks"], z["scores"]):
            if s < min_score and p not in extra:
                continue
            if m.shape != tuple(shape):
                from PIL import Image
                m = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((shape[1], shape[0]), Image.NEAREST)) > 127
            inst.append({"phrase": p, "score": float(s), "mask": m})
    keep = [True] * len(inst)
    for i, a in enumerate(inst):
        for j, b in enumerate(inst):
            if i == j or not keep[i] or not keep[j] or a["phrase"] in extra or b["phrase"] in extra:
                continue
            inter = (a["mask"] & b["mask"]).sum()
            if inter > 0.8 * min(a["mask"].sum(), b["mask"].sum()):
                keep[j if a["mask"].sum() > b["mask"].sum() else i] = False
    out, rec, cnt = {}, [], {}
    for k, o in zip(keep, inst):
        if not k:
            continue
        base = o["phrase"].replace(" ", "_")
        n = f"{base}_{cnt.get(base, 0)}"
        cnt[base] = cnt.get(base, 0) + 1
        out[n] = o["mask"]
        rec.append({"name": n, "phrase": o["phrase"], "score": o["score"], "px": int(o["mask"].sum())})
    return out, {"source": f"instances in {d}", "prompts": prompts, "objects": rec}


def split_removal(masks, rec, text, grow_px, min_score=0.5):
    """take the removal text's instances out of `masks`; returns (objects, removal_mask, info)"""
    words = text.lower()
    is_rm = {o["name"]: (o.get("phrase", o["name"]).lower() in words or words in o.get("phrase", o["name"]).lower())
             for o in rec["objects"]}
    cand = [(o.get("score", 1.0), o["name"]) for o in rec["objects"] if is_rm.get(o["name"])]
    use = [n for s, n in cand if s >= min_score]
    fallback = False
    if not use and cand:
        use, fallback = [max(cand)[1]], True
    if not use:
        raise RuntimeError(f"--remove '{text}': no detection of that text")
    robot = np.zeros_like(next(iter(masks.values())))
    for n in use:
        robot |= masks[n]
    objs = {n: m for n, m in masks.items() if not is_rm.get(n) and (m & robot).sum() < 0.5 * m.sum()}
    allo = np.zeros_like(robot)
    for m in objs.values():
        allo |= m
    final = ndimage.binary_fill_holes(robot) & ~allo
    grown = final | (ndimage.binary_dilation(final, iterations=grow_px) & ~allo)
    info = {"text": text, "instances": use, "fallback_best_instance": fallback, "candidates": [n for _, n in cand],
            "raw_px": int(robot.sum()), "final_px": int(grown.sum()),
            "objects_dropped_inside_removal": [n for n in masks if not is_rm.get(n) and n not in objs]}
    return objs, grown, info
