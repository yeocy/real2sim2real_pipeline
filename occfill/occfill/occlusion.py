"""
Automatic occlusion / truncation judgement per object (rule as specified: ring pixels >= 1 cm in front -> occluder,
assigned to the mask covering them; the 1 % noise floor and the 10 % "large" flag are additions):
  ring      = pixels within `ring_px` outside the object's visible mask
  occluding = ring pixels whose depth is at least `in_front_m` closer than the depth of the nearest object pixel
  occluder  = every other mask (object or removal region) covering occluding pixels; pixels covered by no mask
              -> "unknown" (e.g. food the detector was told to ignore). Listed when it covers >= `occluder_min_share`
              of the ring (noise floor)
  occluded  = at least one occluder listed
  large_occlusion = occluding share of the ring >= `large_share` (the survey's fill trigger; information only)
  truncated = the mask comes within `border_px` of the image border (per side)
"""
import numpy as np
from scipy import ndimage


def judge(name, mask, others, depth, rules):
    H, W = mask.shape
    ring = ndimage.binary_dilation(mask, iterations=rules["ring_px"]) & ~mask
    valid = depth > 0
    # nearest object pixel with a valid depth, for every pixel
    src = mask & valid
    rec = {"name": name, "mask_px": int(mask.sum()), "ring_px": int(ring.sum())}
    if src.sum() == 0 or ring.sum() == 0:
        rec.update(occluded=False, occluders=[], occluding_share=0.0, large_occlusion=False)
    else:
        idx = ndimage.distance_transform_edt(~src, return_distances=False, return_indices=True)
        d_obj = depth[idx[0], idx[1]]
        occl = ring & valid & (depth < d_obj - rules["in_front_m"])
        share = float(occl.sum() / ring.sum())
        cnt = {}
        covered = np.zeros_like(mask)
        for on, om in others.items():
            k = int((occl & om).sum())
            covered |= om
            if k:
                cnt[on] = k
        unk = int((occl & ~covered).sum())
        if unk:
            cnt["unknown"] = unk
        occluders = [{"name": k, "px": v, "ring_share": v / ring.sum()} for k, v in sorted(cnt.items(), key=lambda x: -x[1])
                     if v / ring.sum() >= rules["occluder_min_share"]]
        rec.update(occluded=bool(occluders), occluding_share=share, large_occlusion=share >= rules["large_share"],
                   occluders=occluders)
    b = rules["border_px"]
    sides = {"top": mask[:b].any(), "bottom": mask[H - b:].any(), "left": mask[:, :b].any(), "right": mask[:, W - b:].any()}
    rec.update(truncated=bool(any(sides.values())), truncated_sides=[k for k, v in sides.items() if v])
    return rec


def occluder_mask(rec, masks):
    """union of the listed occluders' masks (unknown occluders have no mask)"""
    out = None
    for o in rec.get("occluders", []):
        if o["name"] in masks:
            out = masks[o["name"]].copy() if out is None else out | masks[o["name"]]
    return out
