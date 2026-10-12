"""Input / output helpers. Formats:
  RGB     PNG/JPG (H, W, 3)
  depth   .npy, (H, W) or (H, W, 1) float, metres; 0 or NaN = unknown
  camera  JSON with "intrinsics": {"fx", "fy", "cx", "cy"} (team camera_info.json), or top-level fx/fy/cx/cy, or "K"
  masks   PNG, > 127 = inside; resized (nearest) to the RGB size if needed
"""
import json

import numpy as np
from PIL import Image


def load_rgb(p):
    return np.array(Image.open(p).convert("RGB"))


def load_depth(p):
    d = np.load(p).astype(np.float32)
    if d.ndim == 3:
        d = d[..., 0]
    d[~np.isfinite(d)] = 0
    return d


def load_camera(p):
    j = json.load(open(p))
    c = j.get("intrinsics", j)
    if "K" in c and "fx" not in c:
        K = np.array(c["K"], float)
        return {"fx": K[0, 0], "fy": K[1, 1], "cx": K[0, 2], "cy": K[1, 2]}
    return {k: float(c[k]) for k in ("fx", "fy", "cx", "cy")}


def load_mask(p, shape=None):
    im = Image.open(p).convert("L")
    if shape is not None and im.size != (shape[1], shape[0]):
        im = im.resize((shape[1], shape[0]), Image.NEAREST)
    return np.array(im) > 127


def save_mask(p, m):
    Image.fromarray(m.astype(np.uint8) * 255).save(p)


def save_rgb(p, a):
    Image.fromarray(np.asarray(a).clip(0, 255).astype(np.uint8)).save(p)


def dump(p, obj):
    with open(p, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
