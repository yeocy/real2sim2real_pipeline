"""Depth helpers run in the orchestrator: fit ring, RANSAC plane, MoGe scale + shift (same arithmetic as the earlier
robot-removal scripts bg_depth_A.py / final_eval_A.py)."""
import numpy as np
from scipy import ndimage


def rays(shape, cam):
    H, W = shape
    vv, uu = np.mgrid[0:H, 0:W]
    return np.stack([(uu + 0.5 - cam["cx"]) / cam["fx"], (vv + 0.5 - cam["cy"]) / cam["fy"], np.ones((H, W))], -1)


def fit_ring(hole, depth, exclude, fcfg):
    ring = ndimage.binary_dilation(hole, iterations=fcfg["ring_outer_px"]) & ~ndimage.binary_dilation(hole, iterations=fcfg["ring_inner_px"])
    if exclude is not None:
        ring &= ~ndimage.binary_dilation(exclude, iterations=3)
    return ring & (depth > 0)


def plane_depth(points, ray, fcfg, seed=0):
    """RANSAC plane (fcfg plane_samples, plane_inlier_m), PCA refit; returns depth along every pixel ray and info"""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(fcfg["plane_samples"]):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        k = int((np.abs((points - a) @ n) < fcfg["plane_inlier_m"]).sum())
        if best is None or k > best[0]:
            best = (k, a, n)
    inl = np.abs((points - best[1]) @ best[2]) < fcfg["plane_inlier_m"]
    c0 = points[inl].mean(0)
    n = np.linalg.eigh(np.cov((points[inl] - c0).T))[1][:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (c0 @ n) / (ray @ n)
    return t, {"points": int(len(points)), "inliers": int(inl.sum()), "normal": n.round(4).tolist()}


def moge_corrected(mg, depth, ring):
    ok = ring & np.isfinite(mg)
    (sc, sh), *_ = np.linalg.lstsq(np.stack([mg[ok], np.ones(ok.sum())], 1), depth[ok], rcond=None)
    rmse = float(np.sqrt(((sc * mg[ok] + sh - depth[ok]) ** 2).mean()))
    return sc * mg + sh, {"scale": float(sc), "shift_m": float(sh), "ring_points": int(ok.sum()), "ring_rmse_m": rmse}
