"""Configuration loading: YAML file merged over built-in defaults; "~" expanded, "*" resolved with glob."""
import copy
import glob
import os

import yaml

DEFAULTS = {
    "conda_prefix": "~/miniconda3",
    "envs": {},
    "mem_limit_gb": {},
    "repos": {},
    "hf_home": None,
    "weights": {},
    "gpt": {"version": "5.1", "ledger": None, "stop_usd": 1.0},
    "occlusion": {"ring_px": 5, "in_front_m": 0.01, "large_share": 0.10, "occluder_min_share": 0.01, "border_px": 2},
    "fill": {"lama_hole_dilate_px": 5, "depth_hole_dilate_px": 3, "remove_grow_px": 6, "ring_outer_px": 40,
             "ring_inner_px": 2, "plane_inlier_m": 0.01, "plane_samples": 500,
             "occluder_gap_px": 2, "synergy_seed": 0, "synergy_fallback_ratio": 0.5},
}


def _merge(a, b):
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def resolve(p):
    """expand ~ and glob patterns; returns the input unchanged for non-path strings (e.g. HF ids)"""
    if not isinstance(p, str):
        return p
    q = os.path.expanduser(p)
    if any(c in q for c in "*?["):
        hits = sorted(glob.glob(q))
        if not hits:
            raise FileNotFoundError(f"config path pattern matches nothing: {p}")
        q = hits[0]
    return q


def load(path=None):
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path) as f:
            cfg = _merge(cfg, yaml.safe_load(f))
    return cfg


def env_python(cfg, model):
    env = cfg["envs"].get(model)
    if not env:
        raise KeyError(f"config: envs.{model} is not set")
    py = os.path.join(resolve(cfg["conda_prefix"]), "envs", env, "bin", "python")
    if not os.path.exists(py):
        raise FileNotFoundError(f"conda env '{env}' for {model} not found ({py})")
    return py
