"""
Command line:
  python -m occfill --rgb camera_rgb.png --depth camera_depth.npy --camera camera_info.json --out out/ [options]
Only RGB + depth + camera are required; masks come from the team Step 1 code unless given.
"""
import argparse
import json
import os

from . import config as C
from .pipeline import run


def main(argv=None):
    p = argparse.ArgumentParser(prog="occfill", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rgb", required=True, help="RGB image (PNG/JPG)")
    p.add_argument("--depth", required=True, help="depth .npy in metres, (H, W) or (H, W, 1); 0 / NaN = unknown")
    p.add_argument("--camera", required=True, help="camera JSON: intrinsics fx, fy, cx, cy (team camera_info.json) or K")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--config", default=None, help="YAML config (envs, repos, weights); default: ./config.yaml if present")
    g = p.add_argument_group("masks (optional; default = automatic)")
    g.add_argument("--detector", choices=["team_step1", "gsam"], default="team_step1",
                   help="automatic masks: team Step 1 code (default) or the fallback GPT -> GroundingDINO -> SAM2")
    g.add_argument("--step1-dir", default=None, help="use the masks of an existing team Step 1 output instead")
    g.add_argument("--masks-npz", default=None, help="instances as <prompt>.npz (masks, scores), e.g. SAM3 text masks from "
                                                    "seraph/sam3_text_worker.py")
    g.add_argument("--mask", action="append", metavar="NAME=PATH", help="manual visible mask (repeatable)")
    g.add_argument("--target", action="append", help="fill only these objects (default: every object judged occluded)")
    g.add_argument("--occluder-mask", default=None, help="manual occluder mask for the depth hole (objects mode)")
    g.add_argument("--remove", default=None, metavar="TEXT", help='remove mode: erase what TEXT detects, e.g. "robot arm"')
    g.add_argument("--remove-mask", default=None, help="remove mode with a given region (used as is)")
    d = p.add_argument_group("depth")
    d.add_argument("--depth-bg", choices=["omnidc", "moge"], default="omnidc", help="depth of the filled region")
    d.add_argument("--plane-mask", default=None, help="pixels of a flat support (e.g. table): plane depth there")
    d.add_argument("--plane-text", default=None, help='remove mode: detect the plane mask by text on the filled image, e.g. "table"')
    d.add_argument("--ring-exclude-mask", default=None, help="exclude these pixels from the plane / MoGe fit ring "
                                                              "(default: all object masks)")
    d.add_argument("--object-depth", default=None, help="external depth .npy pasted last (e.g. a SAM 3D render)")
    d.add_argument("--object-depth-mask", default=None, help="where --object-depth is valid")
    p.add_argument("--keep-work", action="store_true", help="keep intermediate files (out/work)")
    a = p.parse_args(argv)
    if a.config is None and os.path.exists("config.yaml"):
        a.config = "config.yaml"
    cfg = C.load(a.config)
    s = run(cfg, a)
    print(json.dumps({k: v for k, v in s.items() if k in ("mode", "objects", "occluded", "truncated", "targets", "seconds")},
                     ensure_ascii=False))
