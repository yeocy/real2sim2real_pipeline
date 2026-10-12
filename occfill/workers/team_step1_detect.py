"""
Object masks with the team pipeline's own Step 1 code (env: envs.team_step1; the team repo is imported read-only and
nothing is written into it). Runs exactly these RealWorldExtractor sub-steps, in its order and with its constants:
  _load_and_resize_image (1600 px long edge) -> _infer_captions_if_needed (GPT object list, team prompt)
  -> _parse_detected_objects -> _predict_boxes_with_gsam (GroundingDINO SwinT, box 0.30 / text 0.25)
  -> _postprocess_boxes_and_masks (box pruning, SAM2 best-score mask, small-object removal, > 0.8 overlap pruning)
  -> _assign_object_names
The floor / wall / depth / mounting sub-steps of Step 1 are not run (not needed for masks).
Extra categories (e.g. the text to remove) can be appended to GPT's list with --extra "robot arm".
cwd = the output dir (the team GPT class writes its query logs to ./logs). The key comes from $OPENAI_API_KEY only.
Optional cost log: $OCCFILL_GPT_LEDGER (JSON lines, gpt-5.1 prices) with $OCCFILL_GPT_STOP_USD.

python team_step1_detect.py <team_repo> <image.png> <out_dir> <gpt_version> [--extra "a,b"] [--captions "a,b"]
-> <out_dir>/<name>.png (masks at the input image size), detections.json
"""
import json
import os
import shutil
import sys
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image

TEAM, IMG, OUT, VER = sys.argv[1:5]
opt = lambda k: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else None
EXTRA = [x.strip() for x in (opt("--extra") or "").split(",") if x.strip()]
CAPS = [x.strip() for x in (opt("--captions") or "").split(",") if x.strip()]
sys.path.insert(0, TEAM)


def _stub(modname, attrs):
    """import-only placeholder for a dependency of extraction.py that the detection sub-steps never call (e.g. UniDepth
    when it is not installed in the team env); using it raises"""
    import importlib.util
    import types
    if importlib.util.find_spec(modname.split(".")[0]) is not None:
        return
    def _missing(*a, **k):
        raise RuntimeError(f"{modname} is not installed (stubbed by occfill; not needed for masks)")
    parts = modname.split(".")
    for i in range(1, len(parts) + 1):
        sys.modules.setdefault(".".join(parts[:i]), types.ModuleType(".".join(parts[:i])))
    for a in attrs:
        setattr(sys.modules[modname], a, type(a, (), {"__init__": _missing, "from_pretrained": staticmethod(_missing)}))


_stub("unidepth.models", ["UniDepthV2"])
from our_method.pipeline.extraction import RealWorldExtractor  # noqa: E402
from our_method.models.grounded_sam_v2 import GroundedSAMv2  # noqa: E402

os.makedirs(OUT, exist_ok=True)
work = os.path.join(OUT, "step1_work")
os.makedirs(work, exist_ok=True)
src = os.path.join(work, "input.png")
shutil.copy(IMG, src)
W0, H0 = Image.open(src).size

ext = RealWorldExtractor.__new__(RealWorldExtractor)
ext.verbose = False
ext.input_path = src
ext.captions = set(CAPS) if CAPS else None
ext._load_and_resize_image()
if ext.captions is None:
    from our_method.models.gpt import GPT
    gpt = GPT(api_key=os.environ["OPENAI_API_KEY"], version=VER)
    ledger, stop = os.environ.get("OCCFILL_GPT_LEDGER"), float(os.environ.get("OCCFILL_GPT_STOP_USD", "1.0"))
    orig = gpt.client.responses.create

    def guarded(**kw):
        if ledger and os.path.exists(ledger):
            tot = sum(json.loads(l)["usd"] for l in open(ledger) if l.strip())
            if tot >= stop:
                raise RuntimeError(f"GPT budget stop: ledger total ${tot:.4f} >= ${stop}")
        t = time.time()
        r = orig(**kw)
        if ledger:
            u = r.usage
            cached = getattr(getattr(u, "input_tokens_details", None), "cached_tokens", 0) or 0
            usd = ((u.input_tokens - cached) * 1.25 + cached * 0.125 + u.output_tokens * 10.0) / 1e6
            with open(ledger, "a") as f:
                f.write(json.dumps({"t": time.strftime("%H:%M:%S"), "tag": "occfill_team_step1", "model": kw.get("model"),
                                    "input": u.input_tokens, "cached": cached, "output": u.output_tokens,
                                    "usd": round(usd, 5), "s": round(time.time() - t, 1)}) + "\n")
        return r
    gpt.client.responses.create = guarded
    ext.gpt = gpt
    ext._infer_captions_if_needed()
    if ext.captions is None:
        sys.exit("GPT returned no object list")
ext.captions = set(ext.captions) | set(EXTRA)
ext._parse_detected_objects()
ext.fm = SimpleNamespace(gsam=GroundedSAMv2())
ext._predict_boxes_with_gsam()
ext._postprocess_boxes_and_masks()
ext._assign_object_names()
rec = {"captions": sorted(ext.captions), "extra": EXTRA, "objects": []}
for name, phrase, logit, m in zip(ext.names, ext.phrases, ext.logits.tolist(), ext.masks):
    mm = Image.fromarray(np.asarray(m).astype(np.uint8) * 255).resize((W0, H0), Image.NEAREST)
    mm.save(os.path.join(OUT, f"{name}.png"))
    rec["objects"].append({"name": name, "phrase": phrase, "logit": float(logit), "px": int((np.array(mm) > 127).sum())})
json.dump(rec, open(os.path.join(OUT, "detections.json"), "w"), indent=2)
print(f"[team_step1] {len(rec['objects'])} masks: {[o['name'] for o in rec['objects']]}")
