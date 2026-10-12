"""
Fallback detector without the team code (env: envs.gsam; transformers GroundingDINO + SAM2), as robot removal B2:
GroundingDINO boxes (box 0.30, text 0.25) per text prompt -> each box -> SAM2 box prompt (best of 3) -> mask.
python gsam_worker.py <image.png> <out_dir> <gdino_id> <sam2_ckpt> <prompt> [<prompt> ...]
-> <out_dir>/gsam_<prompt>.npz (masks, scores, boxes)
"""
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

IMG, OUT, GD, CKPT = sys.argv[1:5]
prompts = sys.argv[5:]
os.makedirs(OUT, exist_ok=True)
img = Image.open(IMG).convert("RGB")
proc = AutoProcessor.from_pretrained(GD)
det = AutoModelForZeroShotObjectDetection.from_pretrained(GD).cuda().eval()
sam = SAM2ImagePredictor(build_sam2("sam2_hiera_l.yaml", CKPT, device="cuda"))
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    sam.set_image(np.array(img))
summ = {}
for p in prompts:
    x = proc(images=img, text=p.lower() + ".", return_tensors="pt").to("cuda")
    with torch.no_grad():
        o = det(**x)
    r = proc.post_process_grounded_object_detection(o, x.input_ids, box_threshold=0.30, text_threshold=0.25,
                                                    target_sizes=[img.size[::-1]])[0]
    boxes, sc = r["boxes"].cpu().numpy(), r["scores"].cpu().numpy()
    ms = []
    for b in boxes:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            m, s, _ = sam.predict(box=b.astype(np.float32), multimask_output=True)
        ms.append(m[int(np.argmax(s))] > 0)
    masks = np.array(ms, bool) if ms else np.zeros((0, img.size[1], img.size[0]), bool)
    np.savez_compressed(f"{OUT}/gsam_{p.replace(' ', '_')}.npz", masks=masks, scores=sc, boxes=boxes)
    summ[p] = {"n": int(len(sc)), "scores": [round(float(v), 3) for v in sc]}
    print(f"[gsam] '{p}': {summ[p]}", flush=True)
json.dump(summ, open(f"{OUT}/gsam_summary.json", "w"), indent=1)
