"""
SAM3 text masks (transformers Sam3Model). Runs where SAM3 is installed (on our side only the SERAPH cluster); the
output is read by occfill with --masks-npz <out_dir>. Call and thresholds as in the robot-removal experiments.
python sam3_text_worker.py <sam3_model_dir> <image.png> <out_dir> <prompt> [<prompt> ...]
-> <out_dir>/<prompt>.npz (masks, scores; every instance with score >= 0.2), summary.json
"""
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

MDIR, IMG, OUT = sys.argv[1:4]
prompts = sys.argv[4:]
os.makedirs(OUT, exist_ok=True)
model = Sam3Model.from_pretrained(MDIR, dtype=torch.bfloat16).to("cuda").eval()
proc = Sam3Processor.from_pretrained(MDIR)
img = Image.open(IMG).convert("RGB")
summ = {}
for p in prompts:
    x = proc(images=img, text=p, return_tensors="pt").to("cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        o = model(**x)
    r = proc.post_process_instance_segmentation(o, threshold=0.2, mask_threshold=0.5, target_sizes=[img.size[::-1]])[0]
    masks = r["masks"].cpu().numpy().astype(bool) if len(r["masks"]) else np.zeros((0, img.size[1], img.size[0]), bool)
    scores = r["scores"].float().cpu().numpy() if len(r["masks"]) else np.zeros(0)
    np.savez_compressed(os.path.join(OUT, f"{p.replace(' ', '_')}.npz"), masks=masks, scores=scores)
    summ[p] = {"n": int(len(scores)), "scores": [round(float(s), 3) for s in scores]}
    print(f"[sam3] '{p}': {summ[p]}", flush=True)
json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
