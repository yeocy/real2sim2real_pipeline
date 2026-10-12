"""MoGe v1 worker (env: envs.moge, MoGe @ a8c3734). python moge_worker.py <model_id_or_path> <image.png> <out_depth.npy>
Depth in MoGe's own scale (the caller fits scale + shift to the measured depth)."""
import sys

import numpy as np
import torch
from moge.model.v1 import MoGeModel
from PIL import Image

mid, img_p, out_p = sys.argv[1:4]
model = MoGeModel.from_pretrained(mid).cuda().eval()
x = torch.tensor(np.array(Image.open(img_p).convert("RGB")) / 255.0, dtype=torch.float32).permute(2, 0, 1).cuda()
with torch.no_grad():
    d = model.infer(x)["depth"].float().cpu().numpy()
np.save(out_p, d.astype(np.float32))
print(f"[moge] median {float(np.nanmedian(d[np.isfinite(d)])):.3f} -> {out_p}")
