"""LaMa worker (env: envs.lama, simple-lama-inpainting 0.1.2, big-lama TorchScript; weights from $LAMA_MODEL).
Full-image call as in the earlier runs; the caller composites the result inside the hole.
python lama_worker.py <image.png> <hole.png> <out.png>"""
import sys

import numpy as np
from PIL import Image
from simple_lama_inpainting import SimpleLama

img_p, hole_p, out_p = sys.argv[1:4]
img = Image.open(img_p).convert("RGB")
a = np.array(img)
hole = np.array(Image.open(hole_p).convert("L")) > 127
out = np.array(SimpleLama()(img, Image.fromarray(hole.astype(np.uint8) * 255)))[:a.shape[0], :a.shape[1]]
Image.fromarray(out).save(out_p)
print(f"[lama] hole {int(hole.sum())} px -> {out_p}")
