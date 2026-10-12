"""
Portions adapted from OMNI-DC (https://github.com/princeton-vl/OMNI-DC), Copyright (c) 2024, Princeton University.
BSD 3-Clause License; see THIRD_PARTY_NOTICES.md.

OMNI-DC v1.1 worker (env: envs.omnidc; cwd = <OMNI-DC>/src; PYTHONPATH = stubs/omnidc, import-only mmcv / mmseg stubs).
Model config of src/testing_scripts/demo.sh; zeros in the input depth = unknown; full resolution, fp32.
python omnidc_worker.py <model_id> <rgb.png> <depth_with_holes.npy> <out_pred.npy>
"""
import os
import sys

MID, RGB, DEP, OUT = sys.argv[1:5]
sys.argv = ["demo.py", "--max_depth", "300.0", "--data_normalize_median", "1", "--num_resolution", "3",
            "--multi_resolution_learnable_gradients_weights", "uniform", "--load_dav2", "1", "--gpus", "0",
            "--GRU_iters", "1", "--optim_layer_input_clamp", "1.0", "--depth_activation_format", "exp",
            "--whiten_sparse_depths", "1", "--gru_internal_whiten_method", "median", "--backbone_mode", "rgbd",
            "--pred_confidence_input", "1"]
sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), "model")]
from config import args  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torchvision.transforms as T  # noqa: E402
from PIL import Image  # noqa: E402
from model.ognidc import OGNIDC  # noqa: E402

net = OGNIDC.from_pretrained(MID, args=args).cuda().eval()
t_rgb = T.Compose([T.ToTensor(), T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
div = int(4 * 2 ** (args.num_resolution - 1))
dep = np.load(DEP).astype(np.float32)
rgb = t_rgb(Image.open(RGB).convert("RGB"))[None]
d = torch.from_numpy(dep)[None, None]
_, _, H, W = rgb.shape
Hn, Wn = -(-H // div) * div, -(-W // div) * div
rgb = F.pad(rgb, (0, Wn - W, 0, Hn - H)).cuda()
d = F.pad(d, (0, Wn - W, 0, Hn - H)).cuda()
with torch.no_grad():
    out = net({"rgb": rgb, "dep": d, "K": torch.eye(3)[None].cuda(), "pattern": 0})
pred = out["pred"][..., :H, :W].float().squeeze().cpu().numpy()
np.save(OUT, pred)
print(f"[omnidc] {int((dep <= 0).sum())} unknown px -> {OUT}")
