"""
Adapted from SynergyAmodal (https://github.com/imlixinyang/SynergyAmodal), licensed under CC BY-NC-SA 4.0
(https://creativecommons.org/licenses/by-nc-sa/4.0/). Changes: headless two-stage deocclude() from app.py with given
masks, fp16, mmap checkpoint loading, local SD2 mirror, stage-1 fallback check. This file is distributed under
CC BY-NC-SA 4.0, non-commercial research use only (see LICENSE.md in this folder).

SynergyAmodal (DeoccAnything) headless: the same two-stage inference as app.py's deocclude_button_click (512 px
full-image pass, then a crop-and-refine pass seeded with the first result), with our SAM2 visible masks instead of
ZIM clicks, and three changes to fit 8 GB / 31 GB RAM:
  - the 15.5 GB Lightning checkpoint is read with torch.load(mmap=True) on the CPU (app.py maps it straight to the GPU)
    and only the model weights are loaded; EMA weights are copied into the UNet as in app.py
  - "stabilityai/stable-diffusion-2-inpainting" (no longer public) is redirected to a local mirror snapshot
    (configs, tokenizer, fp16 safetensors); every weight is then overwritten by the checkpoint (strict=True)
  - models are cast to fp16 and run under fp16 autocast
UI defaults of app.py: cfg_image 1, cfg_text 1, local_noise_strength 1, erode_kernel_size 1, caption "".

Worker (env: envs.synergy, cwd = <SynergyAmodal repo>; run with python -I as in the earlier runs):
  python synergy_worker.py <sd2_mirror_dir> <ldm.ckpt> <vae.ckpt> <out_dir> <name>:<image.png>:<visible_mask.png>[:<caption>] ...
Writes <out_dir>/<name>/{amodal_rgba.png, amodal_rgb_white.png, amodal_mask.png, run.json}
env OCCFILL_SYNERGY_SEED (default 0), OCCFILL_SYNERGY_FALLBACK (default 0.5; 0 = no stage-1 fallback)
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from PIL import Image

SD2, LDM, VAE, OUT = sys.argv[1:5]
SEED = int(os.environ.get("OCCFILL_SYNERGY_SEED", "0"))
FALLBACK = float(os.environ.get("OCCFILL_SYNERGY_FALLBACK", "0.5"))     # 0 = off
JOBS = [a.split(":") for a in sys.argv[5:]]   # name:image:mask[:caption]
sys.path.insert(0, os.getcwd())

import diffusers  # noqa: E402
_orig_fp = diffusers.StableDiffusionInpaintPipeline.from_pretrained.__func__


def _from_pretrained(cls, name, *a, **k):
    if name == "stabilityai/stable-diffusion-2-inpainting":
        name, k = SD2, dict(k, variant="fp16", local_files_only=True, safety_checker=None, requires_safety_checker=False)
    return _orig_fp(cls, name, *a, **k)


diffusers.StableDiffusionInpaintPipeline.from_pretrained = classmethod(_from_pretrained)

from trainer_deocclusion_pseudo import InpaintingTrainer  # noqa: E402
from trainer_deocclusion_pseudo_decoder import RGBADecoderTrainer  # noqa: E402
from utils import crop_and_resize, move_to, put_back  # noqa: E402

dev = "cuda"
dilate_opt = lambda x, kernel_size=5: F.max_pool2d(x[None], kernel_size=kernel_size, stride=1, padding=kernel_size // 2)[0]


def load(cls, ckpt, **kw):
    sd = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=False)
    m = cls(**kw) if kw else cls(OmegaConf.create(sd["hyper_parameters"]))
    m.load_state_dict(sd["state_dict"], strict=True)
    del sd
    return m


t0 = time.time()
system = load(InpaintingTrainer, LDM, opt=OmegaConf.load("configs/inpainter_ours_pseudo.yaml"))
system.model_ema.load_ema_params(system.unet)
del system.model_ema
mask_decoder = load(RGBADecoderTrainer, VAE)
mask_decoder.model_ema.load_ema_params(mask_decoder.vae.decoder)
del mask_decoder.model_ema, mask_decoder.vae.encoder
system = system.half().to(dev).eval()
mask_decoder = mask_decoder.half().to(dev).eval()
t_load = time.time() - t0
print(f"[synergy] models loaded in {t_load:.0f}s, GPU {torch.cuda.memory_allocated()/1e9:.2f} GB")


@torch.no_grad()
def postprocess_latent(latent, *args):
    return mask_decoder.vae.decode(latent).sample.sigmoid().round(),


@torch.no_grad()
def deocclude(image_np, mask_np, caption="", cfg_image=1.0, cfg_text=1.0, strength=1.0, erode=1):
    image = torch.from_numpy(image_np).permute(2, 0, 1).float() / 255.
    modal_mask = 1 - dilate_opt(1 - torch.from_numpy(mask_np).float()[None], erode)[0]
    image_size = 512
    H, W = image.shape[1:]
    s = image_size / max(H, W)
    allt = torch.cat([image, modal_mask[None]], 0)
    allt = F.interpolate(allt[None], size=(int(H * s), int(W * s)), mode="bilinear", align_corners=False)[0]
    allt = F.pad(allt, (0, image_size - allt.shape[-1], 0, image_size - allt.shape[-2]), value=0)
    img, mm = allt.split([3, 1], 0)
    mm = (mm > 0.5).float()
    batch = move_to({"image": img[None], "modal_mask": mm[None], "caption": [caption]}, dev)
    with torch.autocast("cuda", dtype=torch.float16):
        a_img, a_mask = system.inference(batch, cfg_image=cfg_image, cfg_text=cfg_text,
                                         postprocess_latent=postprocess_latent)
    rgba = torch.cat([a_img, a_mask], 1)[0].float().cpu()[:, :int(H * s), :int(W * s)]
    rgba = F.interpolate(rgba[None], size=(H, W), mode="bilinear", align_corners=False)[0]
    a_img, a_mask = rgba.split([3, 1], 0)
    a_mask = (a_mask > 0.5).float()
    a_img = a_img * a_mask + (1 - a_mask)
    stage1 = torch.cat([a_img, a_mask], 0).permute(1, 2, 0).mul(255).numpy().astype(np.uint8)
    # coarse-to-fine
    image = torch.from_numpy(image_np).permute(2, 0, 1).float() / 255.
    modal_mask = 1 - dilate_opt(1 - torch.from_numpy(mask_np).float()[None], erode)[0]
    cropped, bbox = crop_and_resize(torch.cat([image, modal_mask[None], a_img], 0), a_mask[0], min_size=256,
                                    padding_value=0)
    c_img, c_mm, c_a = cropped.split([3, 1, 3], 0)
    c_mm = (c_mm > 0.5).float()
    batch = move_to({"image": c_img[None], "modal_mask": c_mm[None], "caption": [caption]}, dev)
    with torch.autocast("cuda", dtype=torch.float16):
        init = system.latent_scale_fn(system.vae.encode(c_a[None].contiguous().to(dev).half() * 2 - 1))
        c_out, c_mask = system.inference(batch, cfg_image=cfg_image, cfg_text=cfg_text,
                                         postprocess_latent=postprocess_latent, strength=strength, initial_latent=init)
    c_rgba = torch.cat([c_out, c_mask], 1)[0].float().cpu()
    rgba = put_back(c_rgba, H, W, bbox)
    rgba[3] = (rgba[3] > 0.5).float()
    return rgba.permute(1, 2, 0).mul(255).numpy().astype(np.uint8), stage1


for job in JOBS:
    name, img_p, mask_p = job[:3]
    caption = job[3] if len(job) > 3 else ""
    d = f"{OUT}/{name}"
    os.makedirs(d, exist_ok=True)
    image_np = np.array(Image.open(img_p).convert("RGB"))
    mask_np = (np.array(Image.open(mask_p).convert("L")) > 127).astype(np.uint8)
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    rgba, stage1 = deocclude(image_np, mask_np, caption=caption)
    dt = time.time() - t
    # occfill addition (after the induction auto-mask failure): stage 2 (crop + refine) can lose most of the completion
    # that stage 1 produced; if stage 2 adds less than FALLBACK x stage 1's pixels outside the visible mask, stage 1 is used
    vis = mask_np > 0
    h1 = int(((stage1[..., 3] > 127) & ~vis).sum())
    h2 = int(((rgba[..., 3] > 127) & ~vis).sum())
    used = "stage2"
    if FALLBACK > 0 and h1 > 0 and h2 < FALLBACK * h1:
        rgba, used = stage1, "stage1 (fallback)"
    m = rgba[..., 3] > 127
    white = np.where(m[..., None], rgba[..., :3], 255).astype(np.uint8)
    Image.fromarray(rgba).save(f"{d}/amodal_rgba.png")
    Image.fromarray(white).save(f"{d}/amodal_rgb_white.png")
    Image.fromarray(m.astype(np.uint8) * 255).save(f"{d}/amodal_mask.png")
    peak = torch.cuda.max_memory_allocated() / 1e9
    json.dump({"s": dt, "load_s": t_load, "torch_peak_gb": peak, "image": img_p, "visible_mask": mask_p,
               "caption": caption, "seed": SEED, "added_px_stage1": h1, "added_px_stage2": h2, "used": used,
               "fallback_ratio": FALLBACK,
               "params": "app.py defaults: cfg_image 1, cfg_text 1, strength 1, erode 1, fp16"},
              open(f"{d}/run.json", "w"), indent=2)
    print(f"[synergy] {name}: {dt:.1f}s, torch peak {peak:.2f} GB, amodal mask {m.sum()} px, added px stage1 {h1} "
          f"stage2 {h2} -> {used}")
