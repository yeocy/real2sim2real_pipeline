"""
gpt_image_inputs.py — Step 1.5: SAM3D 입력 이미지를 GPT 로 보완한다 (SAM3DAssetGenerator.call.gpt_image).

실측 사진에서 작은 물체(수십 px)는 SAM3D 가 형태를 추측해야 해서 결과가 흐리다 (KIST 실측 씬: 만두, 파, 라면 스프).
물체마다:
  1) describe : 장면 맥락 크롭(대상 빨간 윤곽) + 잘라낸 대상 + 태스크 + 장면 메모(scene_notes)를 GPT 에 보여 주고
                정체와 3D 생김새를 받는다. 내용물은 상태(가루/액체/페이스트/조각)를 먼저 판단하게 한다
  2) generate : gpt-image-1 에 [맥락, 잘라낸 대상] + 설명을 주고 입체적으로 다시 그리게 한다 (후보 n 장, 배경 투명)
  3) judge    : GPT 가 후보 중 실제 물체와 가장 비슷하고 3D 형태가 잘 보이는 하나를 고른다
  -> All n images become separate SAM3D assets via expand_gpt_assets.
  -> <save_dir>/gpt_image/<검출>/{ctx.png, cutout.png, cand*.png, choice.json}
     SAM3D 입력 = 각 후보 이미지(흰 배경 합성) + 해당 알파 마스크. 실치수(mesh)/정렬(align)은 보이는 마스크와 depth 그대로.
빈 용기(content_refine 의 용기)는 "비어 있는" 용기로, 조각은 "조각 하나" 로 그리게 한다.
"""
import base64
import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import requests
from loguru import logger as log

# 판단/생성 프롬프트가 바뀌면 올린다 (캐시된 생성 이미지를 다시 만든다)
PROMPT_VERSION = 4   # 4: preserve instance details and validate candidate inputs
DEFAULTS = {"enabled": False, "n_candidates": 3, "scene_notes": "", "model": "gpt-6-luna",
            "augmentation_factor": None,
            "reference_crops": {},
            "image_model": "gpt-image-1", "workers": 4, "use_cache": True,
            # 다른 물체에 가려진 물체(인덕션 위 냄비, 그릇 안 내용물, 겹친 만두)는 가리는 물체를 실제 사진에서
            # Optional LaMa inpainting provides references; every object still gets n GPT redraws.
            "inpaint_occluded": False, "occluder_min_frac": 0.02}

KIND_TEXT = {
    "empty_container": "The target is a container; describe it as EMPTY (its contents will be made separately).",
    "piece": "The target is ONE single piece among several similar pieces or contents inside a container.",
    "object": "The target is one object.",
}
DESCRIBE = (
    "Task of the robot in this scene: '{task}'.\n"
    "Facts about this scene given by the operator (trust these): {notes}\n"
    "Image 1: part of the scene with ONE target outlined in red. Image 2: the target cut out (blurry, low resolution). "
    "Image 3: a close-up of the target region of the photo without masking.\n"
    "{kind_text}\n"
    "Detection hint (may be wrong): '{hint}'.\n"
    "Say precisely what the target really is (think about what makes sense in this scene) and describe its real 3D "
    "appearance for an artist who will re-draw it: shape and proportions, thickness/depth, colour, material, surface "
    "details. Do not describe the background or other objects.\n"
    "Look at its structure (handles, hinges, prongs, rims, lids, joints) and material. Metal often looks dark or grey "
    "in a small photo; shiny highlights and thin parallel edges suggest metal (e.g. closed kitchen tongs look like "
    "one thin rod with a loop at the hinge end).\n"
    "If the target is contents of a container (food, ingredient), first decide its physical state from the scene "
    "context: dry powder / granules, liquid, paste, or solid pieces, and say it explicitly. Small, blurry crops make "
    "dry powder look smooth: think about what the ingredient normally is. If only the top surface of the contents is "
    "visible inside a container, the contents fill the container below that surface, so describe that filled shape.\n"
    'Return only JSON: {{"name": "<precise short name>", "asset_name": "<1-3 lowercase words, e.g. dumpling, '
    'green onion slice, ramen pot>", "description": "<2-3 sentences>"}}'
)
GEN = ("Image 1 shows a real scene with one object outlined in red; image 2 is that object cut out "
       "(blurry, low resolution). The object is: {name}. {description}\n"
       "Look at these images and generate this same object as a clear, three-dimensional object: show its full volume, "
       "thickness and shape from a three-quarter view about 30 degrees above, so the 3D form is easy to see. Keep its "
       "real shape, proportions, colour and surface texture as in the photo. Preserve this exact instance: its markings, "
       "labels, logos, handle and lid geometry, and distinctive details. Do not redesign it or replace it with a generic "
       "object of the same category. Complete any part that was hidden or cut "
       "off.{extra} Exactly one object, centered, fully inside the frame with a margin, transparent background, soft "
       "lighting with gentle shading that shows depth. No other objects or added text; preserve existing markings.")
EXTRA_TEXT = {"empty_container": " Show it EMPTY.", "piece": " Draw only this ONE single piece.", "object": ""}
JUDGE = (
    "Image 1: the real scene with the target outlined in red. Image 2: the target cut out from the photo. "
    "The target is: {name}. {description}{extra}\n"
    "Images 3..{last} are candidate re-drawings of this target (candidate 0 = image 3, candidate 1 = image 4, ...). "
    "They will be turned into a 3D model, so choose the ONE candidate that best (a) matches the real object in the "
    "photo: shape, proportions, colour, material, (b) shows exactly one complete object with nothing extra, and "
    "(c) shows its 3D form clearly. A candidate that contradicts the description above (wrong object type, or "
    "wrong physical state such as a smooth paste or liquid when the target is dry powder) must not be chosen.\n"
    'Return only JSON: {{"best": <candidate index>, "reason": "<one sentence>"}}'
)


def gpt_image_call(call):
    cfg = {**DEFAULTS, **(call.get("gpt_image") or {})}
    if cfg["augmentation_factor"] not in (None, "F1", "F2"):
        raise ValueError("gpt_image.augmentation_factor must be null, F1 or F2")
    n = cfg["n_candidates"]
    if type(n) is not int or n not in (1, 3, 4, 5):
        raise ValueError("gpt_image.n_candidates must be 1 or an integer from 3 to 5 (default: 3)")
    if type(cfg["workers"]) is not int or cfg["workers"] < 1:
        raise ValueError("gpt_image.workers must be a positive integer")
    return cfg


def generation_prompt(description, kind, factor=None):
    if factor is None:
        return GEN.format(name=description["name"], description=description["description"], extra=EXTRA_TEXT[kind])
    common = (f"Reference images show {description['name']}. {description['description']} "
              f"{EXTRA_TEXT[kind]} Generate exactly ONE complete object on a transparent background, "
              "centered with a margin, clear three-quarter view and soft neutral lighting. ")
    if factor == "F1":
        return common + ("Reconstruct the EXACT object visible in the GPT First Scene reference. Faithfully preserve "
                         "its silhouette, proportions, structural design, openings, handles, material, colors, "
                         "woven or wire structure, and visible markings. Complete only hidden surfaces consistently "
                         "with the visible evidence. Do not invent a cousin, substitute a design, add a fabric lining, "
                         "or change a round container into a rectangular one. No other objects.")
    if factor == "F2":
        return common + ("Recolor this EXACT instance with a clearly different dominant color. Preserve its geometry, "
                         "silhouette, proportions, parts, handles, openings, surface pattern and markings. "
                         "Change ONLY color; do not substitute a different model, redesign, deform or add parts. "
                         "Use distinct colors across candidates. No other objects.")
    raise ValueError(f"Unknown augmentation factor: {factor}")


def _b64(p):
    return base64.b64encode(open(p, "rb").read()).decode()


def _ctx(img, m, pad=1.2, size=768, outline=True):
    """대상 주변을 넉넉히 자른 맥락 이미지 (outline 이면 대상에 빨간 윤곽)"""
    H, W = img.shape[:2]
    ys, xs = np.nonzero(m)
    side = min(int(max(np.ptp(xs), np.ptp(ys), 40) * (1 + 2 * pad)), H, W)
    cx, cy = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2
    x0, y0 = int(np.clip(cx - side // 2, 0, W - side)), int(np.clip(cy - side // 2, 0, H - side))
    c = cv2.resize(img[y0:y0 + side, x0:x0 + side], (size, size), interpolation=cv2.INTER_CUBIC)
    mc = cv2.resize(m[y0:y0 + side, x0:x0 + side].astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
    if outline:
        cnt, _ = cv2.findContours(mc, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(c, cnt, -1, (0, 0, 255), 2)
    return c


def _cutout(img, m, pad=0.35):
    """마스크 부분만 남기고(나머지 흰색) 1024 정사각 캔버스 가운데에 키워 넣는다"""
    ys, xs = np.nonzero(m)
    p = int(pad * max(np.ptp(xs), np.ptp(ys), 8))
    x0, y0 = max(0, xs.min() - p), max(0, ys.min() - p)
    x1, y1 = min(img.shape[1], xs.max() + p), min(img.shape[0], ys.max() + p)
    cut = np.full_like(img, 255)
    cut[m] = img[m]
    cut = cut[y0:y1, x0:x1]
    s = 1024 / max(cut.shape[:2])
    cut = cv2.resize(cut, (max(1, int(cut.shape[1] * s)), max(1, int(cut.shape[0] * s))), interpolation=cv2.INTER_CUBIC)
    out = np.full((1024, 1024, 3), 255, np.uint8)
    h, w = cut.shape[:2]
    out[(1024 - h) // 2:(1024 - h) // 2 + h, (1024 - w) // 2:(1024 - w) // 2 + w] = cut
    return out


def _split_rgba(png):
    """투명 배경 이미지 -> (흰 배경 합성 BGR, 가장 큰 덩어리 마스크)"""
    rgba = cv2.imread(png, cv2.IMREAD_UNCHANGED)
    if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError(f"GPT candidate needs an RGBA image with a transparent background: {png}")
    a = rgba[:, :, 3:4].astype(np.float32) / 255
    rgb = (rgba[:, :, :3] * a + 255 * (1 - a)).astype(np.uint8)
    m = rgba[:, :, 3] > 127
    if not m.any() or m.all():
        raise ValueError(f"GPT candidate has an empty or fully opaque mask: {png}")
    k, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    if k > 2:
        m = lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return rgb, m


def expand_gpt_assets(assets, visible_masks, generated):
    """Build every redraw as a full pool asset; retain the chosen asset's original identity.

    Candidate aliases have their own SAM3D inputs and model IDs. Their size/alignment
    masks remain the ORIGINAL observation, never the generated silhouette.
    """
    expanded, masks, inputs = [], dict(visible_masks), {}
    for asset in assets:
        name = asset["detection"]
        result = generated.get(name)
        if result is None or not result[2].get("candidates"):
            expanded.append(asset)
            if result is not None:
                inputs[name] = result
            continue
        choice = result[2]
        for i, path in enumerate(choice["candidates"]):
            selected = i == choice["best"]
            alias = name if selected else f"{name}_gptcand{i}"
            candidate = dict(asset, instance=f"{alias}_0", detection=alias,
                             model=asset["model"] if selected else f"{asset['model']}gptcand{i}",
                             source_detection=name, gpt_candidate_index=i, gpt_selected=selected,
                             gpt_image=path)
            expanded.append(candidate)
            masks[alias] = visible_masks[name]
            rgb, mask = _split_rgba(path)
            # A fresh redraw with the same prompt must invalidate its old SAM3D mesh too.
            content_key = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            inputs[alias] = (rgb, mask, {**choice, "key": f"{choice['key']}-{content_key}",
                                       "best": i, "image": path})
    return expanded, masks, inputs


class GPTImageInputs:
    def __init__(self, api_key, cfg, task, out_dir):
        from openai import OpenAI
        self.key, self.cfg, self.task, self.out_dir = api_key, gpt_image_call({"gpt_image": cfg}), task, out_dir
        self.cli = OpenAI(api_key=api_key)

    def _text(self, content):
        r = self.cli.responses.create(model=self.cfg["model"], input=[{"role": "user", "content": content}])
        return json.loads(re.search(r"\{.*\}", r.output_text, re.S).group(0))

    def _images(self, d, prompt, n):
        if self.cfg['image_model'] == 'gpt-image-2':
            import subprocess
            import sys
            skill = Path.home()/'.codex/skills/.system/imagegen/scripts'
            isolated_python = Path.home()/'.cache/prism-imagegen/bin/python'
            image_python = str(isolated_python) if isolated_python.exists() else sys.executable
            prompt_path = Path(d)/'generation_prompt.txt'
            prompt_path.write_text(prompt.replace('transparent background', 'flat chroma-key green background #00FF00')
                                   + ' The background must be perfectly uniform #00FF00 without shadows or gradients. '
                                     'Do not put green reflections or green spill on the object.')
            results = []
            for i in range(n):
                raw, rgba = Path(d)/f'generated_key{i}.png', Path(d)/f'generated_rgba{i}.png'
                cmd = [image_python,str(skill/'image_gen.py'),'edit','--model','gpt-image-2',
                       '--prompt-file',str(prompt_path),'--size','1024x1024','--quality','medium',
                       '--out',str(raw),'--force','--no-augment']
                for name in ('ctx.png','cutout.png','reference.png'):
                    if (Path(d)/name).exists():cmd += ['--image',str(Path(d)/name)]
                env = dict(os.environ, OPENAI_API_KEY=self.key)
                subprocess.run(cmd,env=env,check=True)
                subprocess.run([sys.executable,str(skill/'remove_chroma_key.py'),'--input',str(raw),'--out',str(rgba),
                                '--key-color','#00ff00','--tolerance','45','--spill-cleanup','--force'],check=True)
                _split_rgba(str(rgba))
                results.append(rgba.read_bytes())
            return results
        # Bytes are reusable across retries; file handles would be at EOF after the first request.
        files = [("image[]", (name, Path(d, name).read_bytes(), "image/png"))
                 for name in ("ctx.png", "cutout.png")]
        if Path(d, "reference.png").exists():
            files.append(("image[]", ("reference.png", Path(d, "reference.png").read_bytes(), "image/png")))
        data = {"model": self.cfg["image_model"], "prompt": prompt, "size": "1024x1024", "background": "transparent",
                "output_format": "png", "n": str(n)}
        if self.cfg["image_model"] in ("gpt-image-1", "gpt-image-1.5"):
            data["input_fidelity"] = "high"
        r = None
        for _ in range(3):
            r = requests.post("https://api.openai.com/v1/images/edits", files=files, data=data, timeout=600,
                              headers={"Authorization": f"Bearer {self.key}"})
            if r.ok:
                break
            log.warning(f"[gpt_image] image generation HTTP {r.status_code}")
            if r.status_code < 500 and r.status_code != 429:
                break
        if not r.ok:
            try:
                detail = str(r.json().get('error', {}).get('message', ''))
            except (ValueError, AttributeError):
                detail = ''
            detail = detail.replace(self.key, '[redacted]')
            raise RuntimeError(f"GPT image generation failed (HTTP {r.status_code}): {detail[:300]}")
        images = [base64.b64decode(x["b64_json"], validate=True) for x in r.json()["data"]]
        if len(images) != n:
            raise RuntimeError(f"GPT returned {len(images)} candidates; expected {n}")
        return images

    def describe(self, d, image, mask, kind, hint, ctx_mask=None):
        """정체/생김새 판단. ctx_mask 를 주면 맥락 이미지에 그 영역(같은 그릇의 조각 전부)을 표시한다"""
        os.makedirs(d, exist_ok=True)
        cv2.imwrite(f"{d}/ctx.png", _ctx(image, mask if ctx_mask is None else ctx_mask))
        cv2.imwrite(f"{d}/cutout.png", _cutout(image, mask))
        cv2.imwrite(f"{d}/closeup.png", _ctx(image, mask, pad=0.25, size=768, outline=False))
        return self._text([
            {"type": "input_text", "text": DESCRIBE.format(task=self.task, notes=self.cfg["scene_notes"] or "-",
                                                           kind_text=KIND_TEXT[kind], hint=hint)},
            {"type": "input_image", "image_url": f"data:image/png;base64,{_b64(f'{d}/ctx.png')}", "detail": "high"},
            {"type": "input_image", "image_url": f"data:image/png;base64,{_b64(f'{d}/cutout.png')}", "detail": "high"},
            {"type": "input_image", "image_url": f"data:image/png;base64,{_b64(f'{d}/closeup.png')}", "detail": "high"}])

    def one(self, name, image, mask, kind, hint, desc=None):
        """검출 하나 -> (SAM3D 입력 BGR, 마스크, 기록). 같은 입력이면 이전 결과를 다시 쓴다.
        desc 를 주면 (같은 그릇의 조각들이 공유하는 판단) 정체 판단을 다시 받지 않는다"""
        d = f"{self.out_dir}/{name}"
        os.makedirs(d, exist_ok=True)
        if self.cfg['augmentation_factor'] == 'F1' and self.cfg.get('reference_image'):
            image = cv2.imread(self.cfg['reference_image'])
            mask = cv2.imread(self.cfg['reference_masks'][name], cv2.IMREAD_GRAYSCALE)
            if image is None or mask is None or mask.shape != image.shape[:2] or not mask.any():
                raise ValueError(f'{name}: invalid GPT First Scene segmentation')
            mask = mask > 127
            desc = None
            hint = f'Task object {name}; reproduce its actual appearance in this GPT First Scene image.'
        cache_config = [PROMPT_VERSION, kind, hint, self.task, self.cfg["scene_notes"], self.cfg["n_candidates"],
                        self.cfg["image_model"], self.cfg["model"], desc]
        if self.cfg["augmentation_factor"] is not None:
            cache_config.append(self.cfg["augmentation_factor"])
        if self.cfg['augmentation_factor'] == 'F1':
            cache_config.append('first-scene-exact-reconstruction-v1')
        reference = self.cfg.get("reference_crops", {}).get(name)
        if reference:
            data = Path(reference).read_bytes()
            cache_config.append(hashlib.sha256(data).hexdigest())
            Path(d, "reference.png").write_bytes(data)
        else:
            Path(d, "reference.png").unlink(missing_ok=True)
        key = hashlib.md5(np.packbits(mask).tobytes() + hashlib.md5(image.tobytes()).digest()
                          + json.dumps(cache_config).encode()).hexdigest()
        choice_path = f"{d}/choice.json"
        if self.cfg["use_cache"] and os.path.exists(choice_path):
            ch = json.load(open(choice_path))
            if (ch.get("key") == key and len(ch.get("candidates", [])) == self.cfg["n_candidates"]
                    and all(os.path.exists(p) for p in ch["candidates"]) and os.path.exists(ch["image"])):
                rgb, m = _split_rgba(ch["image"])
                return rgb, m, ch
        if desc is None:
            desc = self.describe(d, image, mask, kind, hint)
        else:
            cv2.imwrite(f"{d}/ctx.png", _ctx(image, mask))
            cv2.imwrite(f"{d}/cutout.png", _cutout(image, mask))
        prompt = generation_prompt(desc, kind, self.cfg["augmentation_factor"])
        if reference:
            if self.cfg["augmentation_factor"] == "F1":
                prompt += (" Images 1 and 2 are context and cutout from the GPT First Scene; image 3 is its "
                           "segmented target crop. All three show the SAME object to reproduce faithfully. "
                           "Retain its actual design rather than the original scene's asset design.")
            elif self.cfg["augmentation_factor"] == "F2":
                prompt += (" Image 3 is the corresponding object from the failed scene. Transfer its observed "
                           "dominant color to the source object. Keep the EXACT geometry/parts in images 1 and 2; "
                           "image 3 is a COLOR reference only. Create nearby color variations around that color.")
        cands = []
        for i, png in enumerate(self._images(d, prompt, self.cfg["n_candidates"])):
            p = f"{d}/cand{i}.png"
            open(p, "wb").write(png)
            _split_rgba(p)  # Reject invalid SAM3D masks before selecting or caching a candidate.
            cands.append(p)
        best, reason = 0, "only one candidate"
        if len(cands) > 1:
            flats = []
            for p in cands:
                rgb, _ = _split_rgba(p)
                cv2.imwrite(p[:-4] + "_flat.jpg", rgb)
                flats.append(p[:-4] + "_flat.jpg")
            content = [{"type": "input_text", "text": JUDGE.format(name=desc["name"], description=desc.get("description", ""), extra=EXTRA_TEXT[kind],
                                                                   last=2 + len(cands))},
                       {"type": "input_image", "image_url": f"data:image/png;base64,{_b64(f'{d}/ctx.png')}",
                        "detail": "high"},
                       {"type": "input_image", "image_url": f"data:image/png;base64,{_b64(f'{d}/cutout.png')}",
                        "detail": "high"}]
            content += [{"type": "input_image", "image_url": f"data:image/jpeg;base64,{_b64(f)}", "detail": "high"}
                        for f in flats]
            j = self._text(content)
            best = int(j.get("best", 0)) if 0 <= int(j.get("best", 0)) < len(cands) else 0
            reason = j.get("reason", "")
        ch = {"key": key, "kind": kind, "hint": hint, **desc, "candidates": cands, "best": best, "reason": reason,
              "image": cands[best]}
        json.dump(ch, open(choice_path, "w"), indent=1)
        rgb, m = _split_rgba(cands[best])
        return rgb, m, ch

    def __call__(self, image, masks, kinds, hints, groups=None, images=None):
        """masks/kinds/hints: {검출: ...}, groups: {검출: 그룹 id} (같은 그릇의 조각).
        결과 {검출: (BGR, 마스크, 기록)}. 실패 시 중단하여 후보 수를 보장한다"""
        out = {}
        # 같은 그릇의 조각들은 정체 판단을 한 번만 받아 공유한다 (조각마다 따로 물으면 파/오이, 만두/솜처럼 갈린다)
        shared = {}
        for gid in sorted({g for g in (groups or {}).values()}):
            members = [n for n, g in groups.items() if g == gid and n in masks]
            if not members:
                continue
            rep = max(members, key=lambda n: masks[n].sum())        # 가장 크게 보이는 조각을 잘라서 보여준다
            union = np.any([masks[n] for n in members], axis=0)
            gd = f"{self.out_dir}/_group_{gid}"
            gkey = hashlib.md5(np.packbits(union).tobytes() + json.dumps(
                [PROMPT_VERSION, rep, hints[rep], self.task, self.cfg["scene_notes"]]).encode()).hexdigest()
            try:
                cached = json.load(open(f"{gd}/desc.json")) if os.path.exists(f"{gd}/desc.json") else {}
                if self.cfg["use_cache"] and cached.get("key") == gkey:
                    desc = cached["desc"]
                else:
                    desc = self.describe(gd, (images or {}).get(rep, image), masks[rep], kinds[rep], hints[rep],
                                     ctx_mask=union)
                    json.dump({"key": gkey, "members": members, "desc": desc}, open(f"{gd}/desc.json", "w"), indent=1)
            except Exception as e:
                log.warning(f"[gpt_image] 그룹 {gid}: 판단 실패 -> 조각마다 따로 ({e})")
                continue
            log.info(f"[gpt_image] 그룹 {gid} ({len(members)}개 조각) -> {desc.get('name')}")
            for n in members:
                shared[n] = desc

        def run(n):
            try:
                return n, self.one(n, (images or {}).get(n, image), masks[n], kinds[n], hints[n], desc=shared.get(n))
            except Exception as e:
                log.warning(f"[gpt_image] {n}: generation failed ({type(e).__name__})")
                return n, None
        failed = []
        with ThreadPoolExecutor(self.cfg["workers"]) as ex:
            for n, r in ex.map(run, list(masks)):
                if r is not None:
                    out[n] = r
                    log.info(f"[gpt_image] {n:36s} -> {r[2].get('name')} (후보 {r[2]['best']}/"
                             f"{len(r[2]['candidates'])}: {r[2].get('reason', '')})")
                else:
                    failed.append(n)
        if failed:
            raise RuntimeError(f"GPT images incomplete for {failed}; refusing to silently use original images")
        return out


def find_occluders(masks, min_frac=0.02):
    """물체 -> 가리는 물체 목록. 다른 물체 마스크가 이 물체의 볼록 껍질(가려진 부분까지 포함한 대략의 윤곽) 안에
    이 물체 면적의 min_frac 이상 들어오면 가리는 것으로 본다. (마스크끼리는 겹치지 않으므로 껍질로 판단한다)"""
    out = {}
    for n, m in masks.items():
        if not m.any():
            continue
        hull = np.zeros(m.shape, np.uint8)
        cv2.fillConvexPoly(hull, cv2.convexHull(cv2.findNonZero(m.astype(np.uint8))), 1)
        hull = hull.astype(bool)
        # 가리는 물체는 대부분(절반 이상)이 이 물체의 윤곽 안에 있어야 한다 (그릇 안 내용물, 인덕션 위 냄비).
        # 냄비 손잡이 사이로 보이는 인덕션처럼 뒤에 있는 큰 물체가 윤곽에 조금 걸치는 것은 가림이 아니다
        occ = [o for o, mo in masks.items() if o != n and mo.any() and (mo & hull).sum() >= min_frac * m.sum()
               and (mo & hull).sum() >= 0.5 * mo.sum()]
        if occ:
            out[n] = {"occluders": occ, "hull": hull}
    return out


def inpaint_objects(image, depth, K, masks, occluded, out_dir, use_cache=True):
    """세라프 occfill 지우기 모드: 물체마다 그 물체를 가리는 물체 영역(껍질 안)을 LaMa 로 지운다.

    Args:
        image (np.ndarray): SAM3D 입력 이미지 BGR (H, W, 3)
        depth (np.ndarray): 같은 해상도의 깊이 (m)
        K (np.ndarray): 같은 해상도의 내부 파라미터
    Returns:
        {물체: (채운 BGR, 완성 윤곽 마스크 = 껍질 & (보이는 마스크 | 지운 영역))}
    """
    import shutil
    import time
    from our_method.pipeline.occlusion_fill import SERAPH, OCCFILL_ROOT, _rsync, _ssh
    sc = SERAPH
    H, W = image.shape[:2]
    os.makedirs(out_dir, exist_ok=True)
    results, todo = {}, []
    for n, sup in occluded.items():
        rm = np.zeros((H, W), bool)
        for o in sup["occluders"]:
            rm |= masks[o]
        rm = cv2.dilate((rm & sup["hull"]).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & sup["hull"]
        target = sup["hull"] & (masks[n] | rm)
        d = f"{out_dir}/{n}"
        os.makedirs(d, exist_ok=True)
        key = hashlib.md5(np.packbits(rm).tobytes() + np.packbits(masks[n]).tobytes()).hexdigest()
        done = f"{d}/rgb_filled.png"
        if use_cache and os.path.exists(done) and os.path.exists(f"{d}/key.txt") and open(f"{d}/key.txt").read() == key:
            results[n] = (cv2.imread(done), target)
            continue
        cv2.imwrite(f"{d}/remove.png", rm.astype(np.uint8) * 255)
        cv2.imwrite(f"{d}/target.png", masks[n].astype(np.uint8) * 255)
        open(f"{d}/key.txt.pending", "w").write(key)
        todo.append((n, target))
    if not todo:
        return results
    job = f"inpaint_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    rjob = f"{sc['root']}/jobs/{job}"
    up = f"{out_dir}/_upload"
    shutil.rmtree(up, ignore_errors=True)
    os.makedirs(up)
    cv2.imwrite(f"{up}/rgb.png", image)
    np.save(f"{up}/depth.npy", depth.astype(np.float32))
    json.dump({"intrinsics": {"fx": float(K[0, 0]), "fy": float(K[1, 1]), "cx": float(K[0, 2]), "cy": float(K[1, 2]),
                              "image_width": W, "image_height": H}}, open(f"{up}/camera.json", "w"))
    cmds = []
    for n, _ in todo:
        shutil.copy(f"{out_dir}/{n}/remove.png", f"{up}/{n}_remove.png")
        shutil.copy(f"{out_dir}/{n}/target.png", f"{up}/{n}_target.png")
        cmds.append(f"{sc['root']}/envs/oa_lama/bin/python -m occfill --config {sc['root']}/config.yaml "
                    f"--rgb {rjob}/in/rgb.png --depth {rjob}/in/depth.npy --camera {rjob}/in/camera.json "
                    f"--mask {n}={rjob}/in/{n}_target.png --remove-mask {rjob}/in/{n}_remove.png "
                    f"--out {rjob}/out/{n}")
    script = "\n".join([
        "#!/bin/bash", "#SBATCH -J occfill_inpaint", f"#SBATCH -p {sc['partition']}", f"#SBATCH -q {sc['qos']}",
        f"#SBATCH --gres={sc['gres']}", "#SBATCH -c 4", f"#SBATCH --mem={sc['mem']}", f"#SBATCH -t {sc['time']}",
        f"#SBATCH -o {rjob}/slurm.out",
        f"export HF_HOME={sc['root']}/hf_cache TORCH_HOME={sc['root']}/torch_cache PYTHONUNBUFFERED=1",
        f"cd {sc['root']}/code"] + [f'{c}; echo "exit $?"' for c in cmds]) + "\n"
    open(f"{up}/job.sbatch", "w").write(script)
    _ssh(sc["host"], f"mkdir -p {rjob}/in {sc['root']}/code")
    _rsync(OCCFILL_ROOT + "/", f"{sc['host']}:{sc['root']}/code/", "--delete", "--exclude", "config.yaml",
           "--exclude", "__pycache__", "--exclude", "out/")
    _rsync(up + "/", f"{sc['host']}:{rjob}/in/")
    jid = _ssh(sc["host"], f"sbatch --parsable {rjob}/in/job.sbatch").split(";")[0]
    log.info(f"[gpt_image] 가려진 물체 {[n for n, _ in todo]}: 가리는 물체를 지워 채운다 (세라프 occfill 작업 {jid})")
    while _ssh(sc["host"], f"squeue -h -j {jid} -o %T", check=False):
        time.sleep(sc["poll_s"])
    _rsync(f"{sc['host']}:{rjob}/out/", f"{out_dir}/_out/")
    for n, target in todo:
        f = f"{out_dir}/_out/{n}/scene/rgb_filled.png"
        if not os.path.exists(f):
            log.warning(f"[gpt_image] {n}: 지우기 결과 없음 -> GPT 생성으로 대신한다")
            continue
        shutil.copy(f, f"{out_dir}/{n}/rgb_filled.png")
        os.replace(f"{out_dir}/{n}/key.txt.pending", f"{out_dir}/{n}/key.txt")
        results[n] = (cv2.imread(f"{out_dir}/{n}/rgb_filled.png"), target)
    return results
