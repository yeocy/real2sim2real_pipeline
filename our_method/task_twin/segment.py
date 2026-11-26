"""segment: 태스크 물체마다 SAM3(원격) 텍스트 프롬프트로 마스크를 얻는다.

프롬프트 하나에 후보가 여럿이면(머그 3개 중 하나) 후보 번호를 그린 사진과 물체 설명을 GPT 에 주고 고르게 한다.
프롬프트로 아무것도 못 찾으면(CoffeeServeMug: 'coffee machine' 0개, 'black coffee machine' 은 찾음) GPT 에게
사진과 설명을 주고 다른 표현을 받아 다시 찾는다.
결과: segment/masks/<key>.png, segment/segment.json, segment/overlay.png
"""
import os

import cv2
import numpy as np
from loguru import logger as log

from our_method.pipeline.content_refine import _sam3
from our_method.task_twin.common import dump, draw_contours, parse_json, save_mask
from our_method.task_twin.task_parse import responses_payload

CHOOSE_PROMPT = """The photo shows candidate segments numbered {indices} for the phrase "{prompt}".
Assign a candidate number to each object below, using its description. Use each candidate at most once.
Use -1 if no candidate matches.

{objects}

Return only JSON: {{"assignments": {{"<object key>": <candidate number>, ...}}}}"""

ALT_PROMPT = """An open-vocabulary segmenter found no matching instance for the phrase "{prompt}" in this photo
(any existing candidates may be different objects).
The object is: {description}
Give {n} different short noun phrases (1-4 words) that describe how this object looks in the photo, most likely first
(add color or material, or use a more generic or more specific name).
Return only JSON: {{"prompts": ["...", ...]}}"""


def _numbered(img, masks):
    overview = draw_contours(img, {i: m for i, m in enumerate(masks)},
                             labels={i: f"#{i}" for i in range(len(masks))})
    # Tiny grocery packages are hard to distinguish beneath overlapping labels.
    # Show each candidate's actual pixels separately as well as its scene location.
    width, tile, cols = 512, 128, 4
    top = cv2.resize(overview, (width, int(img.shape[0] * width / img.shape[1])))
    sheet = np.full((top.shape[0] + ((len(masks)+cols-1)//cols)*tile, width, 3), 245, np.uint8)
    sheet[:top.shape[0]] = top
    for i, mask in enumerate(masks):
        yy, xx = np.nonzero(mask)
        if not len(xx):
            continue
        crop = img[yy.min():yy.max()+1, xx.min():xx.max()+1].copy()
        crop_mask = mask[yy.min():yy.max()+1, xx.min():xx.max()+1]
        crop[~crop_mask] = 245
        gain = min(112/crop.shape[1], 94/crop.shape[0])
        crop = cv2.resize(crop, (max(1, round(crop.shape[1]*gain)), max(1, round(crop.shape[0]*gain))))
        x, y = (i%cols)*tile, top.shape[0]+(i//cols)*tile
        cv2.putText(sheet, f'#{i}', (x+8,y+22), cv2.FONT_HERSHEY_SIMPLEX, .65, (0,0,0), 2)
        sheet[y+28:y+28+crop.shape[0], x+8:x+8+crop.shape[1]] = crop
    return sheet


def segment_objects(gpt, rgb, rgb_path, objects, run, min_score=0.3, n_alt=4):
    """objects: task.json 의 objects 중 마스크가 필요한 것. 반환 {key: bool HxW}."""
    out_dir = run.path("segment")
    img_dir = _single_image_dir(rgb_path, out_dir)
    empty = (np.zeros((0,) + rgb.shape[:2], bool), np.zeros(0))

    def candidates(res, prompt):
        cand, scores = res.get(("scene", prompt), empty)
        keep = scores >= min_score
        return cand[keep], scores[keep]

    def pool(results, phrases):
        merged, values = [], []
        for phrase in phrases:
            noun_masks, noun_scores = candidates(results, phrase)
            for mask, score in zip(noun_masks, noun_scores):
                if any(np.array_equal(mask, previous) for previous in merged):
                    continue
                merged.append(mask)
                values.append(score)
        return (np.asarray(merged, dtype=bool) if merged else empty[0], np.asarray(values))

    def choose(cand, group, used):
        if not len(cand):
            return {}
        sheet = os.path.join(out_dir, f"candidates_{used.replace(' ', '_')}.png")
        cv2.imwrite(sheet, _numbered(rgb, cand)[:, :, ::-1])
        text = CHOOSE_PROMPT.format(indices=list(range(len(cand))), prompt=used,
                                    objects="\n".join(f"- {o['key']}: {o['description']}" for o in group))
        resp = gpt(responses_payload(gpt, text, [sheet], max_tokens=512), verbose=True)
        return {k: int(v) for k, v in parse_json(resp)["assignments"].items()}

    def valid(pick, group, cand):
        indices = [pick.get(o['key'], -1) for o in group]
        return len(set(indices)) == len(indices) and all(0 <= i < len(cand) for i in indices)

    prompts = sorted({o["sam3_prompt"] for o in objects})
    res = _sam3(img_dir, os.path.join(out_dir, "sam3"), prompts)
    masks, info = {}, {}
    for prompt in prompts:
        group = [o for o in objects if o["sam3_prompt"] == prompt]
        used, (cand, scores) = prompt, candidates(res, prompt)
        # A single noun match can be the wrong physical instance. Verify it too.
        pick = choose(cand, group, used)
        if not valid(pick, group, cand):
            resp = gpt(responses_payload(gpt, ALT_PROMPT.format(prompt=prompt,
                       description=group[0]["description"], n=n_alt), [rgb_path], max_tokens=256), verbose=True)
            alts = [a for a in parse_json(resp)["prompts"] if a != prompt][:n_alt]
            alt_res = _sam3(img_dir, os.path.join(out_dir, f"sam3_alt_{prompt.replace(' ', '_')}"), alts)
            cand, scores = pool(alt_res, alts)
            used = 'alternative object candidates'
            pick = choose(cand, group, used)
        if not valid(pick, group, cand):
            generic = []
            for text in [o.get('name', '') for o in group] + [prompt]:
                for noun in (text, text.split()[-1] if text.split() else ''):
                    if noun and noun not in generic and noun != prompt:
                        generic.append(noun)
            generic += [p for p in ('package', 'container', 'object') if p not in generic]
            generic_res = _sam3(img_dir, os.path.join(out_dir, f"sam3_generic_{prompt.replace(' ', '_')}"), generic)
            cand, scores = pool(generic_res, generic)
            used = 'generic object candidates'
            pick = choose(cand, group, used)
        for o in group:
            i = pick.get(o["key"], -1)
            if not 0 <= i < len(cand):
                raise RuntimeError(f"[segment] '{o['key']}' 에 맞는 '{used}' 후보가 없다 (GPT: {pick})")
            masks[o["key"]] = cand[i]
            info[o["key"]] = {"prompt": used, "candidate": i, "n_candidates": int(len(cand)),
                              "score": float(scores[i]), "pixels": int(cand[i].sum()), "instance_verified": True}
            log.info(f"[segment] {o['key']:16s} '{used}' #{i}/{len(cand)} score {scores[i]:.2f} "
                     f"{int(cand[i].sum())} px")
    for k, m in masks.items():
        save_mask(run.mask_path(k), m)
    cv2.imwrite(os.path.join(out_dir, "overlay.png"), draw_contours(rgb, masks)[:, :, ::-1])
    dump(run.segment_json, info)
    return masks


def _single_image_dir(rgb_path, out_dir):
    """SAM3 원격 스크립트는 폴더 단위다. 이미지 stem 을 'scene' 으로 고정해 둔다."""
    d = os.path.join(out_dir, "sam3_input")
    os.makedirs(d, exist_ok=True)
    cv2.imwrite(os.path.join(d, "scene.png"), cv2.imread(rgb_path))
    return d
