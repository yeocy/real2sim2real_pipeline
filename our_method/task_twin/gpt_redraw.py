"""gpt_redraw: GPT 가 다시 그린 물체 이미지가 사진의 확대 크롭과 같은지 확인하고, 다르면 고칠 점을 넣어 다시 그린다.

gpt_image_inputs.GPTImageInputs (정체 판단 -> gpt-image 후보 n 장 -> 가장 비슷한 후보 선택) 를 감싼다.
고른 후보를 사진 확대 크롭(closeup.png)과 나란히 GPT 에 보여 형태/비율, 색/재질, 부품(손잡이, 트레이, 디스펜서 등)
점수를 받는다. 하나라도 MIN_SCORE 미만이면 GPT 가 적은 차이를 설명에 덧붙여 다시 생성한다 (최대 max_rounds 회).
가장 점수가 높았던 결과를 쓴다. 기록: <out_dir>/<검출>/verify.json
"""
import json
import os
import shutil

import cv2
from loguru import logger as log

from our_method.pipeline.gpt_image_inputs import GPTImageInputs, _b64, _split_rgba

MIN_SCORE = 7

VERIFY = (
    "Image 1 is a close-up of a real object in a photo (it may be small, blurry or partly hidden). "
    "Image 2 is a re-drawing of that object that will be turned into a 3D model. The object is: {name}.\n"
    "Judge whether image 2 is the SAME object as image 1. Score 0-10 each:\n"
    "- shape: overall shape and proportions (height vs width vs depth)\n"
    "- appearance: colours, materials, surface finish\n"
    "- parts: the same parts in the same places (handles, trays, nozzles, buttons, lids, holes, ...); no missing or "
    "extra parts\n"
    "Parts that are hidden in image 1 may be completed plausibly; do not penalise that.\n"
    "Then list the concrete differences an artist must fix to make image 2 match image 1 (empty if none).\n"
    'Return only JSON: {{"shape": <0-10>, "appearance": <0-10>, "parts": <0-10>, "fixes": "<what to change>"}}'
)


class VerifiedGPTImageInputs(GPTImageInputs):
    def __init__(self, api_key, cfg, task, out_dir, max_rounds=3):
        super().__init__(api_key, cfg, task, out_dir)
        self.max_rounds = max_rounds

    def verify(self, d, choice):
        flat = os.path.join(d, "verify_chosen.jpg")
        cv2.imwrite(flat, _split_rgba(choice["image"])[0])
        return self._text([
            {"type": "input_text", "text": VERIFY.format(name=choice.get("name", ""))},
            {"type": "input_image", "image_url": f"data:image/png;base64,{_b64(os.path.join(d, 'closeup.png'))}",
             "detail": "high"},
            {"type": "input_image", "image_url": f"data:image/jpeg;base64,{_b64(flat)}", "detail": "high"}])

    def one(self, name, image, mask, kind, hint, desc=None):
        d = f"{self.out_dir}/{name}"
        log_path = os.path.join(d, "verify.json")
        rounds, best = [], None
        for i in range(self.max_rounds):
            rgb, m, ch = super().one(name, image, mask, kind, hint, desc=desc)
            if not os.path.exists(os.path.join(d, "closeup.png")):      # desc 를 넘기면 closeup 을 안 만든다
                from our_method.pipeline.gpt_image_inputs import _ctx
                cv2.imwrite(os.path.join(d, "closeup.png"), _ctx(image, mask, pad=0.25, size=768, outline=False))
            v = self.verify(d, ch)
            score = min(int(v.get("shape", 0)), int(v.get("appearance", 0)), int(v.get("parts", 0)))
            keep = os.path.join(d, f"round{i}.png")          # 다음 라운드가 cand*.png 를 덮어쓰므로 복사해 둔다
            shutil.copy(ch["image"], keep)
            ch = {**ch, "image": keep}
            rounds.append({"round": i, "score": score, **v, "image": keep, "description": ch.get("description")})
            log.info(f"[gpt_redraw] {name} round {i}: shape {v.get('shape')} appearance {v.get('appearance')} "
                     f"parts {v.get('parts')}" + (f"  fixes: {v.get('fixes')}" if score < MIN_SCORE else ""))
            if best is None or score > best[0]:
                best = (score, rgb, m, ch)
            if score >= MIN_SCORE:
                break
            # 고칠 점을 설명에 덧붙여 다시 그린다 (desc 가 바뀌어 캐시 키가 바뀐다)
            desc = {"name": ch.get("name", hint), "asset_name": ch.get("asset_name", ""),
                    "description": f"{ch.get('description', '')} Must match the photo: {v.get('fixes', '')}"}
        score, rgb, m, ch = best
        json.dump({"rounds": rounds, "chosen": ch["image"], "score": score}, open(log_path, "w"), indent=1)
        ch["verify_score"] = score
        return rgb, m, ch
