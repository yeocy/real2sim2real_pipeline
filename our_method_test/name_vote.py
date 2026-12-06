"""물체 이름을 목록 없이 묻고 다수결로 정한다.

Step 1 은 GPT 가 처음에 만든 이름 목록 안에서만 검출의 이름을 고른다. 목록에 맞는 이름이 없으면 (전기밥솥 -> remote control)
몇 번을 물어도 같은 틀린 이름이 나온다. 여기서는 윤곽을 그린 그림을 보여 주고 이름을 자유롭게 묻는다. 답이 흔들리므로
여러 번 물어 가장 많이 나온 답을 쓴다.
"""
from __future__ import annotations

import base64
import collections
import io
import os
import re
import time

import cv2
import numpy as np
import requests
from PIL import Image

PROMPT = (
    "The first picture is a photo of a tabletop scene{task}. The second picture is a close-up of the same photo, shown twice: "
    "plain on the left, and on the right with ONE object outlined in red.\n"
    "Name the outlined object with a short common English noun phrase (1-3 words, lowercase, singular), as specific as the "
    "picture allows: the kind of thing it is, not its color or material (for example: rice cooker, utensil holder, "
    "watering can, chip can, mug tree, toy chair). If only part of it is visible, name the whole object.\n"
    "Answer with the name only."
)


def object_views(rgb: np.ndarray, mask: np.ndarray, size: int = 448) -> tuple[Image.Image, Image.Image]:
    ys, xs = np.nonzero(mask)
    height, width = mask.shape
    margin = int(0.6 * max(np.ptp(xs), np.ptp(ys)) + 0.05 * width)
    x0, x1 = max(xs.min() - margin, 0), min(xs.max() + margin, width)
    y0, y1 = max(ys.min() - margin, 0), min(ys.max() + margin, height)
    crop = rgb[y0:y1, x0:x1].copy()
    marked = crop.copy()
    contours, _ = cv2.findContours(mask[y0:y1, x0:x1].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(marked, contours, -1, (255, 30, 30), max(2, int(round(max(crop.shape[:2]) / 160))))
    scale = size / max(crop.shape[:2])
    tiles = [cv2.resize(tile, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for tile in (crop, marked)]
    close = np.hstack([tiles[0], np.full((tiles[0].shape[0], 12, 3), 255, np.uint8), tiles[1]])
    whole = cv2.resize(rgb, (768, int(768 * height / width)), interpolation=cv2.INTER_AREA)
    return Image.fromarray(whole), Image.fromarray(close)


def _url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def ask_name(whole: Image.Image, close: Image.Image, task: str | None, api_key: str, model: str = "gpt-6-luna",
             effort: str = "medium", retries: int = 3) -> str | None:
    payload = {"model": model, "reasoning_effort": effort, "max_completion_tokens": 3000, "messages": [{"role": "user", "content": [
        {"type": "text", "text": PROMPT.format(task=f" for the robot task \"{task}\"" if task else "")},
        {"type": "image_url", "image_url": {"url": _url(whole)}}, {"type": "image_url", "image_url": {"url": _url(close)}}]}]}
    for attempt in range(retries):
        try:
            response = requests.post("https://api.openai.com/v1/chat/completions", timeout=180, json=payload,
                                     headers={"Authorization": f"Bearer {api_key}"})
            response.raise_for_status()
            name = re.sub(r"[^a-z ]", "", response.json()["choices"][0]["message"]["content"].strip().lower()).strip()
            return re.sub(r"\s+", " ", name) or None
        except Exception as error:  # noqa: BLE001
            print(f"[names] query failed ({attempt + 1}/{retries}): {error}")
            time.sleep(3)
    return None


MIN_VOTES = 4   # 5번 중 이만큼 같은 답이 나와야 이름을 바꾼다. 3/5 로 하면 맞던 이름이 틀리게 바뀐 경우가 있었다 (ladle -> plunger).


def vote_name(rgb: np.ndarray, mask: np.ndarray, task: str | None = None, votes: int = 5, api_key: str | None = None,
              model: str = "gpt-6-luna", min_votes: int = MIN_VOTES) -> tuple[str | None, dict[str, int]]:
    """Returns (min_votes 번 이상 나온 이름 또는 None, {이름: 횟수}). None 이면 기존 이름을 그대로 쓴다."""
    api_key = api_key or os.environ.get("OPENAI_API_KEY")
    whole, close = object_views(rgb, mask)
    answers = [ask_name(whole, close, task, api_key, model) for _ in range(votes)]
    counts = collections.Counter(answer for answer in answers if answer)
    if not counts:
        return None, {}
    name, count = counts.most_common(1)[0]
    return (name if count >= min_votes else None), dict(counts)
