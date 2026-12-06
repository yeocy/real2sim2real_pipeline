"""한 물체가 여러 검출로 쪼개진 것을 찾아 하나로 합친다.

Step 1 은 캐비닛과 손잡이, 랙의 위/아래 부분처럼 한 물체를 여러 검출로 나누는 일이 있다. 그대로 두면 조각마다
따로 메시가 만들어지고 물리에서 서로 밀어낸다.

절차:
  1. 후보: 마스크가 화면에서 맞닿아 있는 검출 쌍 (조금 넓혀서 겹치는지 본다).
  2. 판정: 쌍마다 두 영역의 윤곽을 그린 크롭을 GPT 에 보여 주고 SAME / SEPARATE 를 받는다.
     나란히 놓인 병, 통에 꽂힌 주걱, 다른 물체 위에 올려진 물체는 SEPARATE 다.
  3. SAME 인 쌍을 묶어 그룹을 만든다. 그룹은 합집합 마스크 하나로 다뤄진다.

판정 결과는 <out_dir>/fragment_groups.json 에 남기고, 같은 검출 구성이면 다시 묻지 않는다.
"""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image
import requests

MODELS = {"4o": "gpt-4o", "4o-mini": "gpt-4o-mini", "6-luna": "gpt-6-luna"}
TOUCH_FRACTION = 0.008      # 화면 폭의 이 비율만큼 넓혀서 맞닿는지 본다
MAX_PAIRS = 40
RULE_VERSION = 2            # 기하 규칙을 넣은 판
PROMPT_VERSION = 4          # 2: 꽃과 꽃병은 별개. 4: 한 물체가 여러 조각으로 나뉜 것은 합친다 (일반 기준 + 예시)
# 기하 규칙: 세 조건을 모두 만족하면 GPT 에 묻지 않고 같은 물체로 합친다
GEOM_MIN_OVERLAP = 0.2      # 두 마스크가 겹친 넓이 / 작은 쪽 마스크 넓이
GEOM_MAX_SEAM_EDGE = 0.7    # 맞닿은 띠의 밝기 경계 세기 / 바깥 윤곽의 경계 세기 (낮을수록 이음매에 경계가 없다)
GEOM_MIN_SOLIDITY = 0.9     # 합친 마스크 넓이 / 그 볼록 껍질 넓이 (높을수록 합친 모양이 한 덩어리다)

PROMPT = (
    "The image shows the same crop of a tabletop scene twice. On the right, two detected regions are outlined: "
    "region A in RED and region B in BLUE. Detector labels (often wrong): A = '{a}', B = '{b}'.\n\n"
    "A detector often splits ONE object into several pieces. Decide whether A and B are pieces of the SAME single "
    "object, or two SEPARATE objects.\n"
    "The test: are A and B physically one connected item - one piece, or parts permanently joined or bound together, "
    "so that it is a single thing a person would name and move as one?\n"
    "SAME (pieces of one object): a cabinet and its own handles, the upper and lower part of one rack, a pot and its "
    "own handle, two halves of one box, a body and its attached lid or cap, the base, pole and branches of one stand, "
    "the heads, stems and leaves of one bouquet or bunch, any two visible parts of one item that is partly hidden "
    "behind something else.\n"
    "SEPARATE (independent objects, even if they touch): two bottles or blocks standing side by side or stacked, "
    "a container and what is in it (a spoon or ladle in a holder or bowl, food on a pan, a bouquet or plant and the "
    "vase or pot it stands in), an object resting on a tray, board, plate or another object, an object and the table "
    "surface.\n"
    "If unsure, answer SEPARATE.\n\n"
    "Answer with exactly one word: SAME or SEPARATE."
)


def candidate_pairs(masks: dict[str, np.ndarray]) -> list[tuple[str, str]]:
    names = list(masks)
    if not names:
        return []
    width = next(iter(masks.values())).shape[1]
    radius = max(2, int(round(width * TOUCH_FRACTION)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    grown = {name: cv2.dilate(mask.astype(np.uint8), kernel) > 0 for name, mask in masks.items()}
    pairs = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if (grown[a] & grown[b]).any():
                pairs.append((a, b))
    return pairs[:MAX_PAIRS]


def geometric_cues(rgb: np.ndarray, mask_a: np.ndarray, mask_b: np.ndarray, size: int = 800) -> dict:
    """두 검출이 한 물체의 조각인지 보는 세 값 (겹침, 이음매 경계, 합친 모양의 볼록도)."""
    image = cv2.resize(rgb[..., :3], (size, size), interpolation=cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), (0, 0), 1.5).astype(np.float32)
    grad = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    a, b = (cv2.resize(m.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST) > 0 for m in (mask_a, mask_b))
    if not a.any() or not b.any():
        return {"overlap": 0.0, "seam_edge": float("inf"), "solidity": 0.0}
    kernel = np.ones((7, 7), np.uint8)
    seam = (cv2.dilate(a.astype(np.uint8), kernel) > 0) & (cv2.dilate(b.astype(np.uint8), kernel) > 0)
    union = a | b
    outer = (cv2.dilate(union.astype(np.uint8), kernel) > 0) & ~cv2.erode(union.astype(np.uint8), kernel).astype(bool) & ~seam
    if seam.sum() < 20:
        return {"overlap": 0.0, "seam_edge": float("inf"), "solidity": 0.0}
    edge_outer = float(np.median(grad[outer])) if outer.any() else 1.0
    hull = np.zeros((size, size), np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(np.argwhere(union)[:, ::-1].astype(np.int32)), 1)
    return {"overlap": float((a & b).sum() / min(a.sum(), b.sum())),
            "seam_edge": float(np.median(grad[seam])) / max(edge_outer, 1e-3),
            "solidity": float(union.sum() / max(int(hull.sum()), 1))}


def geometric_same(cues: dict) -> bool:
    return (cues["overlap"] >= GEOM_MIN_OVERLAP and cues["seam_edge"] < GEOM_MAX_SEAM_EDGE
            and cues["solidity"] > GEOM_MIN_SOLIDITY)


def pair_image(rgb: np.ndarray, mask_a: np.ndarray, mask_b: np.ndarray, size: int = 448) -> Image.Image:
    ys, xs = np.nonzero(mask_a | mask_b)
    height, width = mask_a.shape
    margin = int(0.35 * max(np.ptp(xs), np.ptp(ys)) + 0.03 * width)
    x0, x1 = max(xs.min() - margin, 0), min(xs.max() + margin, width)
    y0, y1 = max(ys.min() - margin, 0), min(ys.max() + margin, height)
    crop = rgb[y0:y1, x0:x1].copy()
    marked = crop.copy()
    thickness = max(2, int(round(max(crop.shape[:2]) / 160)))
    for mask, color in ((mask_a, (255, 30, 30)), (mask_b, (30, 80, 255))):
        contours, _ = cv2.findContours(mask[y0:y1, x0:x1].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(marked, contours, -1, color, thickness)
    scale = size / max(crop.shape[:2])
    tiles = [cv2.resize(tile, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for tile in (crop, marked)]
    gap = np.full((tiles[0].shape[0], 12, 3), 255, np.uint8)
    return Image.fromarray(np.hstack([tiles[0], gap, tiles[1]]))


def ask_same(image: Image.Image, label_a: str, label_b: str, api_key: str, model: str, retries: int = 3) -> bool:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": PROMPT.format(a=label_a, b=label_b)},
            {"type": "image_url", "image_url": {
                "url": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()}}]}],
    }
    if model.startswith("gpt-6") or model.startswith("gpt-5"):
        # 조각 판단은 생각이 필요하다. 호출 수가 적으므로 이 단계만 추론을 켠다.
        payload.update(reasoning_effort=os.environ.get("FRAGMENT_REASONING_EFFORT", "low"), max_completion_tokens=2000)
    else:
        payload.update(temperature=0, max_tokens=5)
    for attempt in range(retries):
        try:
            response = requests.post("https://api.openai.com/v1/chat/completions", timeout=120, json=payload,
                                     headers={"Authorization": f"Bearer {api_key}"})
            response.raise_for_status()
            answer = response.json()["choices"][0]["message"]["content"].strip().upper()
            return answer.startswith("SAME")
        except Exception as error:  # noqa: BLE001 - 판정 실패는 "합치지 않음"으로 둔다
            print(f"[fragments] query failed ({attempt + 1}/{retries}): {error}")
            time.sleep(3)
    return False


def find_groups(masks: dict[str, np.ndarray], labels: dict[str, str], rgb: np.ndarray, out_dir: Path,
                api_key: str | None = None, version: str | None = None) -> list[list[str]]:
    """Returns 합칠 검출 그룹들 (각 그룹은 2개 이상, 마스크가 큰 순)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "fragment_groups.json"
    signature = sorted(masks)
    asked = {}          # 이전 실행에서 GPT 가 이미 답한 쌍은 다시 묻지 않는다
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text())
        if (cached.get("names") == signature and cached.get("rule") == RULE_VERSION
                and cached.get("prompt", 1) == PROMPT_VERSION):
            return cached["groups"]
        # 프롬프트가 바뀐 부분(꽃과 꽃병)에 해당하는 쌍만 다시 묻는다
        changed = lambda name: cached.get("prompt", 1) != PROMPT_VERSION and any(
            word in str(labels.get(name, name)).lower() for word in ("flower", "vase", "plant"))
        asked = {(d["a"], d["b"]): d["same"] for d in cached.get("decisions", [])
                 if d.get("by", "gpt") == "gpt" and not (changed(d["a"]) or changed(d["b"]))}
    api_key = api_key or os.environ.get("OPENAI_API_KEY")
    model = MODELS.get(version or os.environ.get("GPT_VERSION", "6-luna"), "gpt-6-luna")
    pairs = candidate_pairs(masks)
    decisions = []
    pair_dir = out_dir / "fragment_pairs"
    for index, (a, b) in enumerate(pairs):
        cues = geometric_cues(rgb, masks[a], masks[b])
        if geometric_same(cues):
            decisions.append({"a": a, "b": b, "same": True, "by": "geometry", "cues": cues})
            print(f"[fragments] {a} + {b}: SAME (geometry: overlap {cues['overlap']:.2f}, "
                  f"seam edge {cues['seam_edge']:.2f}, solidity {cues['solidity']:.2f})")
            continue
        if (a, b) in asked:
            same = asked[(a, b)]
        elif not api_key:
            print(f"[fragments] OPENAI_API_KEY 가 없어 {a} + {b} 는 별개로 둔다")
            continue
        else:
            image = pair_image(rgb, masks[a], masks[b])
            pair_dir.mkdir(exist_ok=True)
            image.save(pair_dir / f"{index:02d}_{a}__{b}.png")
            same = ask_same(image, labels.get(a, a), labels.get(b, b), api_key, model)
        decisions.append({"a": a, "b": b, "same": same, "by": "gpt", "cues": cues})
        print(f"[fragments] {a} + {b}: {'SAME' if same else 'separate'}")
    parent = {name: name for name in masks}

    def root(name: str) -> str:
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    for decision in decisions:
        if decision["same"]:
            parent[root(decision["a"])] = root(decision["b"])
    grouped: dict[str, list[str]] = {}
    for name in masks:
        grouped.setdefault(root(name), []).append(name)
    groups = [sorted(members, key=lambda name: -int(masks[name].sum()))
              for members in grouped.values() if len(members) > 1]
    cache_path.write_text(json.dumps({"names": signature, "model": model, "rule": RULE_VERSION,
                                      "prompt": PROMPT_VERSION, "decisions": decisions,
                                      "groups": groups}, indent=2))
    return groups
