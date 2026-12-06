"""GPT 가 후보 렌더 중에서 고르게 해 작업 물체의 방향(yaw)과 크기를 다듬는다. IoU 로 위치와 크기를 미세 조정한다.

IoU(윤곽 겹침)만으로 맞추면 윤곽이 비슷한 다른 방향(앞뒤가 뒤집힌 시계, 손잡이가 반대인 국자)을 못 가린다.
GPT 에게 숫자를 묻지 않고, 사진 위에 후보를 겹친 그림 여러 장을 보여 주고 사진과 가장 같은 것을 고르게 한다.

  1) 방향: 지금 yaw + 0, 45, ..., 315 도 (8개). 각 후보는 위치를 관측 점 중심에 다시 맞춘다
  2) 크기: 가로(x, y) 배율 0.7, 0.85, 1, 1.2, 1.4 (5개)
  3) 미세 조정: 고른 후보 근처에서 yaw +-15 도, 가로 배율을 IoU 로 맞춘다
각 질문은 VOTES 번 묻고 과반이 나온 답만 쓴다 (과반이 없으면 지금 값을 둔다).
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

from sam3d_pose_alignment import CropRenderer, Z_SLACK, backproject, drop_outliers, refine_scale_silhouette

VOTES = 3
YAW_OFFSETS_DEG = [0, 45, 90, 135, 180, 225, 270, 315]
SIZE_FACTORS = [0.7, 0.85, 1.0, 1.2, 1.4]

PROMPT = (
    "The robot task is \"{task}\". We are building a 3D copy of the {name} outlined in red in the FIRST picture (a crop "
    "of a real photo).\nThe SECOND picture shows {n} numbered candidates. Each candidate is the same crop with a 3D model "
    "drawn over the real object; the candidates differ only in {what}.\n"
    "Which candidate matches the real object in the first picture best - {criterion}? "
    "Answer with the number only."
)
WHAT = {"yaw": ("the rotation of the model about the vertical axis",
                "the same direction for its handle, spout, opening, front face and long side"),
        "size": ("the size of the model",
                 "the same width and length as the real object, not bigger and not smaller")}


def make_renderer(V, F, uvs, tex, depth, info, rgb, mask, support_z):
    m = mask.astype(np.uint8)
    inner = cv2.erode(m, np.ones((3, 3), np.uint8), iterations=2).astype(bool)
    P = drop_outliers(backproject(depth, info, inner if inner.sum() > 30 else mask))
    rd = CropRenderer(V, F, uvs, tex, depth, info, rgb, mask.astype(bool))
    rd.support_z = support_z
    rd.z_range = (support_z - Z_SLACK, support_z + Z_SLACK)
    rd.obs_P_full = P
    obs = rd.cam_pos + rd.dw * (rd.obs_depth / rd.fwd_len)[:, None]
    ov = rd.obs_mask & rd.obs_valid
    rd.obs_points_mean = obs[ov].mean(0) if ov.sum() > 10 else P.mean(0)
    return rd


def _crop(rd, img):
    h, w = rd.shape
    return img.reshape(h, w, -1)


def photo_panel(rd, size=320):
    h, w = rd.shape
    photo = (rd.obs_rgb.reshape(h, w, 3) * 255).astype(np.uint8).copy()
    cs, _ = cv2.findContours(rd.obs_mask.reshape(h, w).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(photo, cs, -1, (255, 30, 30), 2)
    s = size / max(h, w)
    return cv2.resize(photo, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def candidate_panel(rd, yaw, t, k, size=320):
    h, w = rd.shape
    r = rd.render(yaw, t, scale=k)
    photo = rd.obs_rgb.reshape(h, w, 3)
    shade = (0.45 + 0.55 * r["shade"])[:, None]
    ren = np.where(r["hit"][:, None], np.clip(r["rgb"] * shade, 0, 1), photo.reshape(-1, 3)).reshape(h, w, 3)
    out = (ren * 255).astype(np.uint8)
    s = size / max(h, w)
    return cv2.resize(out, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def grid(panels, cols=4):
    h = max(p.shape[0] for p in panels); w = max(p.shape[1] for p in panels)
    cells = []
    for i, p in enumerate(panels):
        c = np.full((h + 30, w, 3), 255, np.uint8); c[30:30 + p.shape[0], :p.shape[1]] = p
        cv2.putText(c, str(i + 1), (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
        cells.append(np.pad(c, ((4, 4), (4, 4), (0, 0)), constant_values=200))
    while len(cells) % cols:
        cells.append(np.full_like(cells[0], 255))
    return np.vstack([np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)])


def _url(a):
    b = io.BytesIO(); Image.fromarray(a).save(b, format="PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def ask(photo, cand_grid, n, kind, task, name, api_key, model="gpt-6-luna", retries=3):
    what, crit = WHAT[kind]
    text = PROMPT.format(task=task, name=name, n=n, what=what, criterion=crit)
    payload = {"model": model, "reasoning_effort": "medium", "max_completion_tokens": 3000, "messages": [{"role": "user", "content": [
        {"type": "text", "text": text}, {"type": "image_url", "image_url": {"url": _url(photo)}},
        {"type": "image_url", "image_url": {"url": _url(cand_grid)}}]}]}
    for attempt in range(retries):
        try:
            r = requests.post("https://api.openai.com/v1/chat/completions", timeout=180, json=payload,
                              headers={"Authorization": f"Bearer {api_key}"})
            r.raise_for_status()
            m = re.search(r"\d+", r.json()["choices"][0]["message"]["content"])
            if m and 1 <= int(m.group()) <= n:
                return int(m.group()) - 1
        except Exception as e:  # noqa: BLE001
            print(f"[gpt_refine] query failed ({attempt + 1}/{retries}): {e}")
            time.sleep(3)
    return None


def vote(photo, cand_grid, n, kind, task, name, api_key, model):
    answers = [ask(photo, cand_grid, n, kind, task, name, api_key, model) for _ in range(VOTES)]
    counts = collections.Counter(a for a in answers if a is not None)
    if not counts:
        return None, answers
    best, c = counts.most_common(1)[0]
    return (best if c * 2 > VOTES else None), answers


def iou_of(rd, yaw, t, k):
    return rd.score(rd.render(yaw, t, color=False, scale=k))[1]["iou"]


def refine_object(rd, yaw0, t0, task, name, api_key, model="gpt-6-luna", save=None, log=print):
    """Returns dict(yaw, t, scale, iou_before, iou_after, yaw_pick, size_pick, votes)."""
    k = np.ones(3)
    t0 = np.asarray(t0, float)
    iou0 = iou_of(rd, yaw0, t0, k)
    photo = photo_panel(rd)
    # 1) 방향
    yaws = [yaw0 + np.radians(d) for d in YAW_OFFSETS_DEG]
    ts = [rd.center_xy(y, t0.copy(), scale=k) for y in yaws]
    g_yaw = grid([candidate_panel(rd, y, t, k) for y, t in zip(yaws, ts)])
    pick_y, ans_y = vote(photo, g_yaw, len(yaws), "yaw", task, name, api_key, model)
    i = 0 if pick_y is None else pick_y
    yaw, t = yaws[i], ts[i]
    # 2) 크기
    ks = [np.array([f, f, 1.0]) for f in SIZE_FACTORS]
    tks = [rd.center_xy(yaw, t.copy(), scale=kk) for kk in ks]
    g_size = grid([candidate_panel(rd, yaw, tt, kk) for kk, tt in zip(ks, tks)], cols=5)
    pick_s, ans_s = vote(photo, g_size, len(ks), "size", task, name, api_key, model)
    j = SIZE_FACTORS.index(1.0) if pick_s is None else pick_s
    k, t = ks[j], tks[j]
    # 3) IoU 미세 조정: yaw +-15 도, 그다음 가로 배율
    best = (iou_of(rd, yaw, t, k), yaw, t)
    for d in (-15, -10, -5, 5, 10, 15):
        y2 = yaw + np.radians(d); t2 = rd.center_xy(y2, t.copy(), scale=k)
        v = iou_of(rd, y2, t2, k)
        if v > best[0] + 0.005:
            best = (v, y2, t2)
    _, yaw, t = best
    b = refine_scale_silhouette(rd, {"scale": k.tolist(), "yaw": yaw, "t": t.tolist(), "cost": 0, "terms": {}}, log=log)
    k, t = np.asarray(b["scale"]), np.asarray(b["t"])
    iou1 = iou_of(rd, yaw, t, k)
    log(f"[gpt_refine] {name}: yaw pick {None if pick_y is None else YAW_OFFSETS_DEG[pick_y]} (votes {ans_y}), "
        f"size pick {None if pick_s is None else SIZE_FACTORS[pick_s]} (votes {ans_s}), IoU {iou0:.3f} -> {iou1:.3f}")
    if save:
        os.makedirs(os.path.dirname(save), exist_ok=True)
        before, after = candidate_panel(rd, yaw0, t0, np.ones(3)), candidate_panel(rd, yaw, t, k)
        top = np.hstack([photo, before, after])
        cv2.imwrite(save, cv2.cvtColor(top, cv2.COLOR_RGB2BGR))
        cv2.imwrite(save.replace(".png", "_yaw.png"), cv2.cvtColor(g_yaw, cv2.COLOR_RGB2BGR))
        cv2.imwrite(save.replace(".png", "_size.png"), cv2.cvtColor(g_size, cv2.COLOR_RGB2BGR))
    return {"yaw": float(yaw), "t": t.tolist(), "scale": k.tolist(), "iou_before": iou0, "iou_after": iou1,
            "yaw_pick_deg": None if pick_y is None else YAW_OFFSETS_DEG[pick_y], "yaw_votes": ans_y,
            "size_pick": None if pick_s is None else SIZE_FACTORS[pick_s], "size_votes": ans_s}


# ------------------------------------------------------------------ 반복 방식
# 사람이 하듯이: 겹친 그림을 보여 주고 -> GPT 가 고칠 값을 말하고 -> 다시 렌더해서 보여 준다. GPT 가 맞다고 하거나
# MAX_ITERS 번이 되면 멈춘다. 마지막 IoU 가 처음보다 IOU_GUARD 넘게 떨어지면 처음 값으로 되돌린다.
MAX_ITERS = int(os.environ.get("GPT_REFINE_ITERS", "10"))
IOU_GUARD = 0.10
ITER_PROMPT = """The robot task is "{task}". We are placing a 3D model of the {name} so that it matches the real object in a photo, seen from the same camera.

Picture 1: crop of the real photo, the real {name} outlined in red.
Picture 2: the same crop with the 3D model drawn on top (opaque).
Picture 3: the same crop, model drawn half-transparent, real object outline in red.

Compare the model with the real object: position, rotation about the vertical axis (which way the handle / spout / opening / front / long side points), width/length, and height.
Directions are as seen in the picture: "right" = to the right in the picture, "away" = farther from the camera (up in the picture). rotate_deg > 0 turns the model counterclockwise seen from above.
{history}
Reply with JSON only:
{{"done": true/false, "move_right_cm": number, "move_away_cm": number, "rotate_deg": number, "scale_width": number, "scale_height": number, "reason": "short"}}
scale_* multiply the current size (1 = keep). Set "done": true (and zeros/ones) only if the model already matches well."""


def _views(rd, yaw, t, k, size=360):
    h, w = rd.shape
    r = rd.render(yaw, t, scale=k)
    photo = rd.obs_rgb.reshape(-1, 3)
    shade = (0.45 + 0.55 * r["shade"])[:, None]
    ren = np.clip(r["rgb"] * shade, 0, 1)
    opaque = np.where(r["hit"][:, None], ren, photo).reshape(h, w, 3)
    half = np.where(r["hit"][:, None], 0.5 * ren + 0.5 * photo, photo).reshape(h, w, 3)
    out = []
    for im in (opaque, half):
        im = (im * 255).astype(np.uint8).copy()
        if len(out) == 1:
            cs, _ = cv2.findContours(rd.obs_mask.reshape(h, w).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(im, cs, -1, (255, 30, 30), 2)
        s = size / max(h, w)
        out.append(cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
    return out


def _ask_json(content, api_key, model, retries=3):
    import json as _json
    payload = {"model": model, "reasoning_effort": "medium", "max_completion_tokens": 4000,
               "messages": [{"role": "user", "content": content}]}
    for attempt in range(retries):
        try:
            r = requests.post("https://api.openai.com/v1/chat/completions", timeout=240, json=payload,
                              headers={"Authorization": f"Bearer {api_key}"})
            r.raise_for_status()
            txt = r.json()["choices"][0]["message"]["content"]
            return _json.loads(re.search(r"\{.*\}", txt, re.S).group())
        except Exception as e:  # noqa: BLE001
            print(f"[gpt_refine] query failed ({attempt + 1}/{retries}): {e}")
            time.sleep(3)
    return None


def refine_object_iterative(rd, yaw0, t0, task, name, api_key, model="gpt-6-luna", save=None, log=print, k0=None):
    """Returns dict(yaw, t, scale(3,), iou_before, iou_after, steps)."""
    fwd = rd.dw.mean(0)[:2]; away = fwd / np.linalg.norm(fwd); right = np.array([away[1], -away[0]])
    k0 = np.ones(3) if k0 is None else np.asarray(k0, float)
    yaw, t, k = float(yaw0), np.asarray(t0, float).copy(), k0.copy()
    iou0 = iou_of(rd, yaw, t, k)
    photo = photo_panel(rd, size=360)
    steps, history, frames = [], "", []
    for it in range(MAX_ITERS):
        opaque, half = _views(rd, yaw, t, k)
        frames.append(np.hstack([photo, opaque, half]))
        content = [{"type": "text", "text": ITER_PROMPT.format(task=task, name=name, history=history)},
                   {"type": "image_url", "image_url": {"url": _url(photo)}},
                   {"type": "image_url", "image_url": {"url": _url(opaque)}},
                   {"type": "image_url", "image_url": {"url": _url(half)}}]
        a = _ask_json(content, api_key, model)
        if a is None:
            break
        step = {"iter": it, "iou": iou_of(rd, yaw, t, k), **a}
        steps.append(step)
        log(f"[gpt_refine] {name} #{it}: IoU {step['iou']:.3f} -> {a}")
        if a.get("done"):
            break
        mr = float(np.clip(a.get("move_right_cm", 0), -15, 15)) / 100
        ma = float(np.clip(a.get("move_away_cm", 0), -15, 15)) / 100
        rot = float(np.clip(a.get("rotate_deg", 0), -180, 180))
        sw = float(np.clip(a.get("scale_width", 1), 0.5, 2.0))
        sh = float(np.clip(a.get("scale_height", 1), 0.5, 2.0))
        t[:2] += mr * right + ma * away
        yaw += np.radians(rot)
        k = k * np.array([sw, sw, sh])
        history += (f"\nStep {it + 1}: you asked move_right {mr * 100:+.1f} cm, move_away {ma * 100:+.1f} cm, rotate {rot:+.0f} deg, "
                    f"scale_width x{sw:.2f}, scale_height x{sh:.2f}. Pictures 2 and 3 now show the result of all steps so far.")
    iou1 = iou_of(rd, yaw, t, k)
    reverted = iou1 < iou0 - IOU_GUARD
    if reverted:
        log(f"[gpt_refine] {name}: IoU {iou0:.3f} -> {iou1:.3f}, dropped too much; keep the original pose")
        yaw, t, k, iou1 = float(yaw0), np.asarray(t0, float), k0, iou0
    opaque, half = _views(rd, yaw, t, k)
    frames.append(np.hstack([photo, opaque, half]))
    log(f"[gpt_refine] {name}: {len(steps)} steps, IoU {iou0:.3f} -> {iou1:.3f}")
    if save:
        os.makedirs(os.path.dirname(save), exist_ok=True)
        w = max(f.shape[1] for f in frames)
        cv2.imwrite(save, cv2.cvtColor(np.vstack([np.pad(f, ((0, 6), (0, w - f.shape[1]), (0, 0)), constant_values=255)
                                                  for f in frames]), cv2.COLOR_RGB2BGR))
    return {"yaw": yaw, "t": t.tolist(), "scale": k.tolist(), "iou_before": iou0, "iou_after": iou1,
            "reverted": bool(reverted), "steps": steps}


# ------------------------------------------------------------------ 회전은 고르기 + 나머지는 반복
# GPT 는 "몇 도 돌려라" 를 숫자로 잘 못 맞힌다. 회전은 90 도 간격 4 개 방향을 보여 주고 고르게 한다.
# 그다음 위치·크기를 반복으로 맞추고, 이때 회전은 회차당 +-ROT_FINE_DEG 안의 미세 조정만 받는다.
ROT_CANDIDATES_DEG = [0, 90, 180, 270]
ROT_FINE_DEG = 15.0
ROT_PROMPT = """The robot task is "{task}". Picture 1 is a crop of a real photo; the real {name} is outlined in red.
Picture 2 shows {n} numbered candidates. In each, a 3D model of the {name} is drawn over the same crop at the same place; the candidates differ ONLY in how the model is turned about the vertical axis.
Ignore small differences in position and size. Which candidate is turned the same way as the real object - its handle, spout, opening, front face, branches or long side pointing in the same direction as in the photo?
Answer with the number only."""


def choose_rotation(rd, yaw, t, k, task, name, api_key, model="gpt-6-luna", log=print):
    yaws = [yaw + np.radians(d) for d in ROT_CANDIDATES_DEG]
    ts = [rd.center_xy(y, t.copy(), scale=k) for y in yaws]
    photo = photo_panel(rd, size=300)
    g = grid([candidate_panel(rd, y, tt, k, size=300) for y, tt in zip(yaws, ts)], cols=4)
    content = lambda: [{"type": "text", "text": ROT_PROMPT.format(task=task, name=name, n=len(yaws))},
                       {"type": "image_url", "image_url": {"url": _url(photo)}}, {"type": "image_url", "image_url": {"url": _url(g)}}]
    answers = []
    for _ in range(VOTES):
        payload = {"model": model, "reasoning_effort": "medium", "max_completion_tokens": 3000, "messages": [{"role": "user", "content": content()}]}
        a = None
        for attempt in range(3):
            try:
                r = requests.post("https://api.openai.com/v1/chat/completions", timeout=180, json=payload,
                                  headers={"Authorization": f"Bearer {api_key}"})
                r.raise_for_status()
                m = re.search(r"\d+", r.json()["choices"][0]["message"]["content"])
                a = int(m.group()) - 1 if m and 1 <= int(m.group()) <= len(yaws) else None
                break
            except Exception as e:  # noqa: BLE001
                print(f"[gpt_refine] query failed ({attempt + 1}/3): {e}"); time.sleep(3)
        answers.append(a)
    c = collections.Counter(a for a in answers if a is not None)
    pick = c.most_common(1)[0][0] if c and c.most_common(1)[0][1] * 2 > VOTES else None
    log(f"[gpt_refine] {name}: rotation votes {[None if a is None else ROT_CANDIDATES_DEG[a] for a in answers]} -> "
        f"{None if pick is None else ROT_CANDIDATES_DEG[pick]}")
    i = 0 if pick is None else pick
    return yaws[i], ts[i], g, answers, pick


def refine_object_hybrid(rd, yaw0, t0, task, name, api_key, model="gpt-6-luna", save=None, log=print, k0=None):
    k0 = np.ones(3) if k0 is None else np.asarray(k0, float)
    t0 = np.asarray(t0, float)
    iou0 = iou_of(rd, yaw0, t0, k0)
    yaw1, t1, g, rot_answers, pick = choose_rotation(rd, float(yaw0), t0.copy(), k0, task, name, api_key, model, log)
    global MAX_ITERS
    out = _iterate(rd, yaw1, t1, k0, task, name, api_key, model, log, rot_limit=ROT_FINE_DEG)
    yaw, t, k, steps, frames = out
    iou1 = iou_of(rd, yaw, t, k)
    reverted = iou1 < iou0 - IOU_GUARD
    if reverted:
        log(f"[gpt_refine] {name}: IoU {iou0:.3f} -> {iou1:.3f}, dropped too much; keep the original pose")
        yaw, t, k, iou1 = float(yaw0), t0, k0, iou0
    photo = photo_panel(rd, size=360)
    start_frame = np.hstack([photo] + list(_views(rd, float(yaw0), t0, k0)))
    frames = [start_frame] + frames
    log(f"[gpt_refine] {name}: rotation pick {None if pick is None else ROT_CANDIDATES_DEG[pick]}, {len(steps)} steps, IoU {iou0:.3f} -> {iou1:.3f}")
    if save:
        os.makedirs(os.path.dirname(save), exist_ok=True)
        w = max(f.shape[1] for f in frames)
        cv2.imwrite(save, cv2.cvtColor(np.vstack([np.pad(f, ((0, 6), (0, w - f.shape[1]), (0, 0)), constant_values=255)
                                                  for f in frames]), cv2.COLOR_RGB2BGR))
        cv2.imwrite(save.replace(".png", "_rot.png"), cv2.cvtColor(g, cv2.COLOR_RGB2BGR))
    return {"yaw": float(yaw), "t": np.asarray(t).tolist(), "scale": np.asarray(k).tolist(), "iou_before": iou0, "iou_after": iou1, "reverted": bool(reverted),
            "rotation_pick_deg": None if pick is None else ROT_CANDIDATES_DEG[pick],
            "rotation_votes": [None if a is None else ROT_CANDIDATES_DEG[a] for a in rot_answers], "steps": steps}


HEIGHT_LIMIT = 0.20   # 높이는 시작(깊이로 잰 값)의 +-20 % 안에서만 바꾼다. 한 시점에서는 '더 높다' 와 '안쪽으로 더 길다' 가 같아 보인다


def _iterate(rd, yaw, t, k, task, name, api_key, model, log, rot_limit=180.0):
    fwd = rd.dw.mean(0)[:2]; away = fwd / np.linalg.norm(fwd); right = np.array([away[1], -away[0]])
    yaw, t, k = float(yaw), np.asarray(t, float).copy(), np.asarray(k, float).copy()
    k_start = k.copy()
    photo = photo_panel(rd, size=360)
    steps, history, frames = [], "", []
    best = (iou_of(rd, yaw, t, k), yaw, t.copy(), k.copy(), 0)     # 회차 중 겹침이 가장 좋았던 상태 (회차 0 = 시작)
    prev_sig, flips = None, 0
    for it in range(MAX_ITERS):
        opaque, half = _views(rd, yaw, t, k)
        frames.append(np.hstack([photo, opaque, half]))
        content = [{"type": "text", "text": ITER_PROMPT.format(task=task, name=name, history=history)
                    + (f"\nThe rotation is already about right; use rotate_deg only for small corrections (at most {rot_limit:.0f} degrees)." if rot_limit < 180 else "")},
                   {"type": "image_url", "image_url": {"url": _url(photo)}},
                   {"type": "image_url", "image_url": {"url": _url(opaque)}},
                   {"type": "image_url", "image_url": {"url": _url(half)}}]
        a = _ask_json(content, api_key, model)
        if a is None:
            break
        step = {"iter": it, "iou": iou_of(rd, yaw, t, k), **a}
        steps.append(step)
        log(f"[gpt_refine] {name} #{it}: IoU {step['iou']:.3f} -> {a}")
        if a.get("done"):
            break
        mr = float(np.clip(a.get("move_right_cm", 0), -15, 15)) / 100
        ma = float(np.clip(a.get("move_away_cm", 0), -15, 15)) / 100
        rot = float(np.clip(a.get("rotate_deg", 0), -rot_limit, rot_limit))
        sw = float(np.clip(a.get("scale_width", 1), 0.5, 2.0))
        sh = float(np.clip(a.get("scale_height", 1), 0.5, 2.0))
        # 같은 수정을 번갈아 내면 (가로 x0.95 <-> x1.05, 왼쪽 <-> 오른쪽) 더 나아지지 않는다. 두 번 연속이면 멈춘다
        sig = np.sign(np.round([mr * 100, ma * 100, rot, np.log(sw) * 100, np.log(sh) * 100], 1))
        if prev_sig is not None and np.any(sig != 0) and np.all((sig == 0) | (sig == -prev_sig)) and np.any((sig != 0) & (prev_sig != 0)):
            flips += 1
        else:
            flips = 0
        prev_sig = sig
        if flips >= 2:
            log(f"[gpt_refine] {name}: GPT 가 같은 수정을 번갈아 내서 멈춤")
            break
        t[:2] += mr * right + ma * away
        yaw += np.radians(rot)
        k = k * np.array([sw, sw, sh])
        k[2] = float(np.clip(k[2], k_start[2] * (1 - HEIGHT_LIMIT), k_start[2] * (1 + HEIGHT_LIMIT)))
        v = iou_of(rd, yaw, t, k)
        if v > best[0]:
            best = (v, yaw, t.copy(), k.copy(), it + 1)
        history += (f"\nStep {it + 1}: you asked move_right {mr * 100:+.1f} cm, move_away {ma * 100:+.1f} cm, rotate {rot:+.0f} deg, "
                    f"scale_width x{sw:.2f}, scale_height x{sh:.2f}. Pictures 2 and 3 now show the result of all steps so far."
                    + (" (Height is limited to +-20% of the measured height.)" if abs(k[2] / k_start[2] - 1) >= HEIGHT_LIMIT - 1e-6 else ""))
    # 마지막 상태가 아니라 겹침이 가장 좋았던 회차의 상태를 쓴다
    _, yaw, t, k, bi = best
    log(f"[gpt_refine] {name}: 겹침이 가장 좋았던 회차 {bi} 의 상태를 씀 (IoU {best[0]:.3f})")
    opaque, half = _views(rd, yaw, t, k)
    frames.append(np.hstack([photo, opaque, half]))
    return yaw, t, k, steps, frames



# ------------------------------------------------------------------ 작업 물체 고르기
TASK_PROMPT = """The robot task is "{task}". The picture shows the scene; detected objects are outlined and numbered.
{listing}
Which numbers are the objects the robot must pick up, use, or put something into/onto to do this task? Include the target container or place if it is one of the numbered objects. Do not include other objects.
Reply with JSON only: {{"task_objects": [numbers]}}"""


def choose_task_objects(rgb, masks, names, task, api_key, model="gpt-6-luna", votes=VOTES, log=print):
    """masks: list of bool (H,W) (rgb 와 같은 해상도). Returns 작업 물체 번호(0부터) 목록 (votes 번 중 과반이 고른 것)."""
    img = rgb.copy()
    colors = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 240, 240), (240, 50, 230), (128, 128, 0)]
    for i, m in enumerate(masks):
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cs, -1, colors[i % len(colors)], 2)
    for i, m in enumerate(masks):
        ys, xs = np.nonzero(m)
        if len(xs):
            x, y = int(np.median(xs)), int(np.median(ys))
            cv2.putText(img, str(i + 1), (x - 8, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 4, cv2.LINE_AA)
            cv2.putText(img, str(i + 1), (x - 8, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    scale = 1024 / max(img.shape[:2])
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    listing = "\n".join(f"{i + 1}: {n}" for i, n in enumerate(names)) + "\n(The names come from a detector and may be wrong; trust the picture.)"
    content = [{"type": "text", "text": TASK_PROMPT.format(task=task, listing=listing)}, {"type": "image_url", "image_url": {"url": _url(img)}}]
    counts, answers = collections.Counter(), []
    for _ in range(votes):
        a = _ask_json(content, api_key, model)
        got = sorted({int(x) - 1 for x in (a or {}).get("task_objects", []) if str(x).isdigit() and 1 <= int(x) <= len(names)})
        answers.append(got); counts.update(got)
    chosen = sorted(i for i, c in counts.items() if c * 2 > votes)
    log(f"[gpt_refine] task objects: {[names[i] for i in chosen]} (votes {answers})")
    return chosen, answers
