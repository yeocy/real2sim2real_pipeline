"""orient: 메시의 방향(yaw)을 GPT 가 사진과 비교해 고른다. 크기/위치 정합(빌더 align)보다 먼저 한다.

실루엣/깊이 비교만으로는 상자형 기구(커피 머신)의 앞면과 옆면을 못 가린다 (실루엣이 90 도마다 같다).
사진을 보는 사람은 디스펜서·트레이·손잡이가 어디를 보는지로 바로 안다. 그래서
  1) 메시(mesh 단계 크기, 바로 세운 것)를 사진에서 잰 위치의 받침면 위에 놓고 yaw 를 COARSE 개 돌려
     입력 카메라로 렌더한다 (sam3d_pose_alignment.CropRenderer, 마스크 주변 크롭, 텍스처 + 음영).
  2) 사진의 같은 크롭(물체 확대)과 번호 붙인 후보 격자를 GPT 에 주고, 사진과 후보마다 특징 부품의 위치를 적게 한 뒤
     상위 3 개를 받는다.
  3) 사진과 그 3 개를 같은 크기로 나란히 놓고 GPT 가 하나를 고른다 (12 칸 격자에서 바로 고르면 번호를 헷갈렸다).
  30 도 안의 미세 각도는 GPT 보다 렌더 비교가 정확하므로 빌더 align 이 +-orient_window 에서 맞춘다.
결과 yaw 를 빌더 align 의 yaw 범위(yaw_prior_deg +- yaw_window_deg)로 넘겨 크기/위치는 그 방향에서 맞춘다.
기록: assets/orient/<key>/{photo.png, candidates.png, pick.png, orient.json}
"""
import json
import os

import cv2
import numpy as np
from loguru import logger as log

from our_method.task_twin.common import parse_json
from our_method.task_twin.task_parse import responses_payload
from our_method.utils.sam3d_pose_alignment import CropRenderer, Z_SLACK, backproject, drop_outliers

COARSE = 12              # 30 도 간격. 이 안의 미세 각도는 빌더 align (렌더 비교) 이 +-orient_window 에서 맞춘다
CELL = 320

PROMPT = """The first image is a close-up photo of a {name} ({description}).
The grid shows numbered renders (number in the top-left corner of each cell) of a 3D model of this same object,
seen from the same camera at the same place, each rotated differently about the vertical axis.
Find the renders whose rotation matches the photo.
Step 1: describe in the photo which side of the object faces the camera and where its distinctive parts are as seen
in the image (left / right / centre, front / back), e.g. spout, dispenser, tray, buttons, handle, lid hinge, opening.
Step 2: describe the same for every numbered render (at most 12 words each).
Step 3: list the 3 renders that match best, best first. Ignore lighting, colour shade and small size differences.
Return only JSON: {{"photo": "...", "renders": {{"0": "...", "1": "...", ...}}, "top3": [<n>, <n>, <n>],
"reason": "<one sentence>"}}"""

PICK = """Left: a close-up photo of a {name} ({description}). Right: three renders A, B, C of a 3D model of the same
object from the same camera, rotated differently about the vertical axis.
Which one is rotated the same way as the photo? Look at which side faces the camera and where the distinctive parts
are (left / right / centre, front / back). Ignore lighting, colour shade and small size differences.
Return only JSON: {{"photo": "<where the distinctive parts are in the photo>", "pick": "A" | "B" | "C",
"reason": "<one sentence>"}}"""


def _label(img, text):
    img = img.copy()
    cv2.putText(img, text, (8, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, text, (8, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 0), 2, cv2.LINE_AA)
    return img


class Orienter:
    def __init__(self, gpt, V, F, uvs, tex, inputs, mask):
        rgb, depth, info = inputs.rgb(), inputs.depth(), inputs.info
        self.rd = rd = CropRenderer(V, F, uvs, tex, depth, info, rgb, mask, pad=0.5)
        m = mask.astype(np.uint8)
        k3 = np.ones((3, 3), np.uint8)
        ring = (cv2.dilate(m, k3, iterations=8) - cv2.dilate(m, k3, iterations=3)).astype(bool)
        support_z = float(np.median(backproject(depth, info, ring)[:, 2]))
        P = drop_outliers(backproject(depth, info, mask))
        rd.z_range = (support_z - Z_SLACK, support_z + Z_SLACK)
        obs = rd.cam_pos + rd.dw * (rd.obs_depth / rd.fwd_len)[:, None]
        ov = rd.obs_mask & rd.obs_valid
        rd.obs_points_mean = obs[ov].mean(0) if ov.sum() > 10 else P.mean(0)
        self.t0 = np.array([P[:, 0].mean(), P[:, 1].mean(), support_z])
        self.gpt = gpt

    def photo(self):
        h, w = self.rd.shape
        return self._square((self.rd.obs_rgb.reshape(h, w, 3) * 255).astype(np.uint8))

    def render(self, yaw):
        rd = self.rd
        t = rd.center_xy(yaw, self.t0)
        r = rd.render(yaw, t)
        h, w = rd.shape
        img = np.where(r["hit"][:, None], r["rgb"] * (0.45 + 0.55 * r["shade"])[:, None], 0.85)
        return self._square((img.reshape(h, w, 3) * 255).astype(np.uint8))

    def cost(self, yaw):
        """렌더 비교 비용 (CropRenderer.score: 1-IoU, 깊이, 색). 위치는 그 yaw 에서 맞춘다."""
        t = self.rd.center_xy(yaw, self.t0)
        return self.rd.score(self.rd.render(yaw, t))[0]

    @staticmethod
    def _square(img):
        h, w = img.shape[:2]
        s = max(h, w)
        out = np.full((s, s, 3), 217, np.uint8)
        out[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = img
        return cv2.resize(out, (CELL, CELL), interpolation=cv2.INTER_AREA)

    def _ask(self, text, images, max_tokens):
        """GPT JSON 응답. 형식이 깨지면(길이 초과로 잘림 등) 두 번까지 다시 묻는다."""
        last = None
        for _ in range(3):
            resp = self.gpt(responses_payload(self.gpt, text, images, max_tokens=max_tokens), verbose=False)
            try:
                return parse_json(resp)
            except Exception as e:      # noqa: BLE001
                last = e
                log.warning(f"[orient] GPT 응답을 읽지 못해 다시 묻는다: {e}")
        raise RuntimeError(f"[orient] GPT 응답 형식 오류: {last}")

    def top3(self, yaws, name, description, out_dir):
        """1) 후보 격자에서 상위 3 개 (GPT)."""
        cells = [_label(self.render(y), str(i)) for i, y in enumerate(yaws)]
        cols = 4
        while len(cells) % cols:
            cells.append(np.full_like(cells[0], 255))
        grid = np.vstack([np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)])
        photo_path, grid_path = os.path.join(out_dir, "photo.png"), os.path.join(out_dir, "candidates.png")
        cv2.imwrite(photo_path, self.photo()[:, :, ::-1])
        cv2.imwrite(grid_path, grid[:, :, ::-1])
        j = self._ask(PROMPT.format(name=name, description=description), [photo_path, grid_path], 4000)
        top = [int(i) for i in j.get("top3", []) if 0 <= int(i) < len(yaws)][:3]
        return top or [0, 1, 2], j

    def pick(self, yaws, top, name, description, out_dir):
        """2) 사진과 상위 3 개를 같은 크기로 나란히 놓고 하나를 고른다 (GPT). 12 칸 격자보다 덜 헷갈린다."""
        cells = [_label(self.photo(), "photo")] + [_label(self.render(yaws[i]), "ABC"[k]) for k, i in enumerate(top)]
        path = os.path.join(out_dir, "pick.png")
        cv2.imwrite(path, np.hstack(cells)[:, :, ::-1])
        j = self._ask(PICK.format(name=name, description=description), [path], 1000)
        k = "ABC".find(str(j.get("pick", "A")).strip().upper()[:1])
        return top[k if 0 <= k < len(top) else 0], j

    def __call__(self, name, description, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        yaws = np.radians(np.arange(COARSE) * 360.0 / COARSE - 180.0)
        top, j1 = self.top3(yaws, name, description, out_dir)
        best, j2 = self.pick(yaws, top, name, description, out_dir)
        yaw = float(np.degrees(yaws[best]))
        rec = {"yaw_deg": yaw, "yaws_deg": np.degrees(yaws).tolist(), "grid": j1, "pick": j2,
               "top3": top, "best": best}
        json.dump(rec, open(os.path.join(out_dir, "orient.json"), "w"), indent=1, ensure_ascii=False)
        log.info(f"[orient] {name}: yaw {yaw:+.0f} deg (top3 {top} -> #{best}) photo: {j2.get('photo', '')}")
        return yaw


def orient_objects(objects, masks, inputs, run, gpt_version="6-luna"):
    """복원할 물체마다 GPT 로 yaw 를 고른다. 반환 {key: yaw_deg}. mesh 단계(+ upright) 뒤의 npz 를 쓴다."""
    from our_method.models.gpt import GPT
    from our_method.task_twin.common import model_name
    gpt = GPT(api_key=os.environ["OPENAI_API_KEY"], version=gpt_version, log_dir_tail="_task_twin_orient")
    out = {}
    for o in objects:
        d = np.load(os.path.join(run.pool, "_build", f"{model_name(o['key'])}.npz"))
        tex = str(d["tex"]) if "tex" in d.files else ""
        tex = cv2.imread(tex)[:, :, ::-1] if tex and os.path.exists(tex) else None
        orienter = Orienter(gpt, d["verts"], d["faces"], d["uvs"] if len(d["uvs"]) else None, tex, inputs,
                            masks[o["key"]])
        out[o["key"]] = orienter(o["name"], o["description"], run.path("assets", "orient", o["key"]))
    return out
