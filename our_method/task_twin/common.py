"""입력 폴더, 실행 폴더, 이름 규칙 등 단계들이 같이 쓰는 것."""
import json
import os
import re
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEST_DIR = os.path.join(REPO, "our_method_test")


@dataclass
class Inputs:
    """입력 폴더: camera_rgb.png, camera_depth.npy (m, (H,W) 또는 (H,W,1)), camera_info.json (opengl pose, xyzw)."""
    dir: str

    @property
    def rgb_path(self):
        return os.path.join(self.dir, "camera_rgb.png")

    @property
    def info(self):
        return json.load(open(os.path.join(self.dir, "camera_info.json")))

    def rgb(self):
        return cv2.imread(self.rgb_path)[:, :, ::-1].copy()

    def depth(self):
        d = np.load(os.path.join(self.dir, "camera_depth.npy")).astype(np.float64)
        return d[..., 0] if d.ndim == 3 else d

    @property
    def K(self):
        return np.array(self.info["intrinsics"]["matrix"], dtype=np.float64)

    @property
    def size(self):
        i = self.info["intrinsics"]
        return int(i["image_width"]), int(i["image_height"])

    def T_world_cam(self):
        """카메라(opengl: x 오른쪽, y 위, -z 전방) -> 월드 4x4."""
        c = self.info["camera"]
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat(c["orientation"]).as_matrix()
        T[:3, 3] = c["position"]
        return T


@dataclass
class RunDir:
    """실행 폴더 레이아웃."""
    root: str

    def __post_init__(self):
        self.root = os.path.abspath(self.root)

    def path(self, *p):
        return os.path.join(self.root, *p)

    @property
    def task_json(self):
        return self.path("task.json")

    @property
    def segment_json(self):
        return self.path("segment", "segment.json")

    def mask_path(self, key):
        return self.path("segment", "masks", f"{key}.png")

    @property
    def pool(self):
        return self.path("assets", "pool")

    @property
    def sam3d_dir(self):
        return self.path("assets", "sam3d")

    @property
    def background(self):
        return self.path("background")

    @property
    def scene(self):
        return self.path("scene")


def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def model_name(key):
    """OG 모델명에는 '_' 를 쓸 수 없다."""
    return re.sub(r"[^a-z0-9]", "", key.lower())


def load_mask(path, hw=None):
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE) > 127
    if hw is not None and m.shape != tuple(hw):
        m = cv2.resize(m.astype(np.uint8), (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST) > 0
    return m


def save_mask(path, m):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, m.astype(np.uint8) * 255)


def dump(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def parse_json(text):
    """GPT 응답에서 JSON 객체를 꺼낸다 (마크다운 감싸기 허용)."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise ValueError(f"GPT 응답에 JSON 이 없다: {text!r}")
    return json.loads(m.group(0))


def draw_contours(img, masks, labels=None, colors=None, thickness=2):
    """masks: {key: bool HxW}. 윤곽 + 라벨을 그린 사본 (RGB)."""
    out = img.copy()
    palette = [(0, 255, 0), (255, 80, 80), (80, 160, 255), (255, 200, 0), (255, 0, 255), (0, 255, 255)]
    for i, (k, m) in enumerate(masks.items()):
        if m is None or not m.any():
            continue
        col = (colors or {}).get(k, palette[i % len(palette)])
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cs, -1, col, thickness)
        text = (labels or {}).get(k, str(k))
        ys, xs = np.nonzero(m)
        org = (int(xs.min()), max(int(ys.min()) - 6, 16))
        cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
    return out
