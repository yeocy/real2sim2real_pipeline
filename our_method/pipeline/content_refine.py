"""
content_refine.py — Step 1 안: 내용물이 담긴 용기를 확대해서 다시 나눈다 (RealWorldExtractor.call.refine_contents).

전체 이미지 한 번의 검출로는 그릇 안의 작은 내용물(파 조각, 만두)이 그릇과 한 덩어리로 잡히거나, 덩어리의 일부만 잡힌다
(KIST 실측 씬 2026-10-12: 파가 'green slices in small bowl' 로 DINO 박스가 그릇에 잡혀 중복으로 버려짐, 만두 3개 중 1개만 마스크).
  1) 검출마다 마스크 주변을 정사각형으로 잘라 1024px 로 키운다. 대상 윤곽을 그린 크롭과 함께 GPT 에 묻는다:
     내용물이 담긴 용기인가 / 대상이 내용물 자체인가, 용기 이름, 내용물 이름, 조각 하나의 이름, 조각이 여러 개인가
  2) 용기 크롭에 원격 SAM3 텍스트 프롬프트 [용기, 조각, 대체어...] -> 인스턴스 마스크 (조각이 여러 개면 하나씩)
     SAM3 는 짧고 흔한 이름만 안다 (green onion/candy/sauce 는 못 찾고 green slice/slice/food/powder 는 찾음).
     GPT 이름이 안 되면 FALLBACK_PIECES 로 넘어간다
  3) 용기 = 원래 마스크와 IoU 최대인 용기 인스턴스 - 내용물, 조각 = 용기 영역(볼록 껍질) 안의 인스턴스 각각을 새 검출로
     추가한다. 대상이 내용물 자체였던 검출(예: 'white balls in front bowl')은 조각으로 대체되므로 지운다.
결과: <segmentation_dir>/content_refine/{refine.json, <검출>_crop.png, <검출>_refined.png}
     refine.json 의 groups 는 Step 1.5(gpt_image) 가 빈 용기/조각을 구분하는 데 쓴다 (검출 이름은 이 뒤에 붙으므로
     여기서는 phrase 와 마스크 순서로 적고, Step 1 이 이름을 붙인 뒤 extraction 이 names 를 채운다).
"""
import base64
import json
import os
import re
import shutil
import subprocess

import cv2
import numpy as np
from loguru import logger as log

SAM3_REMOTE = "/home/yeocy/robotics/Kist/Kist/SAM3D/sam3_remote.sh"
SAM3_WORK_DIR = "/mnt/d01/kdg/chan_sam3d_refine"     # 원격 작업 폴더. SAM3D 생성(chan_sam3d)과 나눈다
CROP = 1024
FALLBACK_PIECES = ["slice", "piece", "food", "powder"]

ASK = (
    "The first image is a zoomed crop of a tabletop scene. The second image is the same crop with one object "
    "outlined in green.\n"
    "Question: is the outlined object a CONTAINER (bowl, plate, cup, pot, tray, basket) that currently holds "
    "loose contents (food, ingredients, powder, small items)? If the outlined object is itself the contents "
    "(e.g. food inside a bowl), answer about the container it sits in.\n"
    "Give short, common nouns that a text-prompted segmentation model can find in the crop:\n"
    "- container: the container itself (e.g. 'bowl', 'plastic cup')\n"
    "- contents: the contents as a whole (e.g. 'green onion slices', 'dumplings', 'instant noodle block')\n"
    "- piece: ONE single piece of the contents, singular (e.g. 'green onion slice', 'dumpling', "
    "'instant noodle block'). If the contents are one solid item, piece = that item. If they are a powder or "
    "liquid with no pieces, piece = the contents.\n"
    "- piece_alternatives: 2-3 other very short, common names for the piece (one or two words, e.g. 'slice', "
    "'noodles', 'powder'), in case the segmentation model does not know the first name.\n"
    "- multiple_pieces: true if the contents consist of several separate similar pieces.\n"
    'Return only JSON: {"has_contents": true/false, "outlined_is": "container"|"contents"|"other", '
    '"container": "...", "contents": "...", "piece": "...", "piece_alternatives": ["...", "..."], '
    '"multiple_pieces": true/false}'
)


def _b64(path):
    return base64.b64encode(open(path, "rb").read()).decode()


def _crop_box(m, H, W, pad=1.8, min_side=96):
    ys, xs = np.nonzero(m)
    side = int(max(np.ptp(xs), np.ptp(ys), min_side / pad) * pad)
    side = min(side, H, W)
    cx, cy = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2
    x0 = int(np.clip(cx - side // 2, 0, W - side))
    y0 = int(np.clip(cy - side // 2, 0, H - side))
    return x0, y0, side


def _hull(m):
    out = np.zeros(m.shape, np.uint8)
    pts = cv2.findNonZero(m.astype(np.uint8))
    if pts is not None:
        cv2.fillConvexPoly(out, cv2.convexHull(pts), 1)
    return out.astype(bool)


def _sam3(images_dir, out_dir, prompts):
    """원격 SAM3. 결과 {(이미지 stem, 프롬프트): (masks N×H×W, scores)}"""
    shutil.rmtree(out_dir, ignore_errors=True)
    import hashlib
    remote_key = hashlib.sha256(os.path.abspath(out_dir).encode()).hexdigest()[:16]
    env = dict(os.environ, SAM3_WORK_DIR=f'{SAM3_WORK_DIR}/{remote_key}')
    from contextlib import ExitStack
    with ExitStack() as stack:
        driver = SAM3_REMOTE
        if os.getenv('PRISM_GPU_LOCK_DIR'):
            # SAM3's upstream launcher defaults to cuda:0. Reserve a card with
            # sufficient VRAM, shared with SAM3D's reservations, before launch.
            import fcntl, tempfile, time
            from pathlib import Path
            from our_method_test.sam3d_asset_builder import pick_remote_gpus
            while True:
                gpu = pick_remote_gpus(min_free_mb=8192)
                lock = Path(os.environ['PRISM_GPU_LOCK_DIR'])/'remote'/f'gpu_{gpu}.lock'
                handle = lock.open('a')
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    handle.close();time.sleep(1);continue
                stack.callback(handle.close)
                break
            # Use a private temporary copy; leave the shared upstream tool intact.
            source = Path(SAM3_REMOTE).read_text()
            anchor = "\"bash '$SAM3_REMOTE_DIR/run_infer.sh'"
            if source.count(anchor) != 1:
                raise RuntimeError('Unrecognized SAM3 launcher; cannot select its GPU')
            directory = stack.enter_context(tempfile.TemporaryDirectory(prefix='prism_sam3_driver_'))
            driver = str(Path(directory)/'sam3_remote.sh')
            Path(driver).write_text(source.replace(anchor, "\"CUDA_VISIBLE_DEVICES=$PRISM_SAM3_GPU bash '$SAM3_REMOTE_DIR/run_infer.sh'"))
            os.chmod(driver, 0o600)
            env['PRISM_SAM3_GPU'] = gpu
        r = subprocess.run(["bash", driver, images_dir, out_dir, ",".join(prompts)], env=env,
                           capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(f"{out_dir}/results.json"):
        raise RuntimeError(f"[content_refine] SAM3 실패:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    res = {}
    for x in json.load(open(f"{out_dir}/results.json")):
        stem = os.path.splitext(os.path.basename(x["image"]))[0]
        if x["num_instances"]:
            res[(stem, x["prompt"])] = (np.load(x["mask_npy"]).astype(bool),
                                        np.array([i["score"] for i in x["instances"]]))
    return res


def refine_contents(image_rgb, masks, phrases, gpt, out_dir, verbose=True):
    """
    Args:
        image_rgb (np.ndarray): Step 1 입력 (H, W, 3) RGB
        masks (list of np.ndarray): 검출 마스크 (H, W) bool
        phrases (list of str): 검출 캡션
        gpt (GPT): Step 1 GPT

    Returns:
        (list, list, list, dict): 새 마스크 목록, 새 캡션 목록, 원래 검출 -> 새 검출 인덱스 (지운 것은 None),
            보고 (groups: [{container: 새 인덱스, pieces: [새 인덱스...], ...}])
    """
    H, W = image_rgb.shape[:2]
    os.makedirs(out_dir, exist_ok=True)
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    crops = {}
    for i, m in enumerate(masks):
        if not m.any():
            continue
        x0, y0, side = _crop_box(m, H, W)
        c = cv2.resize(bgr[y0:y0 + side, x0:x0 + side], (CROP, CROP), interpolation=cv2.INTER_LANCZOS4)
        cm = cv2.resize(m[y0:y0 + side, x0:x0 + side].astype(np.uint8), (CROP, CROP),
                        interpolation=cv2.INTER_NEAREST).astype(bool)
        stem = f"det{i}"
        cv2.imwrite(f"{out_dir}/{stem}.png", c)
        o = c.copy()
        cnt, _ = cv2.findContours(cm.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(o, cnt, -1, (0, 255, 0), 3)
        cv2.imwrite(f"{out_dir}/{stem}_outlined.png", o)
        crops[i] = {"stem": stem, "box": [x0, y0, side], "mask": cm}

    # 1) GPT: 용기/내용물 판단
    asks = {}
    for i, c in crops.items():
        payload = {
            "model": gpt.VERSIONS[gpt.version],
            "input": [{"role": "user", "content": [
                {"type": "input_text", "text": ASK},
                {"type": "input_image", "detail": "high",
                 "image_url": "data:image/png;base64," + _b64(f"{out_dir}/{c['stem']}.png")},
                {"type": "input_image", "detail": "high",
                 "image_url": "data:image/png;base64," + _b64(f"{out_dir}/{c['stem']}_outlined.png")}]}],
        }
        resp = gpt(payload, verbose=False)
        mm = re.search(r"\{.*\}", resp or "", re.S)
        try:
            asks[i] = json.loads(mm.group(0)) if mm else {}
        except json.JSONDecodeError:
            asks[i] = {}
        if verbose:
            log.info(f"[content_refine] {phrases[i]:36s} {asks[i]}")
    containers = [i for i, a in asks.items() if a.get("has_contents") and a.get("outlined_is") == "container"
                  and a.get("container") and a.get("piece")]
    report = {"asks": {phrases[i] + f"#{i}": a for i, a in asks.items()}, "groups": []}
    if not containers:
        json.dump(report, open(f"{out_dir}/refine.json", "w"), indent=1)
        return list(masks), list(phrases), list(range(len(masks))), report

    # 2) 용기 크롭에 SAM3
    sam_in = f"{out_dir}/sam3_in"
    shutil.rmtree(sam_in, ignore_errors=True)
    os.makedirs(sam_in)
    prompts = set()
    for i in containers:
        a = asks[i]
        shutil.copy(f"{out_dir}/{crops[i]['stem']}.png", f"{sam_in}/{crops[i]['stem']}.png")
        prompts |= {a["container"], a["piece"], *a.get("piece_alternatives", []), *FALLBACK_PIECES}
    res = _sam3(sam_in, f"{out_dir}/sam3_out", sorted(p for p in prompts if p))

    # 3) 용기 / 조각 정리
    new_masks, new_phrases = list(masks), list(phrases)
    drop = set()
    groups = []
    for i in containers:
        a, c = asks[i], crops[i]
        stem, orig = c["stem"], c["mask"]
        cm, _ = res.get((stem, a["container"]), (np.zeros((0, CROP, CROP), bool), None))
        iou = [(m & orig).sum() / max((m | orig).sum(), 1) for m in cm]
        cont = cm[int(np.argmax(iou))] if iou and max(iou) >= 0.3 else orig
        region = cv2.dilate(_hull(cont | orig).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
        multi = bool(a.get("multiple_pieces"))
        pieces, used = [], None
        for name in [a["piece"], *a.get("piece_alternatives", []), *FALLBACK_PIECES]:
            pm, ps = res.get((stem, name), (np.zeros((0, CROP, CROP), bool), np.zeros(0)))
            keep = [k for k, m in enumerate(pm) if m.sum() and ps[k] >= 0.3
                    and (m & region).sum() / m.sum() > (0.7 if multi else 0.2)
                    and (m & cont).sum() / max((m | cont).sum(), 1) < 0.6]
            if keep:
                # 조각이 하나뿐인 내용물(라면 블록, 가루)은 점수가 가장 높은 인스턴스 하나
                pieces = [pm[k] for k in keep] if multi else [pm[max(keep, key=lambda k: ps[k])]]
                used = name
                break
        if not pieces:
            log.info(f"[content_refine] {phrases[i]}: '{a['piece']}' 조각을 못 찾았다 -> 그대로 둔다")
            continue
        contents = np.any(pieces, axis=0)
        empty = cont & ~cv2.dilate(contents.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)

        x0, y0, side = c["box"]

        def to_full(mc):
            full = np.zeros((H, W), bool)
            full[y0:y0 + side, x0:x0 + side] = cv2.resize(mc.astype(np.uint8), (side, side),
                                                          interpolation=cv2.INTER_NEAREST) > 0
            return full
        new_masks[i] = to_full(empty)
        new_phrases[i] = a["container"]
        full_region = to_full(region)
        piece_idx = []
        for pmask in pieces:
            pf = to_full(pmask)
            if pf.sum() < 20:
                continue
            new_masks.append(pf)
            new_phrases.append(a["piece"])
            piece_idx.append(len(new_masks) - 1)
        # 원래 검출 중 이 용기의 내용물(대부분 용기 영역 안에 있는 다른 검출)은 조각으로 대체
        for j, m in enumerate(masks):
            if j != i and m.any() and (m & full_region).sum() / m.sum() > 0.5 and \
                    asks.get(j, {}).get("outlined_is") == "contents":
                drop.add(j)
        groups.append({"container": i, "container_phrase": a["container"], "contents": a.get("contents"),
                       "piece_phrase": a["piece"], "sam3_prompt": used, "multiple_pieces": multi,
                       "pieces": piece_idx})
        vis = cv2.imread(f"{out_dir}/{stem}.png")
        for m_, col, t in [(empty, (0, 255, 0), 3)] + [(p, (0, 220, 255), 2) for p in pieces]:
            cnt, _ = cv2.findContours(m_.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(vis, cnt, -1, col, t)
        cv2.imwrite(f"{out_dir}/{stem}_refined.png", vis)
        log.info(f"[content_refine] {phrases[i]} -> 빈 '{a['container']}' + '{a['piece']}' 조각 {len(piece_idx)}개 "
                 f"(SAM3 '{used}')")

    # 지운 검출을 빼고 인덱스를 다시 매긴다
    remap, out_m, out_p = {}, [], []
    for k, (m, p) in enumerate(zip(new_masks, new_phrases)):
        if k in drop:
            remap[k] = None
            continue
        remap[k] = len(out_m)
        out_m.append(m)
        out_p.append(p)
    for g in groups:
        g["container"] = remap[g["container"]]
        g["pieces"] = [remap[k] for k in g["pieces"]]
    report["groups"] = groups
    report["dropped"] = [phrases[j] for j in sorted(drop)]
    json.dump(report, open(f"{out_dir}/refine.json", "w"), indent=1)
    if drop:
        log.info(f"[content_refine] 조각으로 대체한 내용물 검출을 지운다: {report['dropped']}")
    return out_m, out_p, [remap[k] for k in range(len(masks))], report
