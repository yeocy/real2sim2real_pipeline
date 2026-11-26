"""
sam3d_asset_generation.py — Step 1.5: Step 1 이 검출하고 필터(GPT)가 남긴 물체를 SAM3D 로 만들어 풀을 짓는다.

씬에 넣을 물체를 사람이 고르지 않는다. 고르는 것은 모두 API(GPT) 다.
  Step 1  (GPT)  물체 캡션 + 마스크
  필터    (GPT)  SceneObjectFilter: keep / discard (작업면 테이블은 D0 으로 항상 뺀다)
  occfill        keep 된 물체 중 많이 가려진 것은 숨은 부분(색 + 완성 윤곽)을 채워 그 물체의 SAM3D 입력으로 쓴다
                 (occlusion_fill.py, 레포의 occfill/). 실치수/정렬은 보이는 마스크 그대로
  여기서         keep 된 검출마다 Step 1 마스크로 SAM3D 메시 생성 -> sam3d_asset_builder.py 로 풀 생성
                 (실치수 굽기, 텍스처, OG USD, retrieval 뷰 렌더, overview.png)
                 + [align] 입력 카메라 render-and-compare 로 yaw(z_angle)와 바닥 xy 를 맞춘다
  Step 2/3       그 풀로 매칭, 배치. 풀 모델은 실치수가 구워져 있어 Step 3 가 스케일을 바꾸지 않는다.
                 정렬 pose(registration.pose_cam)가 있는 검출은 Step 3 이 Step 2 의 cousin/yaw 대신
                 자기 에셋을 그 pose 로 놓는다 (asset_pool.sam3d_pose, real_scene_generation).

이름 규칙 (사람이 적지 않는다):
  category = Step 1 캡션을 소문자 + '_' 로 (예: "small plate" -> small_plate)
  model    = 검출 이름에서 '_' 를 뺀 것 (예: small_plate_1 -> smallplate1). 모델명에 '_' 는 쓸 수 없다.
"""
import os
import re
import sys
import json
import shutil
import subprocess

import cv2
import numpy as np
import yaml
from loguru import logger as log

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BUILDER = os.path.join(REPO, "our_method_test", "sam3d_asset_builder.py")
IMAGE_STEM = "scene"
OCCFILL_INPUTS = "occfill_inputs"


def generator_call(config):
    return config["pipeline"].get("SAM3DAssetGenerator", {}).get("call", {})


def sam3d_enabled(config):
    return bool(generator_call(config).get("enabled", False))


def sam3d_pool_root(config, save_dir):
    """생성 풀 위치. call.pool_root 가 없으면 <save_dir>/sam3d_pool (결과 폴더 안에 같이 남는다)."""
    root = generator_call(config).get("pool_root")
    return os.path.abspath(root) if root else os.path.join(os.path.abspath(save_dir), "sam3d_pool")


def _category(phrase):
    return re.sub(r"[^a-z0-9]+", "_", phrase.lower()).strip("_")


def _model(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


class SAM3DAssetGenerator:
    def __call__(self, step_1_output_path, keep_names, save_dir, inputs_dir, pool_root,
                 image=None, gpus=None, elevation=40.0, title=None, use_cache=True, occfill=None, gpt_image=None,
                 api_key=None, model_prefix="", builder_stages=None, prepare_only=False):
        """
        Args:
            keep_names (list of str): 필터가 keep 한 Step 1 검출 이름
            inputs_dir (str): camera_depth.npy, camera_info.json 이 있는 입력 폴더 (실치수 측정용)
            image (None or str): SAM3D 입력 이미지. None 이면 Step 1 입력(input_rgb).
                같은 카메라의 고해상도 이미지가 있으면 주는 게 좋다 (작은 물체 품질)
            gpus (None or str): 원격 SAM3D 서버의 빈 GPU (예: "6,7")
            occfill (None or dict): occlusion_fill.occfill_call() 결과. enabled 면 가려진 물체를 채워 SAM3D 에 넣는다
            gpt_image (None or dict): gpt_image_inputs.gpt_image_call() 결과. enabled 면 물체마다 GPT 가 판단하고
                다시 그린 3~5개 이미지 각각을 SAM3D 에 넣어 모든 에셋을 만든다 (occfill 보다 우선)
            api_key (None or str): gpt_image 용 OpenAI 키

        Returns:
            str: 풀 루트
        """
        step_1 = json.load(open(step_1_output_path))
        det = json.load(open(step_1["detected_categories"]))
        idx = {n: i for i, n in enumerate(det["names"])}
        assets = [{"instance": f"{n}_0", "detection": n, "category": _category(det["phrases"][idx[n]]),
                   "model": _model(model_prefix + n), "mass": 0.3} for n in keep_names]

        report = os.path.join(pool_root, "sam3d_assets.json")
        sam3d_dir = os.path.join(os.path.abspath(save_dir), "sam3d")
        spec_path = os.path.join(sam3d_dir, "spec.yaml")

        src = image or step_1["input_rgb"]
        img = cv2.imread(src)
        h, w = img.shape[:2]
        # Step 1 마스크(입력 해상도) -> SAM3D 이미지 해상도
        # *_mask_pruned.png 는 점군용으로 픽셀을 솎아낸 점무늬라 SAM3D 입력/치수 측정에 쓰면 안 된다.
        seg_dir = det["segmentation_dir"]
        vis_masks = {}
        for n in keep_names:
            m = cv2.imread(os.path.join(seg_dir, f"{n}_nonprojected_mask.png"), cv2.IMREAD_GRAYSCALE)
            vis_masks[n] = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 127

        # 같은 물체(content_refine 이 나눈 같은 그릇의 조각들): 대표 하나만 SAM3D 로 만들고 나머지는 메시를 공유한다
        refine_path = os.path.join(seg_dir, "content_refine", "refine.json")
        groups = json.load(open(refine_path)).get("groups", []) if os.path.exists(refine_path) else []
        share_rep = {}
        for g in groups:
            members = [n for n in g.get("piece_names", []) if n in vis_masks]
            if len(members) > 1:
                rep = max(members, key=lambda n: vis_masks[n].sum())
                share_rep.update({n: rep for n in members})
        # 대표가 아닌 조각은 풀에 넣지 않는다. Step 3 이 대표를 개수만큼 그릇에 떨어뜨린다 (drop_pieces.py)
        drop_groups = []
        for g in groups:
            members = [n for n in g.get("piece_names", []) if n in vis_masks]
            if len(members) >= 1 and g.get("container_name") in vis_masks:   # 하나짜리 내용물도 그릇 안에 떨어뜨린다
                drop_groups.append({"rep": share_rep.get(members[0], members[0]), "container": g.get("container_name"),
                                    "count": len(members), "members": members})
        assets = [a for a in assets if share_rep.get(a["detection"], a["detection"]) == a["detection"]]
        keep_names = [n for n in keep_names if share_rep.get(n, n) == n]
        all_masks = dict(vis_masks)        # 가림 판정은 대표가 아닌 조각까지 포함한 전체 마스크로 한다
        vis_masks = {n: vis_masks[n] for n in keep_names}
        # 안이 빈 용기(내용물을 나눈 그릇, 조각을 떨어뜨릴 그릇)는 오목한 충돌체 (CoACD) 로 만든다
        hollow = {g.get("container_name") for g in groups} | {g["container"] for g in drop_groups}
        for a in assets:
            if a["detection"] in hollow:
                a["collision"] = "coacd"
        if drop_groups:
            log.info(f"[SAM3D] 같은 조각은 대표 하나만 생성 (Step 3 에서 개수만큼 떨어뜨림): "
                     f"{[(g['rep'], g['count'], g['container']) for g in drop_groups]}")

        # gpt_image: generate every similar-instance image as a separate full SAM3D asset
        gen = {}
        if gpt_image and gpt_image.get("enabled"):
            from our_method.pipeline.gpt_image_inputs import GPTImageInputs
            kinds, hints, piece_group = {}, {}, {}
            empty = {g.get("container_name") for g in groups}
            pieces = {p: g for g in groups for p in g.get("piece_names", [])}
            for n in keep_names:
                phrase = det["phrases"][idx[n]]
                if n in empty:
                    g = next(g for g in groups if g.get("container_name") == n)
                    kinds[n], hints[n] = "empty_container", f"{phrase} that holds {g.get('contents')}"
                elif n in pieces:
                    kinds[n], hints[n] = "piece", f"one piece of {pieces[n].get('contents')}"
                    piece_group[n] = pieces[n].get("container_name")
                else:
                    kinds[n], hints[n] = "object", phrase
            # 가려진 물체: 가리는 물체를 실제 사진에서 지워 채운다 (세라프 occfill LaMa)
            filled = {}
            if gpt_image.get("inpaint_occluded"):
                from our_method.pipeline.gpt_image_inputs import find_occluders, inpaint_objects
                occl = {n: v for n, v in find_occluders(all_masks, gpt_image.get("occluder_min_frac", 0.02)).items()
                        if n in vis_masks}
                if occl:
                    dep = np.load(os.path.join(inputs_dir, "camera_depth.npy"))
                    dep = dep[..., 0] if dep.ndim == 3 else dep
                    cinfo = json.load(open(os.path.join(inputs_dir, "camera_info.json")))
                    sx = w / cinfo["intrinsics"]["image_width"]
                    K = np.array(cinfo["intrinsics"]["matrix"], dtype=np.float64)
                    K[:2] *= sx
                    filled = inpaint_objects(img, cv2.resize(dep, (w, h), interpolation=cv2.INTER_NEAREST), K,
                                             all_masks, occl, os.path.join(os.path.abspath(save_dir), "inpaint"),
                                             use_cache=gpt_image.get("use_cache", True))
            gen_masks = {n: (filled[n][1] if n in filled else vis_masks[n]) for n in keep_names}
            gen = GPTImageInputs(api_key or os.environ.get("OPENAI_API_KEY"), gpt_image, title or "",
                                 os.path.join(os.path.abspath(save_dir), "gpt_image"))(
                img, gen_masks, kinds, hints, groups=piece_group,
                images={n: filled[n][0] for n in filled})
            # 에셋 카테고리 = GPT 가 장면 맥락으로 판단한 이름 (Step 1 캡션은 'candy' 처럼 틀릴 수 있다)
            for a in assets:
                r = gen.get(a["detection"])
                if r is not None and r[2].get("asset_name"):
                    a["category"] = _category(r[2]["asset_name"])

            from our_method.pipeline.gpt_image_inputs import expand_gpt_assets
            assets, vis_masks, gen = expand_gpt_assets(assets, vis_masks, gen)
            log.info(f"[SAM3D] GPT redraws -> generate ALL {len(assets)} candidate assets")

        # occfill: 가려진 물체의 숨은 부분을 채운다. 채운 물체가 이전과 다르면 그 물체의 SAM3D 메시를 다시 만든다
        fill_dirs = {}
        if occfill and occfill.get("enabled"):
            from our_method.pipeline.occlusion_fill import OcclusionFiller
            fill_dirs = OcclusionFiller()(
                step_1_dir=os.path.dirname(step_1["detected_categories"]), keep_names=keep_names,
                inputs_dir=inputs_dir, out_dir=os.path.join(os.path.abspath(save_dir), "occfill"),
                fill_when=occfill["fill_when"], min_added=occfill["min_added"], backend=occfill["backend"],
                seraph=occfill["seraph"],
                config_path=occfill.get("config"),
                use_cache=occfill.get("use_cache", True))
        occ_in = os.path.join(sam3d_dir, OCCFILL_INPUTS)
        filled_path = os.path.join(occ_in, "filled.json")
        prev_filled = set(json.load(open(filled_path))) if os.path.exists(filled_path) else set()
        # 물체별 입력 표식: occfill 은 이름, gpt_image 는 "gpt:<이름>:<입력 키>:<고른 후보>" (고른 이미지가 바뀌면 다시 만든다)
        tags = {n for n in fill_dirs if n not in gen} | {f"gpt:{n}:{r[2]['key']}:{r[2]['best']}" for n, r in gen.items()}
        changed = {t.split(":")[1] if t.startswith("gpt:") else t for t in prev_filled ^ tags}
        for n in changed:
            for f in (f"mesh_{IMAGE_STEM}_{n}_0.glb", f"splat_{IMAGE_STEM}_{n}_0.ply"):
                if os.path.exists(os.path.join(sam3d_dir, f)):
                    os.remove(os.path.join(sam3d_dir, f))
        if changed:
            log.info(f"[SAM3D] occfill/gpt_image 입력이 바뀐 물체 {sorted(changed)} -> 그 물체의 SAM3D 메시와 풀을 다시 만든다")

        if use_cache and not changed and os.path.exists(report):
            rows = json.load(open(report))
            have = {(r["category"], r["model"]) for r in rows}
            if have == {(a["category"], a["model"]) for a in assets} and all(
                    os.path.exists(os.path.join(pool_root, "og_dataset", "objects", a["category"], a["model"]))
                    for a in assets):
                log.info(f"[SAM3D] 같은 물체의 풀이 이미 있다 -> 재사용: {pool_root}")
                json.dump(drop_groups, open(os.path.join(pool_root, "drop_groups.json"), "w"), indent=1)
                from our_method.utils.sam3d_pose_alignment import ALIGN_METHOD
                stale = [r["model"] for r in rows if (r.get("registration") or {}).get("method") != ALIGN_METHOD]
                if stale and os.path.exists(spec_path) and (builder_stages is None or 'align' in builder_stages.split(',')):
                    # 정렬(align) 전이나 이전 방식으로 만든 풀: 실측(mesh)부터 크기가 바뀔 수 있으므로
                    # mesh 부터 USD, 렌더까지 다시 만든다 (SAM3D 메시 GLB 는 재사용)
                    log.info(f"[SAM3D] 정렬({ALIGN_METHOD}) 결과가 없다 {stale} -> mesh,align,usd,render,overview 실행")
                    self._run_builder(spec_path, stages="mesh,align,usd,render,overview")
                return pool_root
        if os.path.exists(report):
            # 남길 물체가 바뀌었다 (필터 규칙/판단 변경). 이전 물체의 에셋이 풀에 남으면 Step 2 가 그것과
            # 매칭할 수 있으므로 풀을 비우고 다시 짓는다. SAM3D 메시(<save_dir>/sam3d/*.glb)는 남겨서 재사용한다.
            log.info(f"[SAM3D] 남길 물체가 바뀌어 풀을 다시 짓는다: {pool_root}")
            shutil.rmtree(pool_root)

        mask_dir = os.path.join(sam3d_dir, "sam3", IMAGE_STEM)
        os.makedirs(mask_dir, exist_ok=True)
        img_path = os.path.join(sam3d_dir, f"{IMAGE_STEM}.png")
        cv2.imwrite(img_path, img)
        # 빌더 레이아웃 sam3/<stem>/<prompt>.npy (1,H,W): 실치수(mesh)/정렬(align)/overview 는 항상 이 보이는 마스크
        for n, m in vis_masks.items():
            np.save(os.path.join(mask_dir, f"{n}.npy"), m[None])

        # occfill 로 채운 물체: SAM3D 입력만 물체별 이미지(채운 RGB) + 완성 윤곽으로 바꾼다
        # 빌더 레이아웃 <sam3d_dir>/occfill_inputs/<검출>/<stem>.png, <검출>.npy (spec sam3d.object_inputs)
        shutil.rmtree(occ_in, ignore_errors=True)
        os.makedirs(occ_in)
        if fill_dirs:
            from our_method.pipeline.occlusion_fill import sam3d_input
        for n, d in fill_dirs.items():
            if n in gen:
                continue
            img_f, amodal = sam3d_input(d, img)
            os.makedirs(os.path.join(occ_in, n))
            cv2.imwrite(os.path.join(occ_in, n, f"{IMAGE_STEM}.png"), img_f)
            np.save(os.path.join(occ_in, n, f"{n}.npy"), amodal[None])
        # gpt_image 로 다시 그린 물체: 고른 이미지(흰 배경) + 알파 마스크
        for n, (img_g, m_g, _) in gen.items():
            os.makedirs(os.path.join(occ_in, n))
            cv2.imwrite(os.path.join(occ_in, n, f"{IMAGE_STEM}.png"), img_g)
            np.save(os.path.join(occ_in, n, f"{n}.npy"), m_g[None])
        with open(filled_path, "w") as f:
            json.dump(sorted(tags), f)

        spec = {
            "pool": pool_root,
            "inputs": os.path.abspath(inputs_dir),
            "sam3d_dir": sam3d_dir,
            "image_stem": IMAGE_STEM,
            "title": title or "",
            "elevation": float(elevation),
            "sam3d": {"image": img_path, "from_masks": True, "gpus": gpus, "object_inputs": occ_in},
            # 실측 depth 구멍을 채운 파일이 있으면 크기 측정/정렬에 쓴다 (our_method/utils/depth_fill.py)
            "depth_file": "camera_depth_filled.npy" if os.path.exists(os.path.join(inputs_dir, "camera_depth_filled.npy"))
            else "camera_depth.npy",
            "link_categories": [],
            "assets": assets,
        }
        with open(spec_path, "w") as f:
            yaml.safe_dump(spec, f, allow_unicode=True, sort_keys=False)
        log.info(f"[SAM3D] {len(assets)}개 물체 -> {[a['category'] + '/' + a['model'] for a in assets]}")
        log.info(f"[SAM3D] spec: {spec_path}")

        if prepare_only:
            log.info("[SAM3D] inputs and spec prepared; mesh generation not started")
            return pool_root

        ret = self._run_builder(spec_path, stages=builder_stages)
        # Isaac 은 종료 시 segfault(139) 를 내기도 한다. 산출물로 성공 여부를 본다.
        missing = [a for a in assets if not os.path.exists(os.path.join(
            pool_root, "og_dataset", "objects", a["category"], a["model"], "usd",
            f"{a['model']}.encrypted.usd"))]
        if missing or not os.path.exists(report):
            raise RuntimeError(f"[SAM3D] 풀 생성 실패 (exit {ret}), 빠진 모델: {[a['model'] for a in missing]}")
        json.dump(drop_groups, open(os.path.join(pool_root, "drop_groups.json"), "w"), indent=1)
        log.info(f"[SAM3D] 풀 생성 완료: {pool_root}  (overview: {os.path.join(pool_root, 'overview.png')}, "
                 f"yaw 정렬: {os.path.join(pool_root, 'alignment.png')})")
        return pool_root

    @staticmethod
    def _run_builder(spec_path, stages=None):
        """빌더는 OmniGibson 을 띄우므로 별도 프로세스로 돌린다 (이 프로세스의 sim 상태와 섞이지 않게)."""
        env = dict(os.environ)
        if os.getenv('PRISM_GPU_LOCK_DIR'):
            cpu_stages = stages is None or any(s in stages.split(',') for s in ('sam3d', 'mesh', 'align'))
            env['CUDA_VISIBLE_DEVICES'] = '' if cpu_stages else os.getenv('PRISM_RENDER_CUDA_VISIBLE_DEVICES', '0')
        env["PYTHONPATH"] = REPO + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        cmd = [sys.executable, BUILDER, "--spec", spec_path] + (["--stages", stages] if stages else [])
        return subprocess.run(cmd, env=env).returncode
