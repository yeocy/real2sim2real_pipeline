"""기존 씬에서 선택한 요인만 바꾸는 독립 Augmentation 파이프라인."""
import base64
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False))


def validate_selection(raw, names, roles):
    rows = raw.get("objects", [])
    if len(rows) != len(names) or {r.get("name") for r in rows} != set(names):
        raise ValueError("태스크 판단은 모든 씬 물체를 중복 없이 포함해야 합니다")
    if any(r.get("role") not in ("manipulated", "target", "unrelated") for r in rows):
        raise ValueError("알 수 없는 물체 역할")
    selected = [r["name"] for r in rows if r["role"] in roles]
    if not selected:
        raise ValueError("Augmentation할 태스크 물체가 없습니다")
    return selected


def select_task_objects(scene, det, instruction, image, out, cfg, api_key):
    """기존 씬 ID를 그대로 사용해 태스크 조작 물체/목적지를 판별한다."""
    names = list(scene["objects"])
    roles = cfg.get("roles", ["manipulated", "target"])
    if not roles or set(roles) - {"manipulated", "target"}:
        raise ValueError("roles must contain manipulated and/or target")
    hints = dict(zip(det["names"], det["phrases"]))
    if set(names) - set(hints):
        raise ValueError("씬 객체와 Step 1 검출 ID가 일치하지 않습니다")
    fingerprint = hashlib.sha256(Path(image).read_bytes() + json.dumps(
        [instruction, scene, det, roles, cfg.get("model", "gpt-6-luna"), 1], sort_keys=True).encode()).hexdigest()
    cache = Path(out) / "task_objects.json"
    if cfg.get("use_cache", True) and cache.exists():
        previous = read_json(cache)
        if previous.get("key") == fingerprint:
            return validate_selection(previous, names, roles)
    from openai import OpenAI
    from our_method.pipeline.scene_object_filter import SceneObjectFilter
    annotated = Path(out) / "task_objects.png"
    idx = {n: i for i, n in enumerate(det["names"])}
    SceneObjectFilter._annotate(str(image), names, [det["boxes"][idx[n]] for n in names], str(annotated))
    prompt = (
        "Identify objects used to execute this robot instruction: " + instruction + "\n"
        "The photo labels existing object IDs. Preserve these IDs EXACTLY. For EVERY listed object assign "
        "one role: manipulated (robot must grasp/move/operate it), target (destination or task appliance), "
        "or unrelated (distractor/background). Tables, floors and walls are unrelated. "
        "Use the photo to distinguish instances.\n" + json.dumps([{ "name": n, "hint": hints[n]} for n in names])
        + '\nReturn JSON {"objects":[{"name":"existing ID","role":"...","reason":"..."}]}.'
    )
    response = OpenAI(api_key=api_key).responses.create(
        model=cfg.get("model", "gpt-6-luna"), text={"format": {"type": "json_object"}},
        input=[{"role": "user", "content": [
            {"type": "input_text", "text": prompt},
            {"type": "input_image", "image_url": "data:image/png;base64," + base64.b64encode(annotated.read_bytes()).decode(),
             "detail": "high"}]}])
    raw = json.loads(response.output_text)
    selected = validate_selection(raw, names, roles)
    write_json(cache, {**raw, "key": fingerprint, "instruction": instruction, "selected": selected})
    return selected


def make_variants(scene, selected, rows, n_candidates=3):
    """category/model/scale만 교체. 원본 pose와 목표 bbox 크기를 유지한다."""
    by_name = {}
    for name in selected:
        candidates = [r for r in rows if r.get("source_detection") == name]
        if len(candidates) != n_candidates or {r.get("gpt_candidate_index") for r in candidates} != set(range(n_candidates)):
            raise ValueError(f"{name}: 정확히 {n_candidates}개의 SAM3D 후보가 필요합니다")
        by_name[name] = {r["gpt_candidate_index"]: r for r in candidates}
    variants = []
    for i in range(n_candidates):
        result = deepcopy(scene)
        for name in selected:
            row = by_name[name][i]
            extent = np.asarray(row["extent"], dtype=float)
            target = np.asarray(scene["objects"][name]["bbox_extent"], dtype=float)
            if (extent.shape != (3,) or target.shape != (3,) or not np.isfinite([extent, target]).all()
                    or (extent <= 0).any() or (target <= 0).any()):
                raise ValueError(f"{name}: 올바른 에셋 크기가 필요합니다")
            result["objects"][name].update(category=row["category"], model=row["model"],
                                           scale=(target / extent).tolist())
        variants.append(result)
    return variants


def merge_pools(out, source_pool, generated_pool, scene, rows):
    """원본/후보 USD를 별도 풀에 symlink. 원본 풀에는 쓰지 않는다."""
    root = Path(out)
    replacements = {(r['category'], r['model']) for r in rows}
    entries = [(source_pool, o["category"], o["model"]) for o in scene["objects"].values()
               if (o['category'], o['model']) not in replacements]
    entries += [(generated_pool, r["category"], r["model"]) for r in rows]
    for pool, category, model in entries:
        if any(Path(v).name != v or v in (".", "..", "") for v in (category, model)):
            raise ValueError("Invalid category/model ID")
        source = Path(pool) / "og_dataset" / "objects" / category / model
        if not any((source / "usd" / f"{model}{suffix}").exists() for suffix in (".encrypted.usd", ".usd")):
            raise FileNotFoundError(f"USD가 없습니다: {source}")
        dest = root / "og_dataset" / "objects" / category / model
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.is_symlink() and dest.resolve() == source.resolve():
            continue
        if dest.exists() or dest.is_symlink():
            raise ValueError(f"에셋 ID/출력 경로 충돌: {dest}")
        dest.symlink_to(source.resolve(), target_is_directory=True)
    write_json(root / "sam3d_assets.json", rows)
    return str(root.resolve())


def run_augmentation(config, api_key=None):
    """enabled=False이면 입력 확인, 폴더 생성, API/서버 호출 모두 하지 않는다."""
    if config.get("enabled", False) is False:
        return {"enabled": False, "scenes": []}
    if config.get("enabled") is not True:
        raise ValueError("enabled must be a YAML boolean")
    factor = config.get("factor")
    if factor not in ("F1", "F2", "F3", "F5"):
        raise ValueError("지원하는 요인: F1 / F2 / F3 / F5")
    for key in ("scene", "step_1", "inputs_dir", "source_pool", "output_dir", "instruction"):
        if not config.get(key):
            raise ValueError(f"필수 설정: {key}")
    source = Path(config["scene"]).resolve()
    scene = read_json(source)
    if not scene.get("objects") or "cam_pose" not in scene:
        raise ValueError("단일 scene_*_info.json을 지정해야 합니다")
    step = read_json(config["step_1"])
    det = read_json(step["detected_categories"])
    if set(scene["objects"]) - set(det["names"]):
        raise ValueError("기존 씬 객체 ID와 Step 1 검출 ID가 일치해야 합니다")
    # Fail before API calls if the existing scene cannot be reused.
    required = [Path(step["input_rgb"]), Path(config["inputs_dir"]) / "camera_info.json"]
    if factor in ("F1", "F2"):
        required.append(Path(config["inputs_dir"]) / "camera_depth.npy")
    for name, obj in scene["objects"].items():
        for component in (obj["category"], obj["model"]):
            if Path(component).name != component or component in (".", "..", ""):
                raise ValueError("Invalid source category/model ID")
        model = obj["model"]
        usd_dir = Path(config["source_pool"]) / "og_dataset/objects" / obj["category"] / model / "usd"
        if not any((usd_dir / f"{model}{s}").is_file() for s in (".usd", ".encrypted.usd")):
            raise FileNotFoundError(f"원본 씬의 USD가 없습니다: {usd_dir}")
        if "bbox_extent" not in obj:
            raise ValueError(f"{name}: 원본 bbox_extent가 필요합니다")
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    key = hashlib.sha256(json.dumps([scene, config, step, det], sort_keys=True).encode()).hexdigest()[:12]
    out = Path(config["output_dir"]).resolve() / ("_work" if config.get("single_scene") else factor) / key
    protected = [source.parent, Path(config["source_pool"]).resolve(), Path(config["inputs_dir"]).resolve(),
                 Path(config["step_1"]).resolve().parent]
    if any(out == p or p.is_relative_to(out) or out.is_relative_to(p) for p in protected):
        raise ValueError("출력 폴더는 원본 씬/풀/입력과 분리해야 합니다")
    out.mkdir(parents=True, exist_ok=True)
    selected, reports = [], []
    if factor != "F5":
        selection_cfg = dict(config.get("selection", {}))
        if factor in ('F1', 'F2') and config.get('single_scene'):
            selection_cfg['roles'] = ['manipulated', 'target']
        selection_out = Path(config.get('selection_cache_dir') or out)
        selection_out.mkdir(parents=True, exist_ok=True)
        selected = select_task_objects(scene, det, config["instruction"], step["input_rgb"], selection_out, selection_cfg, api_key)
    reference = None
    if config.get("reference_image") and factor != "F5":
        from our_method.pipeline.augmentation_reference import reference_objects
        reference = reference_objects(scene, selected, det, step, config["reference_image"], out,
                                      {**config.get("selection", {}), "instruction": config["instruction"]}, api_key)
    merged = str(Path(config["source_pool"]).resolve())
    if factor == "F3":
        from our_method.pipeline.pose_augmentation import prepare_pose_variants
        pose_cfg = dict(config.get("pose", {}))
        if config.get('single_scene'):
            pose_cfg['n_scenes'] = 1
        if reference:
            pose_cfg["reference"] = reference
        variants, reports = prepare_pose_variants(scene, selected, step, config["inputs_dir"],
                                                   config["source_pool"], out, pose_cfg)
    elif factor == "F5":
        from our_method.pipeline.background_augmentation import generate_background_variants
        background_cfg = dict(config.get("background", {}))
        if config.get("reference_image"):
            from our_method.pipeline.augmentation_reference import background_descriptions
            background_cfg["prompts"] = background_descriptions(
                config["reference_image"], background_cfg["source_dir"], out, config.get("selection", {}), api_key)
            background_cfg["reference_image"] = config["reference_image"]
        if config.get('single_scene'):
            background_cfg['n_scenes'] = 1
            background_cfg['prompts'] = background_cfg['prompts'][:1]
        variants, reports = generate_background_variants(scene, config["inputs_dir"], out, background_cfg, api_key)
    elif factor == 'F2' and config.get('single_scene'):
        from our_method.pipeline.texture_augmentation import retexture_objects
        if not reference:
            raise ValueError('F2 texture transfer requires the failed first image and segmentation')
        pool, rows, report = retexture_objects(scene, selected, config['source_pool'], reference, out)
        variants, reports = [deepcopy(scene)], [report]
        merged = merge_pools(out / 'asset_pool', config['source_pool'], pool, scene, rows)
    else:
        from our_method.pipeline.gpt_image_inputs import gpt_image_call
        from our_method.pipeline.sam3d_asset_generation import SAM3DAssetGenerator
        n_candidates = 1 if config.get('single_scene') else 3
        generation = dict(config.get("gpt_image", {}), enabled=True, n_candidates=n_candidates, augmentation_factor=factor)
        if reference:
            generation["reference_crops"] = reference["crops"]
            if factor == 'F1':
                generation['reference_image'] = reference['image']
                generation['reference_masks'] = reference['masks']
        pool = SAM3DAssetGenerator()(
            step_1_output_path=config["step_1"], keep_names=selected, save_dir=str(out / "generation"),
            inputs_dir=config["inputs_dir"], pool_root=str(out / "generated_pool"),
            gpus=config.get("gpus", "auto"), title=config["instruction"], use_cache=config.get("use_cache", True),
            gpt_image=gpt_image_call({"gpt_image": generation}), api_key=api_key, model_prefix=f"aug{factor.lower()}{key}",
            builder_stages='sam3d,mesh,usd,render,overview' if config.get('single_scene') else None)
        rows = read_json(Path(pool) / "sam3d_assets.json")
        variants = make_variants(scene, selected, rows, n_candidates)
        merged = merge_pools(out / "asset_pool", config["source_pool"], pool, scene, rows)
    paths = []
    for i, variant in enumerate(variants):
        variant["asset_pool_root"] = merged
        path = out / f"scene_{i}_info.json"
        write_json(path, variant)
        paths.append(str(path))
    result = {"enabled": True, "factor": factor, "source_scene": str(source), "selected": selected,
              "scenes": paths, "asset_pool_root": merged, "reports": reports}
    if config.get("reference_image"):
        result.update(reference_image=config["reference_image"], prediction=config.get("prediction"))
    if factor in ("F1", "F2"):
        result["n_candidates_per_object"] = 1 if config.get('single_scene') else 3
    write_json(out / "manifest.json", result)
    return result
