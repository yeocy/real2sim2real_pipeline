"""Observe reference RGB only; never read GT axes, scene_spec, state or rollout metadata."""
import base64
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


class ReferenceGPT:
    def __init__(self, api_key, model):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key)
        self.version = "reference"
        self.VERSIONS = {self.version: model}

    def __call__(self, payload, verbose=False):
        payload = {**payload, "max_output_tokens": 8192, "text": {"format": {"type": "json_object"}}}
        response = self.client.responses.create(**payload)
        return response.output_text


def ask(gpt, prompt, images):
    content = [{"type": "input_text", "text": prompt}]
    for image in images:
        # Encode actual pixels, independent of the original input's filename/MIME.
        rgb = cv2.imread(str(image))
        if rgb is None:
            raise ValueError(f"Invalid reference image: {image}")
        png = cv2.imencode('.png', rgb)[1].tobytes()
        content.append({"type": "input_image", "detail": "high",
                        "image_url": "data:image/png;base64," + base64.b64encode(png).decode()})
    return json.loads(gpt({"model": gpt.VERSIONS[gpt.version], "input": [{"role": "user", "content": content}]}))


def reference_objects(scene, selected, det, step, image, out, cfg, api_key):
    """Match source IDs in the failed RGB, then segment them with existing SAM3 machinery."""
    from our_method.pipeline.scene_object_filter import SceneObjectFilter
    from our_method.task_twin.segment import segment_objects
    from our_method.task_twin.common import RunDir
    root = Path(out) / "reference"
    root.mkdir(parents=True, exist_ok=True)
    model = cfg.get("model", "gpt-6-luna")
    key = hashlib.sha256(Path(image).read_bytes() + Path(step["input_rgb"]).read_bytes()
                         + json.dumps([selected, det, scene, model, 1], sort_keys=True).encode()).hexdigest()
    idx = {n: i for i, n in enumerate(det["names"])}
    annotated = root / "source_ids.png"
    SceneObjectFilter._annotate(step["input_rgb"], selected, [det["boxes"][idx[n]] for n in selected], str(annotated))
    gpt = ReferenceGPT(api_key, model)

    def verify(objects, paths):
        from our_method.task_twin.common import draw_contours
        rgb = cv2.imread(str(image))[:, :, ::-1].copy()
        masks = {n: cv2.imread(str(paths[n]), 0) > 127 for n in selected}
        overlay = root / 'verified_instances.png'
        cv2.imwrite(str(overlay), draw_contours(rgb, masks)[:, :, ::-1])
        result = ask(gpt,
            'Verify object INSTANCE correspondences. Image 1 labels task objects in the source scene. '
            'Image 2 is the reference scene in the same camera view, possibly with changed appearance or pose. '
            'Image 3 outlines the proposed reference masks and labels them with source IDs. '
            'For EACH ID, does its mask cover the corresponding task object from image 1? '
            'Reject a different package/container even if its noun or color matches. '
            'Use source location, task role and relationships; the shape may change. '
            'Task: ' + cfg['instruction'] + '. '
            + json.dumps(selected) + ' Return JSON {"objects":[{"key":"...","valid":true,"reason":"..."}]}.',
            [annotated, image, overlay])
        (root/'instance_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
        rows = result.get('objects', [])
        return (len(rows) == len(selected) and {o.get('key') for o in rows} == set(selected)
                and all(o.get('valid') is True for o in rows))

    cache = root / "objects.json"
    if cfg.get("use_cache", True) and cache.exists():
        previous = json.loads(cache.read_text())
        paths = list(previous.get("masks", {}).values()) + list(previous.get("crops", {}).values())
        if previous.get("key") == key and all(Path(v).is_file() for v in paths):
            if set(previous.get("masks", {})) == set(selected):
                if previous.get('segmentation_verified') or verify(previous['objects'], previous['masks']):
                    previous['segmentation_verified'] = True
                    cache.write_text(json.dumps(previous,indent=2,ensure_ascii=False))
                    return previous
    prompt = (
        "Image 1 labels task objects in the source scene; image 2 is a failed rollout initial image from the SAME "
        "camera view, possibly with changed object appearance or pose and a visible robot. Match each source ID "
        "to its corresponding object in image 2 by task role and relationships, including a replacement object "
        "of a different shape. Do not confuse the robot with an object. Task: " + cfg["instruction"] + ". "
        "Use the labeled source instance and image relationships to distinguish different packages; do not "
        "choose an unrelated box just because it shares a name or color. "
        "For EVERY ID return key (exact source ID), name (short noun), sam3_prompt (short noun that segments "
        "its ACTUAL appearance in image 2), description (color/location to distinguish its instance), "
        "and yaw_delta_deg (estimated world vertical-axis rotation from image 1 to image 2). "
        "For symmetric objects with unobservable yaw use zero. If a matching object cannot be identified, "
        "return an empty objects array; do not invent a correspondence. "
        + json.dumps([{ "key": n, "source_hint": det["phrases"][idx[n]]} for n in selected])
        + ' Return JSON {"objects":[{"key":"...","name":"...","sam3_prompt":"...",'
          '"description":"...","yaw_delta_deg":0}]}.'
    )
    raw = ask(gpt, prompt, [annotated, image])
    objects = raw.get("objects", [])
    if len(objects) != len(selected) or {o.get("key") for o in objects} != set(selected):
        raise ValueError("Reference object correspondence is incomplete")
    for obj in objects:
        if not all(isinstance(obj.get(k), str) and obj[k].strip() for k in ("name", "description", "sam3_prompt")):
            raise ValueError("Invalid reference object description")
        if not np.isfinite(float(obj["yaw_delta_deg"])):
            raise ValueError("Invalid reference yaw")
    run = RunDir(str(root))
    rgb = cv2.imread(str(image))[:, :, ::-1].copy()
    masks = segment_objects(gpt, rgb, str(image), objects, run)
    if not verify(objects, {o['key']:run.mask_path(o['key']) for o in objects}):
        raise RuntimeError('Reference mask instance verification rejected a task-object correspondence')
    crops = {}
    for obj in objects:
        name = obj["key"]
        mask = masks[name]
        if mask.shape != rgb.shape[:2] or not mask.any():
            raise ValueError(f"Empty/invalid reference mask: {name}")
        y, x = np.nonzero(mask)
        rgba = np.dstack([rgb, mask.astype(np.uint8) * 255])[y.min():y.max()+1, x.min():x.max()+1]
        path = root / f"{name}_reference.png"
        cv2.imwrite(str(path), rgba[:, :, [2, 1, 0, 3]])
        crops[name] = str(path.resolve())
    result = {"key": key, "image": str(Path(image).resolve()), "objects": objects, "crops": crops,
              "segmentation_verified": True,
              "masks": {o["key"]: run.mask_path(o["key"]) for o in objects}}
    cache.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def background_descriptions(image, source_dir, out, cfg, api_key):
    root = Path(out)
    model = cfg.get("model", "gpt-6-luna")
    source = Path(source_dir) / "background_rgb.png"
    key = hashlib.sha256(Path(image).read_bytes() + source.read_bytes() + model.encode()).hexdigest()
    path = root / "reference_background.json"
    if cfg.get("use_cache", True) and path.exists():
        cached = json.loads(path.read_text())
        if cached.get("key") == key:
            return cached["prompts"]
    raw = ask(ReferenceGPT(api_key, model),
              "Image 1 is the existing EMPTY scene background; image 2 is the failed scene, same camera view. "
              "Describe the table/floor/wall TEXTURE and surface colors seen in image 2. Ignore all robots, objects, "
              "object shadows, geometry changes, camera and lighting differences. Give exactly 3 concise edit "
              "prompts to reproduce the observed background appearance with slight texture variations, preserving "
              "all image 1 surface boundaries and brightness. Return JSON {\"prompts\":[\"...\",\"...\",\"...\"]}.",
              [source, image])
    prompts = raw.get("prompts")
    if not isinstance(prompts, list) or len(prompts) != 3 or any(not isinstance(p, str) or not p.strip() for p in prompts):
        raise ValueError("Reference background description is incomplete")
    path.write_text(json.dumps({"key": key, "prompts": prompts}, indent=2))
    return prompts
