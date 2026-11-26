"""F5: generate changed empty backgrounds, reuse metric depth and emit textured meshes."""
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


def load_background_tool(name):
    path = Path(__file__).resolve().parents[2] / "our_method_test" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"augmentation_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def generate_background_variants(scene, inputs_dir, out, cfg, api_key=None):
    """Use the existing background generator's image edit, never include foreground layers."""
    source = Path(cfg["source_dir"]).resolve()
    prompts = cfg.get("prompts", [])
    if len(prompts) != cfg.get('n_scenes', 3) or any(not isinstance(p, str) or not p.strip() for p in prompts):
        raise ValueError("F5 background.prompts must match n_scenes")
    model = cfg.get("image_model", "gpt-image-1")
    if model == "lama":
        raise ValueError("F5 needs a prompt-conditioned image generator, not LaMa removal")
    rgb_path, depth_path = source / "background_rgb.png", source / "background_depth.npy"
    rgb = np.array(Image.open(rgb_path).convert("RGB"))
    depth = np.load(depth_path)
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if depth.ndim != 2 or depth.shape != rgb.shape[:2]:
        raise ValueError("Background RGB/depth must share the same camera raster")
    info = json.loads((Path(inputs_dir) / "camera_info.json").read_text())
    intr = info["intrinsics"]
    H, W = depth.shape
    K = np.asarray(intr["matrix"], dtype=float)
    K[0] *= W / intr["image_width"]
    K[1] *= H / intr["image_height"]
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(scene["cam_pose"][1]).as_matrix() @ np.diag([1., -1., -1.])
    T[:3, 3] = scene["cam_pose"][0]
    mesh_tool = load_background_tool("background_mesh")
    verts, faces, uvs = mesh_tool.grid_mesh(depth, np.isfinite(depth) & (depth > 0), K, T, cfg.get("mesh_stride", 2))
    if not len(faces):
        raise ValueError("Background depth produced no valid mesh faces")
    editor = load_background_tool("background_layer")
    reference = cfg.get("reference_image")
    ref_rgb = np.array(Image.open(reference).convert("RGB")) if reference else None
    results, reports = [], []
    for i, change in enumerate(prompts):
        target = Path(out) / f"background_{i}"
        target.mkdir(parents=True, exist_ok=True)
        if target.resolve() == source or source.is_relative_to(target.resolve()) or target.resolve().is_relative_to(source):
            raise ValueError("Generated background must be separate from source")
        prompt = ("This is an EMPTY background layer for a robot scene. Change only the surface textures/material "
                  "appearance as follows: " + change + ". Preserve exactly the camera view, perspective, tabletop "
                  "outline, all surface boundaries and room geometry. Keep lighting and brightness consistent. "
                  "Do not add, remove or move furniture. No robot, movable objects, people, text, or transparency.")
        key = hashlib.sha256(rgb_path.read_bytes() + depth_path.read_bytes() + (prompt + model).encode()).hexdigest()
        if reference:
            prompt += (" Image 2 is the failed scene appearance reference: match only its background textures. "
                        "Do not copy its objects or robot into this empty layer.")
            key = hashlib.sha256((key + prompt).encode() + Path(reference).read_bytes()).hexdigest()
        cache = target / "generation.json"
        output = target / "background_rgb.png"
        cached = json.loads(cache.read_text()) if cache.exists() else {}
        if not (cfg.get("use_cache", True) and cached.get("key") == key and output.exists()):
            options = {"api_key": api_key}
            if ref_rgb is not None:
                options["reference_rgb"] = ref_rgb
            changed = editor.inpaint(rgb, np.ones((H, W), bool), prompt, model, **options)
            if changed.shape != rgb.shape or changed.dtype != np.uint8:
                raise ValueError("Background editor returned an invalid RGB image")
            Image.fromarray(changed).save(output)
            cache.write_text(json.dumps({"key": key, "prompt": prompt, "model": model}, indent=2))
        shutil.copyfile(depth_path, target / "background_depth.npy")
        if (source / "mask.png").exists():
            shutil.copyfile(source / "mask.png", target / "mask.png")
        mesh_dir = target / "mesh"
        mesh_dir.mkdir(exist_ok=True)
        shutil.copyfile(output, mesh_dir / "tex_input.png")
        np.savez_compressed(mesh_dir / "parts.npz", names=np.array(["input"]),
                            input_verts=verts.astype(np.float32), input_faces=faces.astype(np.int32),
                            input_uvs=uvs.astype(np.float32))
        variant = deepcopy(scene)
        variant["background_dir"] = str(target.resolve())
        variant["background_mesh_dir"] = str(mesh_dir.resolve())
        results.append(variant)
        reports.append({"background_dir": str(target.resolve()), "texture_description": change,
                        "depth_changed": False, "camera_view": "input only"})
    return results, reports
