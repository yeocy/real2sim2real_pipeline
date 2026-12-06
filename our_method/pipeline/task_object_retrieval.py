"""Resolve task objects to generated meshes for the SAPIEN task scene."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import re

import trimesh

from our_method.pipeline.task_scene_generation import _source_scene_path


class TaskObjectRetrieval:
    """Compatibility name for generated-asset lookup in task scenes."""

    def __init__(self, feature_matcher=None, verbose=False):
        self.verbose = bool(verbose)

    def __call__(self, step_1_output_path=None, step_2_output_path=None,
                 step_3_output_path=None, task_spatial_reasoning_output_path=None,
                 gpt_api_key=None, gpt_version="4o", top_k_categories=3,
                 top_k_models=5, n_digital_cousins=3,
                 n_cousins_reselect_cand=3, remove_background=False,
                 gpt_select_cousins=True, n_cousins_link_count_threshold=3,
                 save_dir=None, start_at_name=None, find_front_view=True,
                 asset_dir=None, **kwargs):
        if task_spatial_reasoning_output_path is None:
            raise ValueError("Task spatial reasoning output is required")
        source = Path(task_spatial_reasoning_output_path).expanduser().resolve()
        paths = json.loads(source.read_text())
        if not isinstance(paths, list) or not paths:
            raise ValueError("Task spatial reasoning must provide a nonempty JSON path list")
        scene_path = _source_scene_path(step_3_output_path)
        scene = json.loads(scene_path.read_text())
        detected_labels = {}
        if step_1_output_path is not None:
            step1 = json.loads(Path(step_1_output_path).expanduser().read_text())
            detected = json.loads(Path(step1["detected_categories"]).read_text())
            detected_labels = dict(zip(detected.get("names", []),
                                       detected.get("phrases_recaptioned", detected.get("names", []))))
        from our_method_test import sapien_layout
        scene_output = sapien_layout.locate(scene_path)[0]
        generated_dir = Path(asset_dir).expanduser().resolve() if asset_dir else None
        base = Path(save_dir).expanduser().resolve() if save_dir else source.parent.parent
        output = base / "task_object_retrieval"
        output.mkdir(parents=True, exist_ok=True)
        results = []
        fallback_dir = output / "generated_task_meshes"
        for index, task_file in enumerate(paths):
            task_file = Path(task_file).expanduser().resolve()
            task = json.loads(task_file.read_text())
            objects = deepcopy(task["objects"])
            for info in objects.values():
                parent = info.get("parent_object")
                if not parent or parent in {"floor", "ground"} or parent in objects or parent in scene["objects"]:
                    continue
                normalized = str(parent).lower().replace("_", " ").strip()
                matches = [scene_name for scene_name in scene["objects"]
                           if scene_name.lower().replace("_", " ").startswith(normalized)]
                if not matches:
                    matches = [scene_name for scene_name in scene["objects"]
                               if str(detected_labels.get(scene_name, "")).lower().replace("_", " ") == normalized]
                if len(matches) == 1:
                    info["parent_object"] = matches[0]
            for name, info in objects.items():
                geometry = info.get("geometry") or {}
                candidates = [geometry.get("visual"), info.get("visual_mesh"),
                              info.get("mesh_path"), info.get("asset_path")]
                model = info.get("model")
                if model:
                    candidates += [scene_output / "sam3d_pool" / "_build" / f"{model}.npz",
                                   scene_output / "step_3_output" / "scene_0" / "meshes" / f"{model}.obj",
                                   scene_output / "sapien" / "meshes" / f"{model}.obj"]
                    if generated_dir:
                        candidates += [generated_dir / f"{model}{suffix}"
                                       for suffix in (".obj", ".glb", ".npz")]
                if not any(candidate and Path(candidate).expanduser().is_file()
                           for candidate in candidates):
                    # Reuse a uniquely matched scene asset. Otherwise create
                    # a local procedural mesh for the newly requested object.
                    normalized = name.lower().replace("_", "")
                    category = str(info.get("category", "")).lower().replace("_", "")
                    matches = [(scene_name, item) for scene_name, item in scene["objects"].items()
                               if (scene_name.lower().replace("_", "") == normalized or
                                   (category and scene_name.lower().replace("_", "").startswith(category)) or
                                   str(item.get("category", "")).lower().replace("_", "") == normalized)]
                    if len(matches) == 1:
                        _scene_name, matched = matches[0]
                        info["model"] = matched.get("model") or matched["geometry"].get("model")
                        info["category"] = matched.get("category")
                        info["geometry"] = deepcopy(matched["geometry"])
                    else:
                        category_name = str(info.get("category") or name).lower()
                        dimensions = ([0.32, 0.24, 0.16] if "basket" in category_name else
                                      [0.08, 0.08, 0.25] if "bottle" in category_name else
                                      [0.08, 0.08, 0.12] if "cup" in category_name else
                                      [0.40, 0.35, 0.60] if "cabinet" in category_name else
                                      [0.15, 0.15, 0.15])
                        safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", name)
                        fallback_dir.mkdir(parents=True, exist_ok=True)
                        mesh_path = fallback_dir / f"{safe_name}.obj"
                        if not mesh_path.is_file():
                            mesh = (trimesh.creation.cylinder(radius=dimensions[0] / 2,
                                                              height=dimensions[2], sections=32)
                                    if any(token in category_name for token in ("bottle", "cup", "can"))
                                    else trimesh.creation.box(extents=dimensions))
                            mesh.export(mesh_path)
                        info["model"] = safe_name
                        info["geometry"] = {"kind": "generated_mesh", "visual": str(mesh_path),
                                            "scale": [1, 1, 1]}
                        info["asset_source"] = "procedural_task_fallback"
                info.setdefault("category", name.rsplit("_", 1)[0])
            result = {"task": task.get("task", scene.get("task_description")),
                      "objects": objects}
            path = output / f"step_5_output_info_{index}.json"
            path.write_text(json.dumps(result, indent=2) + "\n")
            results.append(str(path))
        index_path = output / "task_obj_output_info.json"
        index_path.write_text(json.dumps(results, indent=2) + "\n")
        if self.verbose:
            print(f"Resolved {len(results)} SAPIEN task scenario(s): {index_path}")
        return True, str(index_path)
