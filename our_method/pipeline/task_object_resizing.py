"""Scale generated SAPIEN task assets using their mesh dimensions."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import trimesh


def _asset_extent(obj_info: dict, reports: list[dict]) -> np.ndarray:
    """Read dimensions from the generated asset or its SAM3D report."""
    geometry = obj_info.get("geometry") or {}
    for candidate in (geometry.get("visual"), obj_info.get("visual_mesh"),
                      obj_info.get("mesh_path")):
        if candidate and Path(candidate).is_file():
            extent = np.asarray(trimesh.load(candidate, force="mesh").extents, dtype=float)
            scale = np.asarray(geometry.get("scale", [1, 1, 1]), dtype=float)
            return extent * scale
    model = obj_info.get("model")
    matches = [row for row in reports if row.get("model") == model]
    if len(matches) == 1:
        row = matches[0]
        extent = row.get("extent_mesh_stage") or row.get("extent")
        if extent is not None:
            return np.asarray(extent, dtype=float)
    raise FileNotFoundError(f"No generated SAPIEN mesh dimensions for model {model!r}")


def _load_asset_reports(base: Path, explicit: str | Path | None) -> list[dict]:
    paths = [Path(explicit)] if explicit else list(base.rglob("sam3d_assets.json"))
    reports = []
    for path in paths:
        if path.is_file():
            reports.extend(json.loads(path.read_text()))
    return reports


class TaskObjectResizing:
    def __init__(self, verbose=False):
        self.verbose = verbose

    def __call__(self, task_feature_matching_path, gpt_api_key=None,
                 gpt_version="4o", save_dir=None, resizing=True,
                 asset_report_path=None):
        source = Path(task_feature_matching_path).expanduser().resolve()
        base = Path(save_dir).expanduser().resolve() if save_dir else source.parent.parent
        output = base / "task_object_resizing"
        output.mkdir(parents=True, exist_ok=True)
        task_paths = json.loads(source.read_text())
        if not task_paths:
            raise ValueError("No task object files to resize")
        reports = _load_asset_reports(base, asset_report_path) if resizing else []
        if resizing:
            from our_method.models.gpt import GPT
            gpt = GPT(api_key=gpt_api_key, version=gpt_version,
                      log_dir_tail="_TaskObjResizing")
        results = []
        for task_path in task_paths:
            task_path = Path(task_path).expanduser().resolve()
            task_info = json.loads(task_path.read_text())
            sizes = {}
            if resizing:
                for name, info in task_info["objects"].items():
                    extent = _asset_extent(info, reports)
                    if not np.all(np.isfinite(extent)) or np.any(extent <= 0):
                        raise ValueError(f"Invalid generated mesh extent for {name}: {extent}")
                    sizes[name] = extent.tolist()
                prompt = gpt.payload_task_object_resizing(
                    object_size_info=sizes, goal_task=task_info["task"])
                reply = gpt(prompt, verbose=self.verbose)
                if reply is None:
                    return False, None
                target_sizes = self.parse_string(reply)
            result = copy.deepcopy(task_info)
            for name, info in result["objects"].items():
                if resizing:
                    if name not in target_sizes or target_sizes[name] <= 0:
                        raise ValueError(f"Missing positive target size for {name}")
                    scale = target_sizes[name] / max(sizes[name])
                else:
                    scale = 1.0
                info["scale"] = [float(scale)] * 3
            suffix = task_path.stem.removeprefix("step_5_output_info_")
            result_path = output / f"target_object_resizing_output_info_{suffix}.json"
            result_path.write_text(json.dumps(result, indent=4))
            results.append(str(result_path))
        (output / "task_obj_output_info.json").write_text(json.dumps(results, indent=4))
        return True, results[-1]

    @staticmethod
    def parse_string(input_str):
        result = {}
        for line in input_str.strip().splitlines():
            if "(" not in line or ")" not in line:
                continue
            name, tail = line.split("(", 1)
            try:
                result[name.strip()] = float(tail.split(")", 1)[0].strip())
            except ValueError:
                continue
        return result


def write_json_like(data, file, indent=0):
    json.dump(data, file, indent=4)


def json_safe_repr(value):
    return json.dumps(value)
