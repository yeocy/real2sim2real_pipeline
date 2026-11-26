"""Translate VLM decisions to jobs. GT labels and rollout directory names are never consulted."""
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re

from PIL import Image


def inferred_factor(label):
    if not isinstance(label, str):
        raise ValueError("추론 축 must be a string")
    semantic = re.sub(r"^F\d+\s*", "", label.strip()).replace(" ", "")
    mapping = {"물체변경": "F1", "물체색상": "F2", "물체자세": "F3",
               "물체위치·자세": "F3", "물체위치/자세": "F3", "배경텍스처": "F5"}
    if semantic not in mapping:
        raise ValueError(f"이번 배치는 물체 변경/색상/위치·자세/배경 텍스처만 지원합니다: {label}")
    return mapping[semantic]


def plan_batch(config, predictions, indices=None):
    path = Path(predictions).resolve()
    rows = json.loads(path.read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError("예측 JSON은 비어 있지 않은 목록이어야 합니다")
    if indices is None:
        indices = list(range(len(rows)))
    if not indices or len(set(indices)) != len(indices) or any(type(i) is not int or not 0 <= i < len(rows) for i in indices):
        raise ValueError("배치 인덱스 범위/중복 오류")
    jobs = []
    for i in indices:
        row = rows[i]
        if not isinstance(row, dict):
            raise ValueError(f"Invalid prediction row {i}")
        labels = row.get("추론 축")
        labels = labels if isinstance(labels, list) else [labels]
        factors = [inferred_factor(label) for label in labels]
        if not factors or len(set(factors)) != len(factors):
            raise ValueError(f"Empty or duplicate inferred axes at row {i}")
        image = row.get("이미지")
        if not isinstance(image, str) or not image:
            raise ValueError(f"이미지 경로 누락: {i}")
        image = (path.parent / image).resolve()
        with Image.open(image) as im:
            im.verify()
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        for rank, (label, factor) in enumerate(zip(labels, factors), 1):
            rank_suffix = f"_rank{rank:02d}" if len(labels) > 1 else ""
            job_id = f"row_{i:04d}{rank_suffix}_{factor}_{digest[:12]}"
            cfg = deepcopy(config)
            cfg.pop("predictions", None)
            cfg.update(factor=factor, reference_image=str(image),
                       output_dir=str(Path(config["output_dir"]).resolve() / job_id),
                       prediction={"row": i, "inferred_label": label, "reference_sha256": digest})
            jobs.append({"id": job_id, "index": i, "factor": factor, "rank": rank,
                         "reference_image": str(image), "config": cfg})
    return {"predictions": str(path), "n_jobs": len(jobs),
            "counts": dict(Counter(j["factor"] for j in jobs)), "jobs": jobs}


def run_batch(config, predictions, runner, api_key=None, indices=None, dry_run=False):
    if config.get("enabled", False) is not True:
        return {"enabled": False, "n_jobs": 0, "results": []}
    plan = plan_batch(config, predictions, indices)
    if dry_run:
        return {"enabled": True, "dry_run": True, **plan}
    output = Path(config["output_dir"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    result = {"enabled": True, "predictions": plan["predictions"], "counts": plan["counts"], "results": []}
    for job in plan["jobs"]:
        try:
            generated = runner(job["config"], api_key=api_key)
            result["results"].append({"id": job["id"], "index": job["index"], "status": "complete", **generated})
        except Exception as exc:
            result["results"].append({"id": job["id"], "index": job["index"], "factor": job["factor"],
                                      "status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        # Atomic progress journal: interrupted jobs do not masquerade as completed jobs.
        target = output / "batch_manifest.json"
        temp = target.with_suffix(".tmp")
        temp.write_text(json.dumps(result, ensure_ascii=False, indent=2))
        temp.replace(target)
    result["complete"] = all(r["status"] == "complete" for r in result["results"])
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    return result
