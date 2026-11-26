"""Standalone augmentation; never reruns extraction, matching or scene generation."""
import argparse
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


def resolve_config(config, base_dir):
    """Compact scene directory input; retain the detailed legacy config as optional overrides."""
    cfg = deepcopy(config)
    base_dir = Path(base_dir)
    for key in ("source_scene", "scene", "step_1", "inputs_dir", "source_pool", "output_dir", "predictions", "reference_image"):
        if cfg.get(key):
            cfg[key] = str((base_dir / cfg[key]).resolve())
    if cfg.get("source_scene"):
        root = Path(cfg["source_scene"])
        defaults = {"scene": root / "step_3_output/scene_0/scene_0_info.json",
                    "step_1": root / "step_1_output/step_1_output_info.json",
                    "inputs_dir": root / "inputs", "source_pool": root / "sam3d_pool"}
        for key, value in defaults.items():
            cfg.setdefault(key, str(value))
        if not cfg.get("instruction") and cfg.get("enabled", False):
            info = json.loads((Path(cfg["inputs_dir"]) / "camera_info.json").read_text())
            instruction = info.get("task_description")
            if not instruction:
                metadata = json.loads((root / "LIBERO.json").read_text())
                instruction = metadata.get("task", {}).get("name", "").replace("_", " ")
            if not instruction:
                raise ValueError("원본 씬에서 태스크 문장을 찾을 수 없습니다. instruction을 지정하세요")
            cfg["instruction"] = instruction
        background = cfg.setdefault("background", {})
        if not background.get("source_dir"):
            background["source_dir"] = str(root / "background")
    for section, keys in ((cfg.get("pose", {}).get("depth", {}), ("prediction", "gt_depth", "support_mask")),
                          (cfg.get("background", {}), ("source_dir",))):
        for key in keys:
            if section.get(key):
                section[key] = str((base_dir / section[key]).resolve())
    # Same-view is the established contract for this workflow. User overrides are retained.
    cfg.setdefault("pose", {}).setdefault("depth", {}).setdefault("same_view", True)
    return cfg


def main():
    parser = argparse.ArgumentParser(description="기존 씬 F1/F2/F3/F5 augmentation")
    parser.add_argument("--config", help="간단한 YAML 또는 기존 상세 YAML")
    parser.add_argument("--scene", help="기존 PRISM 씬 폴더. 설정 파일 없이 실행할 때 사용")
    parser.add_argument("--output", help="출력 폴더")
    parser.add_argument("--predictions", help="추론 JSON. 생략하면 config augmentation.predictions 사용")
    parser.add_argument("--indices", nargs="+", type=int, help="실행할 JSON 행 인덱스 (0부터)")
    parser.add_argument("--dry-run", action="store_true", help="배치 작업 계획만 출력, API/SAM3/Depth/SAM3D 실행 없음")
    parser.add_argument("--plan-out", help="dry-run 계획 JSON 저장 경로")
    args = parser.parse_args()
    if args.plan_out and not args.dry_run:
        parser.error("--plan-out requires --dry-run")
    if args.config:
        path = Path(args.config).resolve()
        cfg = yaml.safe_load(path.read_text())["augmentation"]
        base_dir = path.parent
    else:
        if not args.scene or not args.predictions or not args.output:
            parser.error("--config 또는 --scene / --predictions / --output 세 항목을 지정하세요")
        cfg, base_dir = {"enabled": True}, Path.cwd()
    if args.scene:
        cfg["source_scene"] = str(Path(args.scene).resolve())
    if args.output:
        cfg["output_dir"] = str(Path(args.output).resolve())
    cfg = resolve_config(cfg, base_dir)
    # OFF must also work without importing our_method's simulator dependencies.
    import sys
    sys.path.insert(0, str(REPO))
    spec = importlib.util.spec_from_file_location("scene_augmentation", REPO / "our_method/pipeline/augmentation.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    predictions = str(Path(args.predictions).resolve()) if args.predictions else cfg.get("predictions")
    if predictions and cfg.get('single_scene') and not args.dry_run:
        import subprocess
        if not args.config or args.scene or args.output or args.predictions:
            parser.error('단일 씬 전달용 배치는 config에 source_scene/predictions/output_dir를 지정하세요')
        cmd=[sys.executable,str(REPO/'our_method_test/apply_failed_augmentations.py'),'--config',str(path)]
        if args.indices:cmd += ['--indices',*[str(i) for i in args.indices]]
        raise SystemExit(subprocess.call(cmd))
    if predictions:
        spec = importlib.util.spec_from_file_location("scene_augmentation_batch", REPO / "our_method/pipeline/augmentation_batch.py")
        batch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(batch)
        result = batch.run_batch(cfg, predictions, module.run_augmentation, api_key=os.getenv("OPENAI_API_KEY"),
                                 indices=args.indices, dry_run=args.dry_run)
    else:
        if args.dry_run or args.indices or args.plan_out:
            parser.error("--dry-run / --indices / --plan-out는 predictions JSON과 함께 사용하세요")
        result = module.run_augmentation(cfg, api_key=os.getenv("OPENAI_API_KEY"))
    if args.plan_out:
        target = Path(args.plan_out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print(json.dumps({k: v for k, v in result.items() if k != "jobs"}, indent=2, ensure_ascii=False))
        print(f"Plan: {target.resolve()}")
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    if result.get("complete") is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
