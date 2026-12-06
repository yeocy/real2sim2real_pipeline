"""Run RGB-D extraction, generated assets, and SAPIEN task stages from one input folder."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-task", action="store_true")
    parser.add_argument("--no-depth-fill", action="store_true", help="Use the sensor depth as is (keep holes)")
    parser.add_argument("--gpt-version", default=os.environ.get("GPT_VERSION", "4o"))
    args = parser.parse_args(argv)
    source, output = args.input.resolve(), args.output.resolve()
    required = ("camera_info.json", "camera_depth.npy", "camera_rgb.png")
    missing = [name for name in required if not (source / name).is_file()]
    if missing:
        raise FileNotFoundError(f"RGB-D input is missing {missing}")
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is required for input-only Step 1 extraction")
    output.mkdir(parents=True, exist_ok=True)
    inputs = output / "inputs"
    inputs.mkdir(exist_ok=True)
    for name in required:
        # 채운 깊이로 갈아끼운 뒤에는 (camera_depth_raw.npy 가 있으면) 원본 깊이를 다시 덮어쓰지 않는다
        if name == "camera_depth.npy" and (inputs / "camera_depth_raw.npy").is_file():
            continue
        shutil.copy2(source / name, inputs / name)
    # 로봇 마스크 계산에 쓰는 관절값 (있을 때만)
    if (source / "robot_pose.json").is_file():
        shutil.copy2(source / "robot_pose.json", inputs / "robot_pose.json")
    # 렌즈 왜곡을 먼저 편다 (왜곡 계수가 있는 실측 입력만). 이후 단계는 전부 편 사진과 깊이를 쓴다.
    from undistort_input import undistort_inputs
    undistorted = undistort_inputs(inputs)
    if undistorted["applied"]:
        print(f"[SAPIEN] undistort: max shift {undistorted['max_shift_px']:.1f}px, mean {undistorted['mean_shift_px']:.1f}px", flush=True)
    camera_info = json.loads((inputs / "camera_info.json").read_text())
    # 실측 깊이의 빈 곳을 OMNI-DC 로 채워 갈아끼운다. 이후 단계(물체 크기 측정, 배경)는 전부 채운 깊이를 쓴다.
    if not args.no_depth_fill:
        from depth_fill import fill_depth
        fill = fill_depth(inputs)
        print(f"[SAPIEN] depth fill: {fill.get('method')} (holes {fill.get('hole_fraction', 0) * 100:.1f}%)", flush=True)
    goal = camera_info.get("task_description") or source.name.replace("_", " ")
    step1 = output / "step_1_output" / "step_1_output_info.json"
    if not step1.is_file():
        from our_method.models.feature_matcher import FeatureMatcher
        from our_method.pipeline.extraction import RealWorldExtractor
        matcher = FeatureMatcher()
        success, path = RealWorldExtractor(matcher, verbose=True)(
            input_path=str(inputs / "camera_rgb.png"),
            input_depth_path=str(inputs / "camera_depth.npy"),
            camera_info=camera_info, gpt_api_key=key,
            gpt_version=args.gpt_version, save_dir=str(output),
            filter_backsplash=False, infer_mounting_type=False,
            infer_aligned_wall=False)
        if not success:
            raise RuntimeError("Step 1 extraction failed")
        step1 = Path(path)
        del matcher
    print(f"[SAPIEN] Step 1: {step1}", flush=True)

    from our_method.pipeline.matching import DigitalCousinMatcher
    step2_ok, step2 = DigitalCousinMatcher(verbose=True)(
        step_1_output_path=step1, save_dir=output)
    if not step2_ok:
        raise RuntimeError("Step 2 asset planning failed")
    print(f"[SAPIEN] Step 2: {step2}", flush=True)

    step3_index = output / "step_3_output" / "step_3_output_info.json"
    step3_report = output / "step_3_output" / "scene_0" / "pipeline_report.json"
    if step3_index.is_file() and step3_report.is_file():
        step3 = step3_index
    else:
        from our_method.pipeline.real_scene_generation import RealSceneGenerator
        step3_ok, step3 = RealSceneGenerator(verbose=True)(
            step_1_output_path=step1, step_2_output_path=step2,
            save_dir=output, sampling_method="ordered")
        if not step3_ok:
            raise RuntimeError("Step 3 SAPIEN scene generation failed")
    print(f"[SAPIEN] Step 3: {step3}", flush=True)
    report = {"simulator": "SAPIEN", "input": str(source), "output": str(output),
              "goal": goal, "steps": {"1": str(step1), "2": str(step2), "3": str(step3)}}

    if args.run_task:
        from our_method.pipeline.task_object_extraction_and_spatial_reasoning import (
            TaskObjectExtractionAndSpatialReasoning)
        from our_method.pipeline.task_object_retrieval import TaskObjectRetrieval
        from our_method.pipeline.task_object_resizing import TaskObjectResizing
        from our_method.pipeline.task_scene_generation import TaskSceneGenerator
        ok, spatial = TaskObjectExtractionAndSpatialReasoning(verbose=True)(
            step_1_output_path=str(step1), step_2_output_path=str(step2),
            step_3_output_path=str(step3), gpt_api_key=key,
            gpt_version=args.gpt_version, goal_task=goal, save_dir=str(output))
        if not ok:
            raise RuntimeError("Step 4+5 task extraction and reasoning failed")
        report["steps"]["4+5"] = str(spatial)
        spatial_index = output / "task_object_extraction_and_spatial_reasoning" / "task_obj_output_info.json"
        ok, retrieved = TaskObjectRetrieval(verbose=True)(
            step_1_output_path=str(step1), step_2_output_path=str(step2),
            step_3_output_path=str(step3),
            task_spatial_reasoning_output_path=str(spatial_index), save_dir=str(output))
        if not ok:
            raise RuntimeError("Step 6 generated asset retrieval failed")
        report["steps"]["6"] = str(retrieved)
        ok, resized = TaskObjectResizing(verbose=True)(
            task_feature_matching_path=str(retrieved), save_dir=str(output),
            resizing=False)
        if not ok:
            raise RuntimeError("Task object sizing failed")
        report["steps"]["resize"] = str(resized)
        ok, task_scene = TaskSceneGenerator(verbose=True)(
            step_1_output_path=str(step1), step_2_output_path=str(step2),
            step_3_output_path=str(step3),
            task_feature_matching_path=str(resized), save_dir=str(output))
        if not ok:
            raise RuntimeError("Step 7 SAPIEN task scene generation failed")
        report["steps"]["7"] = str(task_scene)
    report_path = output / "sapien_full_pipeline_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(report_path, flush=True)
    return report_path


if __name__ == "__main__":
    main()
