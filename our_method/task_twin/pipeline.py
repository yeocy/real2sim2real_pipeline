"""task_twin 실행기: parse -> segment -> assets -> background -> gs -> scene -> composite.

    python -m our_method.task_twin.pipeline --config our_method_test/configs/task_twin/robocasa_CoffeeSetupMug.yaml
    python -m our_method.task_twin.pipeline --config ... --stages scene        # 일부 단계만
    python -m our_method.task_twin.pipeline --config ... --force segment       # 끝난 단계도 다시

끝난 단계는 산출물이 있으면 건너뛴다. 앞 단계를 다시 돌렸으면 뒤 단계도 --force 로 다시 돌릴 것.
config (yaml, 경로는 our_method_test 기준 상대경로 가능):
    input_dir: inputs_robocasa/CoffeeSetupMug      # camera_rgb.png, camera_depth.npy, camera_info.json
    out_dir: task_twin/robocasa/CoffeeSetupMug
    instruction: "Pick the mug ..."                # 없으면 camera_info.json 의 task_description
    gpt_version: "6-luna"
    reconstruct_roles: [manipulated, target]       # SAM3D 로 만들 역할. 나머지는 배경
    fixed_roles: [target]                          # 씬에서 고정할 역할 (커피 머신, 빵 같은 목적지)
    sam3d: {gpus: auto, image: null, coacd_roles: [target]}   # coacd_roles: 오목한 충돌체(CoACD)로 만들 역할
    gpt_image: {enabled: true, n_candidates: 3}     # GPT 로 물체를 다시 그려 SAM3D 입력으로 (gpt_image_inputs.py)
    background: {model: gpt-image-1.5, dilation: 9}
    scene: {settle_steps: 300}
    gs: {enabled: true, iters: 2000}              # 배경 3DGS. 끄면 composite 도 건너뛴다
"""
import argparse
import json
import os
import subprocess
import sys

import yaml
from loguru import logger as log

from our_method.task_twin.common import REPO, TEST_DIR, Inputs, RunDir, load_mask

STAGES = ["parse", "segment", "assets", "background", "gs", "scene", "composite"]


def _abs(p):
    return p if p is None or os.path.isabs(p) else os.path.join(TEST_DIR, p)


def _done(stage, run):
    return os.path.exists({
        "parse": run.task_json,
        "segment": run.segment_json,
        "assets": os.path.join(run.pool, "sam3d_assets.json"),
        "background": os.path.join(run.background, "background_depth.npy"),
        "scene": os.path.join(run.scene, "scene.json"),
        "gs": os.path.join(run.background, "gs", "background_gs.ply"),
        "composite": os.path.join(run.scene, "composite", "layers_grid.png"),
    }[stage])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stages", default=",".join(STAGES))
    ap.add_argument("--force", default="", help="쉼표 구분. 산출물이 있어도 다시 돌릴 단계")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    stages = [s for s in args.stages.split(",") if s]
    force = {s for s in args.force.split(",") if s}
    if not cfg.get("gs", {}).get("enabled", True):
        stages = [s for s in stages if s not in ("gs", "composite")]

    inputs = Inputs(_abs(cfg["input_dir"]))
    run = RunDir(_abs(cfg["out_dir"]))
    os.makedirs(run.root, exist_ok=True)
    log.add(run.path("pipeline.log"))
    instruction = cfg.get("instruction") or inputs.info["task_description"]
    roles = cfg.get("reconstruct_roles", ["manipulated", "target"])
    log.info(f"[task_twin] {instruction}\n  inputs {inputs.dir}\n  out {run.root}\n  stages {stages}")

    gpt = None
    if {"parse", "segment"} & set(stages):
        from our_method.models.gpt import GPT
        gpt = GPT(api_key=os.environ["OPENAI_API_KEY"], version=cfg.get("gpt_version", "6-luna"), token_print=True,
                  log_dir_tail="_task_twin")

    def todo(stage):
        if stage not in stages:
            return False
        if _done(stage, run) and stage not in force:
            log.info(f"[task_twin] {stage}: 산출물이 있어 건너뜀 (--force {stage} 로 다시)")
            return False
        log.info(f"[task_twin] ===== {stage} =====")
        return True

    if todo("parse"):
        from our_method.task_twin.task_parse import parse_task
        parse_task(gpt, instruction, inputs.rgb_path, run.task_json)
    task = json.load(open(run.task_json))
    recon = [o for o in task["objects"] if o["role"] in roles]

    if todo("segment"):
        from our_method.task_twin.segment import segment_objects
        segment_objects(gpt, inputs.rgb(), inputs.rgb_path, task["objects"], run,
                        min_score=cfg.get("segment", {}).get("min_score", 0.3))
    H, W = inputs.depth().shape
    masks = {o["key"]: load_mask(run.mask_path(o["key"]), (H, W)) for o in recon}

    if todo("assets"):
        from our_method.task_twin.assets import build_assets
        s = cfg.get("sam3d", {})
        build_assets(recon, masks, inputs, run, title=instruction, gpus=s.get("gpus", "auto"),
                     sam3d_image=_abs(s.get("image")), coacd_roles=s.get("coacd_roles", ["target"]),
                     carve=s.get("carve", True), gpt_image=cfg.get("gpt_image"),
                     orient=s.get("orient", "photo"), orient_window=s.get("orient_window_deg", 15.0),
                     measure_scale=s.get("measure_scale", True))

    if todo("background"):
        from our_method.task_twin.background import build_background
        b = cfg.get("background", {})
        build_background(inputs, masks, [o["name"] for o in recon], task.get("support_surface", "table"),
                         run.background, model=b.get("model", "gpt-image-1.5"), dilation=b.get("dilation", 9))

    if todo("gs"):
        from our_method.task_twin.background import build_gs
        build_gs(run.background, os.path.join(inputs.dir, "camera_info.json"), iters=cfg["gs"].get("iters", 2000))

    if todo("scene"):
        s = cfg.get("scene", {})
        env = dict(os.environ, PYTHONPATH=REPO + os.pathsep + os.environ.get("PYTHONPATH", ""))
        cmd = [sys.executable, "-m", "our_method.task_twin.scene", "--run_dir", run.root, "--input_dir", inputs.dir,
               "--settle_steps", str(s.get("settle_steps", 300)),
               "--fixed", ",".join(o["key"] for o in recon if o["role"] in cfg.get("fixed_roles", ["target"]))]
        ret = subprocess.run(cmd, env=env, cwd=REPO).returncode
        if not _done("scene", run):
            raise RuntimeError(f"[scene] 실패 (exit {ret})")

    if todo("composite"):
        # 전경(시뮬레이터 물체) 레이어 + 배경 GS 렌더를 GS 학습 시점마다 depth 로 합성한다
        from our_method.task_twin.background import composite_gs
        composite_gs(run, inputs)

    log.info(f"[task_twin] 끝: {run.root}")


if __name__ == "__main__":
    main()
