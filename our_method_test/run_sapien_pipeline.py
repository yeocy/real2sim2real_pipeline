"""Run LIBERO RGB-D input through asset, background, and SAPIEN scene stages."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import yaml
import numpy as np
from PIL import Image

import sapien_layout


HERE = Path(__file__).resolve().parent


def run(script: str, *args: object) -> None:
    command = [sys.executable, str(HERE / script), *(str(x) for x in args)]
    print("[pipeline]", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def need(path: Path) -> None:
    if not path.exists() or (path.is_file() and path.stat().st_size == 0):
        raise RuntimeError(f"Missing output: {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--inpaint-model", default="lama")
    ap.add_argument("--gs-iters", type=int, default=2000)
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    input_dir, out = args.input.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    stages = []

    spec = out / "sam3d" / "spec.yaml"
    if args.rebuild or not spec.exists():
        run("bootstrap_input.py", "--input", input_dir, "--output", out)
        stages.append("input_masks")
    need(spec)
    config = yaml.safe_load(spec.read_text())
    pool = out / "sam3d_pool"
    asset_report = pool / "sam3d_assets.json"
    models = [asset["model"] for asset in config["assets"]]
    reported_models = {entry["model"] for entry in json.loads(asset_report.read_text())} if asset_report.exists() else set()
    assets_ready = all(model in reported_models and
                       (pool / "_build" / f"{model}.npz").exists() for model in models)
    if args.rebuild or not assets_ready:
        run("sam3d_asset_builder.py", "--spec", spec,
            "--stages", "sam3d,mesh,align,render,overview")
        stages.append("sam3d_assets")
    need(asset_report)
    for model in models:
        need(pool / "_build" / f"{model}.npz")

    bg = out / "background"
    if args.rebuild or not (bg / "background_depth.npy").exists() or not (bg / "background_rgb.png").exists():
        run("background_layer.py", "--save_dir", out, "--input_dir", input_dir,
            "--model", args.inpaint_model)
        stages.append("background_layer")
    need(bg / "background_depth.npy")
    need(bg / "background_rgb.png")

    gs = bg / "gs"
    if args.rebuild or not (gs / "background_gs.ply").exists() or not (gs / "views.json").exists():
        run("background_gs.py", "--bg_dir", bg,
            "--camera_info", input_dir / "camera_info.json",
            "--model", args.inpaint_model, "--iters", args.gs_iters)
        stages.append("background_gs")
    need(gs / "background_gs.ply")
    need(gs / "views.json")

    scene_dir = sapien_layout.scene_dir(out)
    scene_json = sapien_layout.scene_info_path(out)
    layers_dir, composite_dir = sapien_layout.layers_dir(out), sapien_layout.composite_dir(out)
    run("sapien_scene.py", "--input", input_dir, "--output", out, "--no-render")
    need(scene_json)
    run("background_mesh.py", "--gs_dir", gs,
        "--scene_info", scene_json)
    stages.append("background_mesh")
    need(gs / "mesh" / "parts.npz")

    run("sapien_scene.py", "--input", input_dir, "--output", out,
        "--layers-views", gs / "views.json", "--resolve-collision")
    stages.append("sapien_scene_and_layers")
    need(scene_dir / "scene_0_visualization.png")
    need(sapien_layout.render_dir(out) / "twin.png")
    scene_info = json.loads(scene_json.read_text())
    missing_meshes = [name for name, object_info in scene_info["objects"].items()
                      if object_info["geometry"]["kind"] != "sam3d_mesh"]
    if missing_meshes:
        raise RuntimeError(f"SAPIEN scene contains placeholder assets: {missing_meshes}")
    if scene_info["background_mesh_parts"] < 1:
        raise RuntimeError("SAPIEN scene has no background mesh")
    if not scene_info["collision_resolved"]:
        raise RuntimeError("Step 3 collision resolution was not run")
    views = json.loads((gs / "views.json").read_text())["views"]
    for view in views:
        need(layers_dir / f"{view['name']}.npz")

    run("composite_layers.py", "--gs_dir", gs,
        "--layers_dir", layers_dir, "--out", composite_dir, "--bg_mask", bg / "mask.png",
        "--reference", input_dir / "camera_rgb.png", "--scene_info", scene_json)
    stages.append("composite")
    need(composite_dir / "composite_input.png")

    run("load_sapien_scene.py", "--scene_info_path", scene_json)
    reloaded = scene_dir / "scene_reloaded.png"
    need(reloaded)
    original_pixels = np.asarray(Image.open(scene_dir / "scene_0_visualization.png").convert("RGB"), dtype=np.float32)
    reloaded_pixels = np.asarray(Image.open(reloaded).convert("RGB"), dtype=np.float32)
    if original_pixels.shape != reloaded_pixels.shape:
        raise RuntimeError("Reloaded SAPIEN scene has a different image resolution")
    reload_mae = float(np.abs(original_pixels - reloaded_pixels).mean())
    if reload_mae > 0.5:
        raise RuntimeError(f"Reloaded SAPIEN scene differs from generated scene: MAE={reload_mae}")
    stages.append("scene_reload")

    # 비교 이미지 (기존 형식): 입력 / 물체 렌더 / 겹침 / GS 배경 합성
    compare = out / "compare_clean.png"
    reference = out / "inputs" / "camera_rgb.png"
    if not reference.is_file():
        reference = input_dir / "camera_rgb.png"
    panels = [np.asarray(Image.open(path).convert("RGB").resize((600, 600)), dtype=np.float32)
              for path in (reference, sapien_layout.render_dir(out) / "twin.png",
                           composite_dir / "composite_input.png")]
    Image.fromarray(np.hstack([panels[0], panels[1], (panels[0] + panels[1]) / 2, panels[2]])
                    .round().astype(np.uint8)).save(compare)

    report = {"simulator": "SAPIEN", "input": str(input_dir), "output": str(out),
              "python": sys.executable, "models": models,
              "objects": list(scene_info["objects"]),
              "background_mesh_parts": scene_info["background_mesh_parts"],
              "collision_resolved": scene_info["collision_resolved"],
              "scene_reload_mae": reload_mae,
              "views": [v["name"] for v in views], "stages_run": stages,
              "seconds": round(time.time() - started, 2),
              "artifacts": {"scene": str(scene_json),
                            "render": str(sapien_layout.render_dir(out) / "twin.png"),
                            "composite": str(composite_dir / "composite_input.png"),
                            "compare": str(compare),
                            "background_gs": str(gs / "background_gs.ply"),
                            "background_mesh": str(gs / "mesh" / "parts.npz")}}
    (scene_dir / "pipeline_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
