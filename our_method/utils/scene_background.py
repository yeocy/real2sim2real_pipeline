"""Load an augmentation's explicit background mesh using the existing viewer implementation."""
from pathlib import Path


def load_scene_background(scene_info):
    mesh = scene_info.get("background_mesh_dir")
    if not mesh:
        return
    if not (Path(mesh) / "parts.npz").is_file():
        raise FileNotFoundError(mesh)
    import omnigibson as og
    from our_method_test.view_twin_bg import add_background, hide_floor_visual
    add_background(og.sim.stage, mesh)
    hide_floor_visual(og.sim.stage)
