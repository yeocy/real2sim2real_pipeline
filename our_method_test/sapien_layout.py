"""Step 3 결과의 폴더 구성. 기존(airlab_twin) 출력 형식과 같은 자리에 쓴다.

    <root>/                              태스크 결과 폴더 (save_dir)
      inputs/ step_1_output/ step_1_5_output/ step_2_output/
      sam3d/ sam3d_pool/ background/
      scene_render/twin.png              물체만 그린 입력 시점 렌더
      scene_bg/layers/ scene_bg/composite/
      compare_clean.png
      step_3_output/step_3_output_info.json
      step_3_output/scene_0/scene_0_info.json, task_info.json, scene_0_visualization.png,
                            meshes/, background_meshes/, sapien_input/, pipeline_report.json
"""

from __future__ import annotations

from pathlib import Path

SCENE_INFO_NAME = "scene_0_info.json"


def scene_dir(root: Path) -> Path:
    return Path(root) / "step_3_output" / "scene_0"


def scene_info_path(root: Path) -> Path:
    return scene_dir(root) / SCENE_INFO_NAME


def sapien_input_dir(root: Path) -> Path:
    return scene_dir(root) / "sapien_input"


def layers_dir(root: Path) -> Path:
    return Path(root) / "scene_bg" / "layers"


def composite_dir(root: Path) -> Path:
    return Path(root) / "scene_bg" / "composite"


def render_dir(root: Path) -> Path:
    return Path(root) / "scene_render"


def locate(info_path: Path) -> tuple[Path, Path]:
    """저장된 씬 정보 파일에서 (root, 메시가 있는 씬 폴더)를 찾는다.

    Step 3 씬은 <root>/step_3_output/scene_0/scene_0_info.json, Step 7 태스크 씬은 <root>/sapien/scene_info.json 이다.
    """
    info_path = Path(info_path).resolve()
    if info_path.name == SCENE_INFO_NAME:
        return info_path.parents[2], info_path.parent
    return info_path.parent.parent, info_path.parent
