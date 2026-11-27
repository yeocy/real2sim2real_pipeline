"""Step 2: turn Step 1 detections into a SAPIEN asset generation plan.

Each detected object gets its own SAM3D mesh. There is no external simulator
asset catalog or digital-cousin ranking in the SAPIEN pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from our_method_test.step1_to_sapien_input import convert


class DigitalCousinMatcher:
    """Compatibility name for the SAPIEN asset-plan stage."""

    def __init__(self, feature_matcher=None, verbose=False):
        self.verbose = bool(verbose)

    def __call__(self, step_1_output_path, gpt_api_key=None, gpt_version="4o",
                 top_k_categories=3, top_k_models=8, top_k_poses=3,
                 n_digital_cousins=3, n_cousins_reselect_cand=3,
                 remove_background=False, gpt_select_cousins=True,
                 n_cousins_link_count_threshold=3, save_dir=None,
                 start_at_name=None, **kwargs):
        step1 = Path(step_1_output_path).expanduser().resolve()
        if not step1.is_file():
            raise FileNotFoundError(step1)
        base = Path(save_dir).expanduser().resolve() if save_dir else step1.parent
        output = base / "step_2_output"
        input_dir = output / "sapien_input"
        spec_path = convert(step1, input_dir, output)
        spec = yaml.safe_load(spec_path.read_text())
        assets = {asset["detection"]: {
            "category": asset["category"], "model": asset["model"],
            "source": "sam3d_from_step_1_mask",
            "mask_path": str(output / "sam3d" / "sam3" / "scene" /
                             f"{asset['detection']}.npy"),
        } for asset in spec["assets"]}
        manifest = {
            "simulator": "SAPIEN",
            "metadata": {"n_objects": len(assets), "asset_source": "sam3d"},
            "step_1_output_path": str(step1),
            "spec_path": str(spec_path),
            "sapien_input_path": str(input_dir),
            "objects": assets,
        }
        result = output / "step_2_output_info.json"
        result.write_text(json.dumps(manifest, indent=2) + "\n")
        if self.verbose:
            print(f"Wrote SAPIEN asset plan: {result}")
        return True, str(result)
