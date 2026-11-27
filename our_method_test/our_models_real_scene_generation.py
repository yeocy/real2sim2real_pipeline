"""Generate a SAPIEN scene from a LIBERO RGB-D folder or a single RGB image."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from our_method.pipeline.acdc import ACDC


DEFAULT_INPUT = HERE / "inputs_libero_twin_scene" / "07_pick_up_the_milk_and_place_it_in_the_basket"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--step1-output", type=Path, default=None,
                        help="Reuse a saved Step 1 JSON instead of extracting the RGB image")
    parser.add_argument("--gpt-api-key", default=None,
                        help="Required only for a new single RGB image")
    parser.add_argument("--gpt-version", default=None)
    args = parser.parse_args(argv)
    source = args.input.expanduser().resolve()
    result = ACDC().run(
        input_path=str(source),
        save_dir=str(args.output.expanduser().resolve()) if args.output else None,
        run_step_1=source.is_file() and args.step1_output is None,
        run_step_3=True,
        step_1_output_path=str(args.step1_output.expanduser().resolve())
        if args.step1_output else None,
        gpt_api_key=args.gpt_api_key,
        gpt_version=args.gpt_version,
    )
    report = Path(result)
    if not report.is_file() or json.loads(report.read_text()).get("simulator") != "SAPIEN":
        raise RuntimeError(f"SAPIEN pipeline report was not produced: {report}")
    print(report)
    return report


if __name__ == "__main__":
    main()
