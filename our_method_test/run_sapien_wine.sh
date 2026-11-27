#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${SAPIEN_PYTHON:-/home/yeocy/Downloads/myanaconda/envs/airlab_sapien/bin/python}"
input="${SAPIEN_WINE_INPUT:-/home/yeocy/robotics/LLMforMani/Simulation/airlab_twin/our_method_test/inputs_libero_twin_scene/02_put_the_wine_bottle_on_top_of_the_cabinet}"
export PYTHONUNBUFFERED=1
exec "$python_bin" "$here/run_full_sapien.py" \
  --input "$input" \
  --output "$here/libero_twin_scene/02_put_the_wine_bottle_on_top_of_the_cabinet" \
  --run-task "$@"
