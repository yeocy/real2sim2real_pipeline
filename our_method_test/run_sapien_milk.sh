#!/usr/bin/env bash
set -euo pipefail

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
task="07_pick_up_the_milk_and_place_it_in_the_basket"
python_bin="${SAPIEN_PYTHON:-/home/yeocy/Downloads/myanaconda/envs/airlab_sapien/bin/python}"
export PYTHONUNBUFFERED=1

exec "$python_bin" "$here/run_full_sapien.py" \
  --input "$here/inputs_libero_twin_scene/$task" \
  --output "$here/libero_twin_scene/$task" --run-task "$@"
