#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
base_python="${BGSPLAT_PYTHON:-/home/yeocy/Downloads/myanaconda/envs/bgsplat/bin/python}"
venv_dir="${SAPIEN_ENV_DIR:-/home/yeocy/Downloads/myanaconda/envs/airlab_sapien}"

if [[ $# -ne 0 ]]; then
  printf 'Usage: SAPIEN_ENV_DIR=/path/to/venv BGSPLAT_PYTHON=/path/to/python %s\n' "$0" >&2
  exit 2
fi
if [[ ! -x "$base_python" ]]; then
  printf 'Base bgsplat Python does not exist: %s\n' "$base_python" >&2
  exit 1
fi
if [[ ! -x "$venv_dir/bin/python" ]]; then
  "$base_python" -m venv --system-site-packages "$venv_dir"
fi
python_bin="$venv_dir/bin/python"
"$python_bin" -m pip install \
  'sapien==3.0.0b1' 'trimesh==4.10.1' 'open3d==0.19.0' \
  'fast-simplification==0.2.0' 'xatlas==0.0.11'
"$python_bin" "$repo_dir/sapien_porting/sync_local_ml_deps.py"
"$python_bin" -c 'import sapien, gsplat, trimesh, open3d; print("SAPIEN environment ready:", sapien.__version__)'
