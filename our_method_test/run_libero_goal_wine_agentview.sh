#!/usr/bin/env bash
# LIBERO-goal task 02: original agentview input, reconstructed objects only (no robot).
# Run from any directory; completed stages are reused.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$HERE")
ACDC=/home/yeocy/Downloads/myanaconda/envs/acdc/bin/python
BGS=/home/yeocy/Downloads/myanaconda/envs/bgsplat/bin/python
EXECUTE=/home/yeocy/robotics/LLMforMani/Simulation/real2sim2real_pipeline/execute
eval "$(grep -m1 '^export OPENAI_API_KEY=' "$EXECUTE")"
export CUDA_HOME=/usr/local/cuda-11.8 PATH=/usr/local/cuda-11.8/bin:$PATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "$HERE"
mkdir -p libero_twin_scene/logs

for t in 2; do
    NN=$(printf "%02d" "$t")
    IN="$HERE/inputs_libero_twin_scene/02_put_the_wine_bottle_on_top_of_the_cabinet"
    OUT="$HERE/libero_twin_scene/$(basename "$IN")"
    LOG="$HERE/libero_twin_scene/logs/full_$NN.log"
    BGLOG="$HERE/libero_twin_scene/logs/bg_$NN.log"
    echo "[full] ===== task $NN: $(basename "$IN") =====" | tee "$LOG"

    # 1. twin 씬 (로봇 없음)
    if [ -f "$OUT/step_3_output/scene_0/task_info.json" ] && \
       "$ACDC" -c 'import sys; from match_scene_texture_colors import color_match_ready, scene_previews_ready; sys.exit(0 if color_match_ready(sys.argv[1], sys.argv[2]) and scene_previews_ready(sys.argv[1]) else 1)' \
           "$OUT" configs/libero_goal_wine_agentview.yaml; then
        echo "[full] $NN 1/5 twin 씬: 있음 -> 건너뜀" | tee -a "$LOG"
    else
        echo "[full] $NN 1/5 twin 씬 생성" | tee -a "$LOG"
        "$HERE/run_libero_goal_wine_agentview_batch.sh" "$t" >> "$LOG" 2>&1
        [ -f "$OUT/step_3_output/scene_0/task_info.json" ] \
            || { echo "[full] $NN FAILED: twin 씬 (logs/$NN.log)" | tee -a "$LOG"; continue; }
    fi
    # 2. 배경 사진
    if [ -f "$OUT/background/background_rgb.png" ]; then
        echo "[full] $NN 2/5 배경 사진: 있음 -> 건너뜀" | tee -a "$LOG"
    else
        echo "[full] $NN 2/5 배경 사진 (물체 지우기 + D_bg)" | tee -a "$LOG"
        "$ACDC" background_layer.py --save_dir "$OUT" --input_dir "$IN" >> "$BGLOG" 2>&1 \
            || { echo "[full] $NN FAILED: background_layer (logs/bg_$NN.log)" | tee -a "$LOG"; continue; }
    fi
    # 3. 배경 3DGS
    if [ -f "$OUT/background/gs/background_gs.ply" ]; then
        echo "[full] $NN 3/5 배경 GS: 있음 -> 건너뜀" | tee -a "$LOG"
    else
        echo "[full] $NN 3/5 배경 GS 학습" | tee -a "$LOG"
        PYTHONNOUSERSITE=1 "$BGS" background_gs.py --bg_dir "$OUT/background" --camera_info "$IN/camera_info.json" \
            >> "$BGLOG" 2>&1 || { echo "[full] $NN FAILED: background_gs (logs/bg_$NN.log)" | tee -a "$LOG"; continue; }
    fi
    # 4. 전경 레이어 + GS 합성 (compare_all 의 오른쪽 칸)
    if [ -f "$OUT/scene_bg/composite/composite_input.png" ] && \
       "$ACDC" -c 'import sys; from match_scene_texture_colors import color_renders_ready; sys.exit(0 if color_renders_ready(sys.argv[1]) else 1)' "$OUT"; then
        echo "[full] $NN 4/5 GS 합성: 있음 -> 건너뜀" | tee -a "$LOG"
    else
        echo "[full] $NN 4/5 전경 레이어 + GS 합성" | tee -a "$LOG"
        PYTHONPATH="$REPO" timeout 1800 "$ACDC" render_scene_layers.py \
            --scene_info "$OUT/step_3_output/scene_0/scene_0_info.json" \
            --camera_info "$IN/camera_info.json" \
            --pool "$OUT/sam3d_pool" \
            --out "$OUT/scene_bg" --layers_views "$OUT/background/gs/views.json" >> "$BGLOG" 2>&1
        PYTHONNOUSERSITE=1 "$BGS" composite_layers.py --gs_dir "$OUT/background/gs" \
            --layers_dir "$OUT/scene_bg/layers" --reference "$IN/camera_rgb.png" --bg_mask "$OUT/background/mask.png" >> "$BGLOG" 2>&1 \
            || { echo "[full] $NN FAILED: composite (logs/bg_$NN.log)" | tee -a "$LOG"; continue; }
    fi
    # 5. 배경 메시 (전달용 zip 에서 시뮬레이터에 바로 띄우는 배경)
    if [ -f "$OUT/background/gs/mesh/parts.npz" ]; then
        echo "[full] $NN 5/5 배경 메시: 있음 -> 건너뜀" | tee -a "$LOG"
    else
        echo "[full] $NN 5/5 배경 메시" | tee -a "$LOG"
        PYTHONNOUSERSITE=1 "$BGS" background_mesh.py --gs_dir "$OUT/background/gs" \
            --scene_info "$OUT/step_3_output/scene_0/scene_0_info.json" >> "$BGLOG" 2>&1 \
            || { echo "[full] $NN FAILED: background_mesh (logs/bg_$NN.log)" | tee -a "$LOG"; continue; }
    fi
    echo "[full] task $NN DONE" | tee -a "$LOG"
done

"$ACDC" - <<'PYGRID'
from pathlib import Path
import numpy as np
from PIL import Image
p = Path("libero_twin_scene/02_put_the_wine_bottle_on_top_of_the_cabinet")
files = [p/"inputs/camera_rgb.png", p/"scene_render/twin.png", p/"scene_bg/composite/composite_input.png"]
images = [np.array(Image.open(f).convert("RGB").resize((600,600))) for f in files]
Image.fromarray(np.hstack([images[0], images[1], ((images[0].astype(float)+images[1])/2).astype(np.uint8), images[2]])).save(p/"compare_clean.png")
print("[grid] saved robot-free comparison")
PYGRID
"$ACDC" - <<'PYPACKAGE'
from pathlib import Path
from make_scene_package import build
root = Path('libero_twin_scene').resolve()
build(str(root / '02_put_the_wine_bottle_on_top_of_the_cabinet'), str(root / 'packages'))
PYPACKAGE
echo "[full] all done (no robot)"
