#!/usr/bin/env bash
# run_background_batch.sh — 끝난 LIBERO-10 twin 씬마다 RoboSnap 식 배경 레이어를 만들고 합성한다.
#
#   태스크마다:  background_layer.py   (acdc)    keep 물체만 지운 배경 이미지 + D_bg         -> <out>/background/
#                background_gs.py      (bgsplat) render -> GPT inpaint -> lift 로 시점 생성, 3DGS 학습 -> <out>/background/gs/
#                place_robot_from_extrinsic.py --layers_views (acdc)  시점마다 전경 RGB/depth/alpha -> <out>/robot_extrinsic_bg/layers/
#                composite_layers.py   (bgsplat) depth 합성                                   -> <out>/robot_extrinsic_bg/composite/
#   마지막에 make_compare_grid.py 로 compare_all.png (오른쪽 칸 = twin + GS 배경 합성).
#
# 사용:  ./run_background_batch.sh 0 1 4 5 6 7 8
#   로그: libero_twin_scene/logs/bg_<NN>.log
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$HERE")
ACDC=/home/yeocy/Downloads/myanaconda/envs/acdc/bin/python
BGS=/home/yeocy/Downloads/myanaconda/envs/bgsplat/bin/python
EXECUTE=/home/yeocy/robotics/LLMforMani/Simulation/real2sim2real_pipeline/execute
eval "$(grep -m1 '^export OPENAI_API_KEY=' "$EXECUTE")"
export CUDA_HOME=/usr/local/cuda-11.8 PATH=/usr/local/cuda-11.8/bin:$PATH
cd "$HERE"
mkdir -p libero_twin_scene/logs

for t in "$@"; do
    NN=$(printf "%02d" "$t")
    IN=$(ls -d "$HERE"/inputs_libero_twin_scene/${NN}_* | head -1)
    OUT="$HERE/libero_twin_scene/$(basename "$IN")"
    LOG="$HERE/libero_twin_scene/logs/bg_$NN.log"
    echo "[bg-batch] ===== task $NN =====" | tee "$LOG"
    if [ ! -f "$OUT/step_3_output/scene_0/scene_0_info.json" ]; then
        echo "[bg-batch] task $NN SKIP: twin 씬 없음" | tee -a "$LOG"; continue
    fi
    "$ACDC" background_layer.py --save_dir "$OUT" --input_dir "$IN" >> "$LOG" 2>&1 \
        || { echo "[bg-batch] task $NN FAILED: background_layer" | tee -a "$LOG"; continue; }
    PYTHONNOUSERSITE=1 "$BGS" background_gs.py --bg_dir "$OUT/background" --camera_info "$IN/camera_info.json" >> "$LOG" 2>&1 \
        || { echo "[bg-batch] task $NN FAILED: background_gs" | tee -a "$LOG"; continue; }
    PYTHONPATH="$REPO" timeout 1800 "$ACDC" place_robot_from_extrinsic.py \
        --scene_info "$OUT/step_3_output/scene_0/scene_0_info.json" \
        --robot_pose "$IN/robot_pose.json" --camera_info "$IN/camera_info.json" \
        --pool "$OUT/sam3d_pool" --reference "$IN/camera_rgb_with_robot.png" \
        --out "$OUT/robot_extrinsic_bg" --layers_views "$OUT/background/gs/views.json" >> "$LOG" 2>&1
    if [ ! -f "$OUT/robot_extrinsic_bg/layers/input.npz" ]; then
        echo "[bg-batch] task $NN FAILED: 전경 레이어 없음" | tee -a "$LOG"; continue
    fi
    PYTHONNOUSERSITE=1 "$BGS" composite_layers.py --gs_dir "$OUT/background/gs" \
        --layers_dir "$OUT/robot_extrinsic_bg/layers" --reference "$IN/camera_rgb_with_robot.png" >> "$LOG" 2>&1 \
        || { echo "[bg-batch] task $NN FAILED: composite" | tee -a "$LOG"; continue; }
    grep -E "^\[gs\] PSNR" "$LOG" | tail -1
    echo "[bg-batch] task $NN DONE" | tee -a "$LOG"
done
"$ACDC" make_compare_grid.py
echo "[bg-batch] all done"
