#!/usr/bin/env bash
# run_libero10_full.sh — LIBERO-10 태스크를 처음부터 전달용 zip 까지 한 번에 만든다. 끝난 단계는 건너뛴다.
#
#   태스크마다:
#     1. twin 씬 + 로봇 배치   run_libero10_batch.sh       -> step_3_output/scene_0/{scene_0_info,task_info}.json
#     2. 배경 사진 + D_bg      background_layer.py   (acdc)    -> background/background_rgb.png
#     3. 배경 3DGS            background_gs.py      (bgsplat) -> background/gs/background_gs.ply
#     4. 전경 레이어 + 합성     place_robot --layers_views, composite_layers.py -> robot_extrinsic_bg/composite/
#     5. 배경 메시 (시뮬레이터용) background_mesh.py    (bgsplat) -> background/gs/mesh/parts.npz
#   마지막에:
#     compare_all.png (make_compare_grid.py), 전달용 zip (make_scene_package.py -> libero_twin_scene/packages/)
#
# 사용:  ./run_libero10_full.sh 0 1 4 5 6 7 8
#   처음부터 다시 만들려면 그 태스크 폴더(libero_twin_scene/NN_*)를 지운 뒤 실행한다.
#   로그: libero_twin_scene/logs/full_<NN>.log (단계별 로그는 NN.log, bg_NN.log)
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
    LOG="$HERE/libero_twin_scene/logs/full_$NN.log"
    BGLOG="$HERE/libero_twin_scene/logs/bg_$NN.log"
    echo "[full] ===== task $NN: $(basename "$IN") =====" | tee "$LOG"

    # 1. twin 씬 + 로봇 배치
    if [ -f "$OUT/step_3_output/scene_0/task_info.json" ]; then
        echo "[full] $NN 1/5 twin 씬: 있음 -> 건너뜀" | tee -a "$LOG"
    else
        echo "[full] $NN 1/5 twin 씬 생성" | tee -a "$LOG"
        "$HERE/run_libero10_batch.sh" "$t" >> "$LOG" 2>&1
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
    if [ -f "$OUT/robot_extrinsic_bg/composite/composite_input.png" ]; then
        echo "[full] $NN 4/5 GS 합성: 있음 -> 건너뜀" | tee -a "$LOG"
    else
        echo "[full] $NN 4/5 전경 레이어 + GS 합성" | tee -a "$LOG"
        PYTHONPATH="$REPO" timeout 1800 "$ACDC" place_robot_from_extrinsic.py \
            --scene_info "$OUT/step_3_output/scene_0/scene_0_info.json" \
            --robot_pose "$IN/robot_pose.json" --camera_info "$IN/camera_info.json" \
            --pool "$OUT/sam3d_pool" --reference "$IN/camera_rgb_with_robot.png" \
            --out "$OUT/robot_extrinsic_bg" --layers_views "$OUT/background/gs/views.json" >> "$BGLOG" 2>&1
        PYTHONNOUSERSITE=1 "$BGS" composite_layers.py --gs_dir "$OUT/background/gs" \
            --layers_dir "$OUT/robot_extrinsic_bg/layers" --reference "$IN/camera_rgb_with_robot.png" >> "$BGLOG" 2>&1 \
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

"$ACDC" make_compare_grid.py 2>&1 | grep "\[grid\]" | tail -1
TASKS=$(for t in "$@"; do printf "%02d " "$t"; done)
"$ACDC" make_scene_package.py --tasks $TASKS 2>&1 | grep "\[package\]"
echo "[full] all done"
