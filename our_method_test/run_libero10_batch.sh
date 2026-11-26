#!/usr/bin/env bash
# run_libero10_batch.sh — LIBERO-10 태스크들을 SAM3D 생성 모드로 끝까지 돌리고 로봇까지 배치한다.
#
#   태스크마다:  our_models_task_generation.py --config configs/libero10_NN.yaml   (Step 1 -> 1.5 -> 2 -> 3)
#                place_robot_from_extrinsic.py  (입력 폴더의 robot_pose.json 으로 Franka 배치,
#                                                 compare.png, step_3_output/scene_0/task_info.json)
#   입력은 extract_libero10_inputs.py 로 미리 뽑아 둔다 (robot_pose.json, camera_rgb_sam3d.png 포함).
#
# 사용:  ./run_libero10_batch.sh 0 1 4 5 6 7 8
#   API 키는 real2sim2real_pipeline/execute 의 export OPENAI_API_KEY=... 줄을 쓴다.
#   로그: libero_twin_scene/logs/<NN>.log
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$HERE")
PY=/home/yeocy/Downloads/myanaconda/envs/acdc/bin/python
EXECUTE=/home/yeocy/robotics/LLMforMani/Simulation/real2sim2real_pipeline/execute
eval "$(grep -m1 '^export OPENAI_API_KEY=' "$EXECUTE")"
unset GAIA_NO_FIT_SCALE
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
cd "$HERE"
mkdir -p libero_twin_scene/logs

for t in "$@"; do
    NN=$(printf "%02d" "$t")
    IN=$(ls -d "$HERE"/inputs_libero_twin_scene/${NN}_* | head -1)
    NAME=$(basename "$IN")
    OUT="$HERE/libero_twin_scene/$NAME"
    LOG="$HERE/libero_twin_scene/logs/$NN.log"
    echo "[batch] ===== task $NN: $NAME =====" | tee "$LOG"

    CFG="configs/libero10_${NN}.yaml"
    # 이어서 돌리기: Step 1 이 이미 끝났으면 건너뛴다. Step 1 을 다시 돌리면 GPT 검출이 바뀌어
    # 이미 만든 SAM3D 메시/필터 판단과 대응이 어긋난다. (Step 1.5 는 필터 판단과 메시를 캐시로 재사용)
    if [ -f "$OUT/step_1_output/step_1_output_info.json" ]; then
        CFG="$HERE/libero_twin_scene/logs/libero10_${NN}_resume.yaml"
        sed 's/^  run_step_1: true .*/  run_step_1: false  # (이미 끝남, 이어서 돌리기)/' "configs/libero10_${NN}.yaml" > "$CFG"
        echo "[batch] task $NN: Step 1 결과가 있어 이어서 돌린다 ($CFG)" | tee -a "$LOG"
    fi
    timeout 9000 "$PY" "$HERE/our_models_task_generation.py" --config "$CFG" >> "$LOG" 2>&1
    echo "[batch] task $NN pipeline exit=$?" | tee -a "$LOG"
    if [ ! -f "$OUT/step_3_output/scene_0/scene_0_info.json" ]; then
        echo "[batch] task $NN FAILED: scene_0_info.json 없음" | tee -a "$LOG"
        continue
    fi

    timeout 1800 "$PY" "$HERE/place_robot_from_extrinsic.py" \
        --scene_info "$OUT/step_3_output/scene_0/scene_0_info.json" \
        --robot_pose "$IN/robot_pose.json" --camera_info "$IN/camera_info.json" \
        --pool "$OUT/sam3d_pool" --reference "$IN/camera_rgb_with_robot.png" \
        --out "$OUT/robot_extrinsic" >> "$LOG" 2>&1
    if [ -f "$OUT/step_3_output/scene_0/task_info.json" ]; then
        echo "[batch] task $NN DONE" | tee -a "$LOG"
    else
        echo "[batch] task $NN robot placement FAILED" | tee -a "$LOG"
    fi
done
echo "[batch] all done"
