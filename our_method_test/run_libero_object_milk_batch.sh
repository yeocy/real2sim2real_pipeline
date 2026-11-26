#!/usr/bin/env bash
# LIBERO-object milk: original agentview input, reconstructed objects only (no robot).
# Run from any directory; completed stages are reused.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$HERE")
PY=/home/yeocy/Downloads/myanaconda/envs/acdc/bin/python
EXECUTE=/home/yeocy/robotics/LLMforMani/Simulation/real2sim2real_pipeline/execute
eval "$(grep -m1 '^export OPENAI_API_KEY=' "$EXECUTE")"
unset GAIA_NO_FIT_SCALE
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
cd "$HERE"
mkdir -p libero_twin_scene/logs

for t in 7; do
    NN=$(printf "%02d" "$t")
    IN="$HERE/inputs_libero_twin_scene/07_pick_up_the_milk_and_place_it_in_the_basket"
    NAME=$(basename "$IN")
    OUT="$HERE/libero_twin_scene/$NAME"
    LOG="$HERE/libero_twin_scene/logs/$NN.log"
    echo "[batch] ===== task $NN: $NAME =====" | tee -a "$LOG"

    CFG="configs/libero_object_milk.yaml"
    # 이어서 돌리기: Step 1 이 이미 끝났으면 건너뛴다. Step 1 을 다시 돌리면 GPT 검출이 바뀌어
    # 이미 만든 SAM3D 메시/필터 판단과 대응이 어긋난다. (Step 1.5 는 필터 판단과 메시를 캐시로 재사용)
    if [ -f "$OUT/step_1_output/step_1_output_info.json" ]; then
        CFG="$HERE/libero_twin_scene/logs/libero_object_milk_resume.yaml"
        sed 's/^  run_step_1: true .*/  run_step_1: false  # (이미 끝남, 이어서 돌리기)/' "configs/libero_object_milk.yaml" > "$CFG"
        echo "[batch] task $NN: Step 1 결과가 있어 이어서 돌린다 ($CFG)" | tee -a "$LOG"
    fi
    if "$PY" -c 'import sys; from write_libero_info import saved_scene_ready; sys.exit(0 if saved_scene_ready(sys.argv[1]) else 1)' "$OUT"; then
        echo "[batch] task $NN: saved scene and object assets verified; resuming render" | tee -a "$LOG"
    else
        pipeline_exit=0
        timeout 9000 "$PY" "$HERE/our_models_task_generation.py" --config "$CFG" >> "$LOG" 2>&1 || pipeline_exit=$?
        echo "[batch] task $NN pipeline exit=$pipeline_exit" | tee -a "$LOG"
        if ! "$PY" -c 'import sys; from write_libero_info import saved_scene_ready; sys.exit(0 if saved_scene_ready(sys.argv[1]) else 1)' "$OUT"; then
            echo "[batch] task $NN FAILED: no complete saved scene/assets" | tee -a "$LOG"
            exit 1
        fi
        if [ "$pipeline_exit" -ne 0 ]; then
            echo "[batch] task $NN: process exited $pipeline_exit; saved scene/assets verified, continuing" | tee -a "$LOG"
        fi
    fi

    timeout 2400 "$PY" "$HERE/match_scene_texture_colors.py" \
        --task_dir "$OUT" --config "$CFG" >> "$LOG" 2>&1

    timeout 1800 "$PY" "$HERE/render_scene_layers.py" \
        --scene_info "$OUT/step_3_output/scene_0/scene_0_info.json" \
        --camera_info "$IN/camera_info.json" --pool "$OUT/sam3d_pool" \
        --out "$OUT/scene_render" --refresh_scene_visualizations >> "$LOG" 2>&1
    if [ -f "$OUT/step_3_output/scene_0/task_info.json" ]; then
        echo "[batch] task $NN DONE (no robot)" | tee -a "$LOG"
    else
        echo "[batch] task $NN render FAILED" | tee -a "$LOG"
    fi
done
echo "[batch] all done"
