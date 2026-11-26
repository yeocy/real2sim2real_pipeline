#!/usr/bin/env bash
# run_robocasa_batch.sh — RoboCasa 태스크들을 SAM3D 생성 모드로 끝까지 돌린다 (Step 1 -> 1.5 -> 2 -> 3).
#   입력은 extract_robocasa_inputs.py 로 미리 뽑아 둔다 (inputs_robocasa/<Task>/).
#   로봇 pose 가 없어(로봇 숨김 렌더, PandaOmron 모바일) 로봇 배치는 하지 않는다.
#
# 사용:  ./run_robocasa_batch.sh CoffeeSetupMug CoffeeServeMug CheesyBread
#   API 키는 real2sim2real_pipeline/execute 의 export OPENAI_API_KEY=... 줄을 쓴다.
#   로그: robocasa_sam3d/logs/<Task>.log
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$HERE")
PY=/home/yeocy/Downloads/myanaconda/envs/acdc/bin/python
EXECUTE=/home/yeocy/robotics/LLMforMani/Simulation/real2sim2real_pipeline/execute
eval "$(grep -m1 '^export OPENAI_API_KEY=' "$EXECUTE")"
unset GAIA_NO_FIT_SCALE
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
cd "$HERE"
mkdir -p robocasa_sam3d/logs

for T in "$@"; do
    OUT="$HERE/robocasa_sam3d/$T"
    LOG="$HERE/robocasa_sam3d/logs/$T.log"
    echo "[batch] ===== task $T =====" | tee "$LOG"
    CFG="configs/robocasa_${T}.yaml"
    # 이어서 돌리기: Step 1 이 이미 끝났으면 건너뛴다 (run_libero10_batch.sh 와 같은 이유)
    if [ -f "$OUT/step_1_output/step_1_output_info.json" ]; then
        CFG="$HERE/robocasa_sam3d/logs/robocasa_${T}_resume.yaml"
        sed 's/^  run_step_1: true .*/  run_step_1: false  # (이미 끝남, 이어서 돌리기)/' "configs/robocasa_${T}.yaml" > "$CFG"
        echo "[batch] task $T: Step 1 결과가 있어 이어서 돌린다 ($CFG)" | tee -a "$LOG"
    fi
    timeout 9000 "$PY" "$HERE/our_models_task_generation.py" --config "$CFG" >> "$LOG" 2>&1
    echo "[batch] task $T pipeline exit=$?" | tee -a "$LOG"
    if [ -f "$OUT/step_3_output/scene_0/scene_0_info.json" ]; then
        echo "[batch] task $T DONE" | tee -a "$LOG"
    else
        echo "[batch] task $T FAILED: scene_0_info.json 없음" | tee -a "$LOG"
    fi
done
echo "[batch] all done"
