#!/usr/bin/env bash
# run_task_twin.sh — task_twin 파이프라인을 config 여러 개로 차례로 돌린다.
#   사용: ./run_task_twin.sh configs/task_twin/robocasa_CoffeeSetupMug.yaml [...]
#         TASK_TWIN_FORCE=assets,scene ./run_task_twin.sh ...   (끝난 단계도 다시)
#   로그: <out_dir>/pipeline.log (+ 이 스크립트 출력은 task_twin/logs/<config 이름>.log)
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$HERE")
PY=/home/yeocy/Downloads/myanaconda/envs/acdc/bin/python
EXECUTE=/home/yeocy/robotics/LLMforMani/Simulation/real2sim2real_pipeline/execute
eval "$(grep -m1 '^export OPENAI_API_KEY=' "$EXECUTE")"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$HERE/task_twin/logs"
cd "$REPO"
for CFG in "$@"; do
    NAME=$(basename "$CFG" .yaml)
    LOG="$HERE/task_twin/logs/$NAME.log"
    echo "[task_twin] ===== $NAME =====" | tee "$LOG"
    "$PY" -m our_method.task_twin.pipeline --config "$HERE/$CFG" ${TASK_TWIN_FORCE:+--force "$TASK_TWIN_FORCE"} >> "$LOG" 2>&1
    echo "[task_twin] $NAME exit=$?" | tee -a "$LOG"
done
echo "[task_twin] all done"
