#!/usr/bin/env bash
# 배치가 어떤 이유로든 멈추면 다시 띄운다. 17개가 모두 끝나면 종료한다.
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
finish="$here/real_scene/${REAL_SCENE_FINISH:-finish_v1}"
log="$here/real_scene/logs/supervisor.log"
while true; do
  missing=0
  for dir in "$here"/inputs_real_scene/*/; do
    [[ -f "$finish/$(basename "$dir")/compare_clean.png" ]] || missing=$((missing + 1))
  done
  if [[ "$missing" -eq 0 ]]; then
    echo "$(date +%F_%T) all scenes finished" >>"$log"
    /home/yeocy/Downloads/myanaconda/envs/airlab_sapien/bin/python "$here/real_scene/logs/refresh_scenes_v1.py" >>"$log" 2>&1
    exit 0
  fi
  if ! pgrep -f "run_sapien_real_scenes_(priority|all)\.sh" >/dev/null && ! pgrep -f "run_full_sapien\.py" >/dev/null; then
    echo "$(date +%F_%T) batch not running, $missing scenes missing -> restarting" >>"$log"
    nohup setsid "$here/run_sapien_real_scenes_all.sh" >/dev/null 2>&1 </dev/null &
  fi
  # 진행 중에도 보고서의 씬별 결과를 갱신해 둔다
  /home/yeocy/Downloads/myanaconda/envs/airlab_sapien/bin/python "$here/real_scene/logs/refresh_scenes_v1.py" >>"$log" 2>&1
  sleep 300
done
