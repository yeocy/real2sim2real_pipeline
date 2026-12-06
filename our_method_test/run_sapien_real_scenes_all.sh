#!/usr/bin/env bash
# 이미 도는 실행이 끝나기를 기다린 뒤 inputs_real_scene 전체를 돌린다. 실패한 입력은 최대 3바퀴까지 다시 시도한다.
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
while pgrep -f "[r]un_sapien_real_scenes.sh" >/dev/null; do sleep 20; done
for pass in 1 2 3; do
  missing=0
  for dir in "$here"/inputs_real_scene/*/; do
    [[ -f "$here/real_scene/${REAL_SCENE_FINISH:-finish_v1}/$(basename "$dir")/compare_clean.png" ]] || missing=$((missing + 1))
  done
  mkdir -p "$here/real_scene/logs"
  echo "$(date +%F_%T) pass $pass: missing=$missing" >>"$here/real_scene/logs/summary.tsv"
  [[ "$missing" -eq 0 ]] && break
  "$here/run_sapien_real_scenes.sh" >>"$here/real_scene/logs/batch.out" 2>&1
done
