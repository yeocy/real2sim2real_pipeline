#!/usr/bin/env bash
# 지금 도는 씬이 끝나면 지정한 씬들을 먼저 돌리고, 그다음 나머지 전체를 돌린다.
#   사용: ./run_sapien_real_scenes_priority.sh 'stack3_dist*' 'stir_dist*' ...
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
while pgrep -f "[r]un_full_sapien.py" >/dev/null; do sleep 15; done
for pattern in "$@"; do
  REAL_SCENE_ONLY="$pattern" "$here/run_sapien_real_scenes.sh" >>"$here/real_scene/logs/batch.out" 2>&1
done
exec "$here/run_sapien_real_scenes_all.sh"
