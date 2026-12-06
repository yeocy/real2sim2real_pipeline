#!/usr/bin/env bash
# inputs_real_scene 의 모든 입력에 대해 순서대로 SAPIEN 장면 생성(Step 1~3)을 실행한다.
# 추가 인자는 run_full_sapien.py 로 전달된다 (예: --run-task 로 Step 4~7 포함).
# 한 입력이 실패해도 다음 입력으로 넘어가며, 완료된 단계는 재실행 시 이어받는다.
set -uo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${SAPIEN_PYTHON:-/home/yeocy/Downloads/myanaconda/envs/airlab_sapien/bin/python}"
inputs="${REAL_SCENE_INPUTS:-$here/inputs_real_scene}"
outputs="${REAL_SCENE_OUTPUTS:-$here/real_scene}"
# 키는 환경변수 또는 저장소 루트의 chatgpt_api_key (gitignore 대상) 에서 읽는다.
key_file="${OPENAI_KEY_FILE:-$here/../chatgpt_api_key}"
if [[ -z "${OPENAI_API_KEY:-}" && -f "$key_file" ]]; then
  # shellcheck disable=SC1090
  source "$key_file"
fi
if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  echo "OPENAI_API_KEY 가 없다. $key_file 에 키를 넣거나 환경변수로 지정한다." >&2
  exit 1
fi
export OPENAI_API_KEY
export PYTHONUNBUFFERED=1
export GPT_VERSION="${GPT_VERSION:-6-luna}"
mkdir -p "$outputs/logs/tmp"
# /tmp 가 가득 차면 gsplat CUDA 확장 JIT 빌드가 실패하므로 임시 파일은 출력 디스크에 둔다.
export TMPDIR="${TMPDIR:-$outputs/logs/tmp}"
summary="$outputs/logs/summary.tsv"
# 완성된 씬을 모으는 폴더 이름 (실행 버전별로 나눈다)
finish_name="${REAL_SCENE_FINISH:-finish_v1}"
# 이전 이름(finish/)으로 끝난 씬이 있으면 옮기고 기록된 경로를 고친다
if [[ "$finish_name" != finish && -d "$outputs/finish" ]]; then
  mkdir -p "$outputs/$finish_name"
  for old in "$outputs"/finish/*/; do
    [[ -d "$old" ]] || continue
    old="${old%/}"; new="$outputs/$finish_name/$(basename "$old")"
    [[ -e "$new" ]] && continue
    mv "$old" "$new"
    grep -rIlF "$old" "$new" 2>/dev/null | while read -r f; do sed -i "s#$old\\([^A-Za-z0-9_.-]\\|\$\\)#$new\\1#g" "$f"; done
  done
  rmdir "$outputs/finish" 2>/dev/null || true
fi
for dir in "$inputs"/*/; do
  dir="${dir%/}"
  name="$(basename "$dir")"
  if [[ -n "${REAL_SCENE_ONLY:-}" && "$name" != $REAL_SCENE_ONLY ]]; then continue; fi
  work="$outputs/$name"; done_dir="$outputs/$finish_name/$name"
  if [[ -f "$done_dir/compare_clean.png" ]]; then echo "[real-scenes] SKIP $name"; continue; fi
  log="$outputs/logs/$name.log"
  echo "[real-scenes] START $name $(date +%T)"
  start=$SECONDS
  status=FAIL
  # 로컬 GPU 를 다른 작업과 같이 쓰면 메모리 부족으로 죽을 수 있다. 끝난 단계는 이어받으므로 다시 시도한다.
  for attempt in 1 2 3; do
    echo "[real-scenes] attempt $attempt $(date +%T)" >>"$log"
    if "$python_bin" "$here/run_full_sapien.py" --input "$dir" --output "$work" "$@" >>"$log" 2>&1 \
       && [[ -f "$work/compare_clean.png" ]]; then status=OK; break; fi
    sleep 30
  done
  if [[ "$status" == OK ]]; then
    # 완성된 씬은 finish/ 로 옮기고, 결과 파일에 적힌 절대 경로를 새 위치로 고친다.
    mkdir -p "$outputs/$finish_name"
    mv "$work" "$done_dir"
    grep -rIlF "$work" "$done_dir" 2>/dev/null | while read -r f; do
      sed -i "s#$work\([^A-Za-z0-9_.-]\|\$\)#$done_dir\1#g" "$f"
    done
  fi
  echo "[real-scenes] $status $name $((SECONDS - start))s"
  printf '%s\t%s\t%s\t%s\n' "$(date +%F_%T)" "$status" "$((SECONDS - start))" "$name" >>"$summary"
done
echo "$(date +%F_%T) ALL DONE" >>"$summary"
