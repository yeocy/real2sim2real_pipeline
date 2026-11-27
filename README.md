# AIRLAB Twin: SAPIEN 장면 생성

RGB-D 입력 폴더에서 물체를 추출하고 생성 에셋과 배경을 만든 뒤 SAPIEN 장면 및 태스크 장면을 저장한다. 장면 생성과 렌더 실행 경로에서 OmniGibson/Isaac Sim과 USD를 사용하지 않는다. 원본 프로젝트에서 유래한 `digital_cousins` 등의 모듈 이름은 호출 호환성을 위해 유지했다.

## 이 브랜치에서 바뀐 내용

| 단계 | 변경 사항 | 주요 코드 |
| --- | --- | --- |
| Step 1 | 원본 RGB, 깊이 NPY, 카메라 정보를 사용해 물체 마스크와 위치를 추출한다. | `our_method/pipeline/extraction.py` |
| Step 2 | OmniGibson 디지털 카탈로그 선택 대신 검출 물체별 생성 에셋 계획을 만든다. | `our_method/pipeline/matching.py` |
| Step 3 | 마스크를 SAM3D에 보내 GLB를 얻고, 메시 크기·포즈를 RGB-D에 정렬한다. LaMa로 가려진 배경을 채우고 GS 배경, SAPIEN 물리 장면, 9시점 레이어와 합성 이미지를 생성한다. | `our_method/pipeline/real_scene_generation.py`, `our_method_test/run_sapien_pipeline.py`, `our_method_test/sam3d_asset_builder.py`, `our_method_test/background_*.py`, `our_method_test/sapien_scene.py` |
| Step 4~5 | 장면의 실제 검출 ID와 재분류된 물체 이름을 GPT에 전달해 태스크 물체와 배치 관계를 추론한다. | `our_method/pipeline/task_object_extraction_and_spatial_reasoning.py` |
| Step 6 | 장면의 생성 메시를 재사용하고, 필요한 새 물체에는 기본 절차 메시를 만든다. | `our_method/pipeline/task_object_retrieval.py` |
| Step 7 | 태스크 물체를 SAPIEN 장면에 배치하고 장면 정보·렌더·합성을 저장한다. | `our_method/pipeline/task_scene_generation.py` |

`our_method.pipeline.ACDC`와 `digital_cousins.pipeline.ACDC`도 RGB-D 폴더를 받아 전체 단계를 호출한다. 장면 로더, 시각화 진입점, 설치 스크립트와 관련 환경·수집 코드에서 OmniGibson 실행 의존성을 제거했다. 충돌 바닥과 배경 텍스처 메시가 겹쳐 생기던 줄무늬는 보이지 않는 충돌 바닥으로 해결하고, 배경 메시에는 조명의 중복 적용을 피하는 발광 텍스처를 사용한다.

## 입력과 실행

입력 폴더에 다음 세 파일이 필요하다. 이전 시뮬레이터의 `scene_info.json`은 필요하지 않다.

```text
INPUT_DIR/
  camera_rgb.png
  camera_depth.npy
  camera_info.json
```

전용 Python은 이 작업 공간에서 `/home/yeocy/Downloads/myanaconda/envs/airlab_sapien/bin/python`이다. 다음 명령에서 자신의 경로와 GPT 키를 지정한다.

```bash
export SAPIEN_PYTHON=/home/yeocy/Downloads/myanaconda/envs/airlab_sapien/bin/python
export OPENAI_API_KEY=YOUR_KEY
"$SAPIEN_PYTHON" our_method_test/run_full_sapien.py \
  --input /path/to/INPUT_DIR \
  --output /path/to/OUTPUT_DIR \
  --run-task
```

`--run-task`는 Step 4~7까지 실행한다. 공개 Python 진입점에 RGB-D 폴더를 전달하면 Step 1~7이 기본으로 실행된다. 완료된 Step 1과 Step 3 결과가 있으면 재실행 시 해당 결과를 이어받는다.

```python
from our_method.pipeline.acdc import ACDC

ACDC().run(input_path="/path/to/INPUT_DIR", save_dir="/path/to/OUTPUT_DIR")
```

결과는 `OUTPUT_DIR/sapien_full_pipeline_report.json`에서 확인한다. 주요 산출물은 다음과 같다.

| 파일 | 내용 |
| --- | --- |
| `step_3_output/scene_0/sapien/scene_info.json` | Step 3 SAPIEN 장면의 카메라·물체·메시·최종 포즈 |
| `step_3_output/scene_0/sapien/scene.png` | 배경 메시를 포함한 SAPIEN 직접 렌더 |
| `step_3_output/scene_0/sapien/composite/composite_input.png` | GS 배경과 SAPIEN 물체 레이어 합성 |
| `step_3_output/scene_0/background/gs/background_gs.ply` | 배경 Gaussian Splatting 결과 |
| `task_scene_generation/sapien/scene_info.json` | Step 7 태스크 장면 정보 |

저장된 장면은 다음처럼 다시 읽어 렌더할 수 있다.

```bash
"$SAPIEN_PYTHON" our_method/scripts/load_scene.py \
  --scene_info_path /path/to/OUTPUT_DIR/step_3_output/scene_0/sapien/scene_info.json
```

## 환경과 외부 의존성

`./install.sh`는 별도 `airlab_sapien` 환경을 설정하며 기존 `acdc` 환경을 삭제하거나 변경하지 않는다. 현재 설치 스크립트의 기본 경로는 이 작업 공간 기준이므로 다른 컴퓨터에서는 `SAPIEN_ENV_DIR`과 `BGSPLAT_PYTHON`을 설정해야 한다. 설치 및 환경 사이의 파일·프로세스 경계는 [환경 문서](sapien_porting/ENVIRONMENT.md)에 정리했다.

Step 1에는 로컬 ML 모델 소스와 체크포인트, GPT API 키가 필요하다. SAM3D 추론은 별도 서비스에서 수행하며 PNG·NPY 마스크를 보내고 GLB 메시를 받는다. SAPIEN 장면 생성, 렌더, 배경 GS와 합성은 전용 환경에서 실행된다. 이 저장소의 `assets`, `checkpoints`, `deps`는 로컬의 별도 작업 공간을 가리키는 심볼릭 링크이며 GitHub에 모델 가중치와 입력·생성 데이터를 포함하지 않는다.

### 다른 컴퓨터에서 실행할 때

**GitHub 브랜치만 clone해서는 전체 파이프라인이 실행되지 않는다.** 입력 RGB-D, ML 체크포인트와 `deps` 모델 소스, `bgsplat`·`acdc` 환경, SAM3D 서비스 접근 권한은 별도로 준비해야 한다. 이 작업 공간의 `assets`, `checkpoints`, `deps` 심볼릭 링크도 Git에 포함되지 않는다. 새 컴퓨터에서 해당 디렉터리를 배치하거나 자신의 경로로 연결한다.

```bash
git clone -b airlab_twin_sapien https://github.com/yeocy/real2sim2real_pipeline.git
cd real2sim2real_pipeline
export BGSPLAT_PYTHON=/path/to/bgsplat/bin/python
export ACDC_PYTHON=/path/to/acdc/bin/python
export SAPIEN_ENV_DIR=/path/to/airlab_sapien
./install.sh
export SAPIEN_PYTHON="$SAPIEN_ENV_DIR/bin/python"
export SAM3D_FROM_MASK=/path/to/SAM3D/sam3d_from_mask.sh
export OPENAI_API_KEY=YOUR_KEY
```

SAM3D 서비스는 `SAM3_USER`, `SAM3_IP`, `SAM3_PORT`, `SAM3_PASS`, 필요하면 `SAM3_WORK_DIR`을 새 컴퓨터의 접속 정보로 지정한다. 해당 서비스 스크립트가 자체 기본값을 제공하면 접속 변수는 생략할 수 있다. `./install.sh`는 `ACDC_PYTHON`의 site-packages에서 선택된 ML 의존성을 **복사**하므로 원본 `acdc` 환경을 변경하지 않는다. 준비가 끝난 뒤 위의 입력 실행 명령을 사용한다. 다른 컴퓨터에서의 전체 실행은 아직 검증하지 않았다.

## 검증 상태와 한계

와인(`02_put_the_wine_bottle_on_top_of_the_cabinet`)과 밀크(`07_pick_up_the_milk_and_place_it_in_the_basket`)의 원본 세 파일에서 Step 1~7을 완료했다. 각각 SAPIEN 물체 11개·7개, 배경 메시 9파트·7파트, 9시점 렌더와 물리 안착을 확인했다. 저장 장면을 다시 불러온 렌더의 RGB 평균 절대 오차는 두 예제 모두 0이었다. Python 소스의 OmniGibson/Isaac 실행 import는 0건이다.

두 사례의 통과가 같은 형식의 모든 입력 성공을 보장하지는 않는다. 보이지 않는 배경은 LaMa·GS가 추정하고 물체 형상과 글자는 SAM3D가 단일 시점에서 재구성하므로 시각적 오차가 남는다. 로봇의 물리 접촉 조작은 별도 세션에서 검증한다. 포팅 결정과 세부 실행 결과는 [포팅 기록](sapien_porting/PORTING_PLAN.md), 출력 형식은 [SAPIEN 장면 문서](sapien_porting/SAPIEN_SCENE.md)를 참고한다.
