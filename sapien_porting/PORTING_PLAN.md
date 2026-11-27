# OmniGibson → SAPIEN 전환 계획 및 결정 기록

대상 입력: `our_method_test/inputs_libero_twin_scene/07_pick_up_the_milk_and_place_it_in_the_basket`

목표: 위 입력에서 물체 검출, SAM3D 에셋 생성, 장면 배치, 물리 안착, 레이어 렌더, 백그라운드 생성과 합성을 거쳐 SAPIEN 장면 및 장면 정보를 생성한다. 실행 경로에서 OmniGibson/Isaac Sim을 사용하지 않는다.

## 결정 기록

| 시각 (KST) | 논점 | 결정 | 이유 및 영향 |
| --- | --- | --- | --- |
| 2026-11-26 22:40 | 에셋 형식 | USD 생성을 제외하고 생성 메시를 SAPIEN에 직접 로드한다 | 사용자 지시. USD 암호화, OG DatasetObject 등록을 제거해야 한다. |
| 2026-11-26 22:42 | 포팅 범위 | 입력부터 백그라운드 합성까지 전체 파이프라인 | 기존의 단순 메시 뷰어는 목표 범위에 미달한다. |
| 2026-11-26 22:45 | 기준 환경 | 별도 `airlab_sapien` 환경에서 SAPIEN 렌더와 GS를 수행한다 | `xsim` 사용은 중단한다. |
| 2026-11-26 22:45 | 의사결정 알림 | 중요 결정을 이 문서에 추가한다 | 사용자가 알림의 대안으로 MD 기록을 지정했다. |
| 2026-11-26 22:55 | 환경 구성 | `bgsplat` 패키지를 공유하는 `airlab_sapien` venv에 SAPIEN 3.0.0b1과 Trimesh를 설치했다 | 디스크 여유가 약 9.8GB이므로 중복 설치를 피한다. 이 기반에는 OmniGibson이 없다. 기존 `acdc`는 삭제·수정하지 않는다. ML 의존성 통합은 미완료다. |
| 2026-11-26 23:00 | 입력 초기화 | 제공된 LIBERO 위치와 깊이로 7개 마스크를 추출한다 | 이 예제 입력에는 물체 위치가 이미 있으므로 검출 모델 없이 전용 환경에서 초기화 가능하다. 다른 입력 형식은 별도 어댑터가 필요하다. |
| 2026-11-26 23:03 | 실행 경계 | `run_sapien_pipeline.py`에서 전체 단계를 실행하고 SAM3D 추론만 외부 서비스에 둔다 | 추론 출력 GLB를 로컬 메시/NPZ로 변환한다. 로컬 렌더와 GS는 `airlab_sapien`에서 실행된다. |
| 2026-11-26 23:06 | 배경 표시 | 배경 메시 파트를 SAPIEN 정적 시각 actor로 로드한다 | `scene.png`에도 생성된 바닥·벽 텍스처가 표시되며 GS 합성에도 같은 배경이 사용된다. |
| 2026-11-26 23:09 | 물리 안착 | SAPIEN 동적 actor를 240 step 진행한 포즈를 저장한다 | 현재 충돌체는 상자 근사이며 7개 물체의 안정적 안착을 확인했다. |
| 2026-11-26 23:12 | 기존 실행 명령 | 기존 실행이 종료된 후 `run_libero_milk.sh`를 새 SAPIEN 실행 스크립트로 연결했다 | 같은 명령으로 다시 실행해도 외부 OmniGibson 저장소와 `acdc`를 호출하지 않는다. |
| 2026-11-26 23:16 | 전용 환경 의존성 | 메시 감축용 `fast-simplification`과 UV 전개용 `xatlas`를 전용 환경에 설치했다 | 새 출력 폴더의 7개 SAM3D GLB 생성 후 메시 단계에서 누락된 패키지가 드러나 설치했다. `acdc`는 변경하지 않았다. |
| 2026-11-26 23:20 | 새 출력 폴더 검증 | 입력부터 7개 새 GLB/NPZ, 배경 GS, SAPIEN 장면과 합성까지 완료했다 | `..._sapien_fresh_probe/sapien/pipeline_report.json`에 물체 7개, 배경 메시 7파트, 물리 안착, 9개 시점이 기록됐다. GS 검증은 100회 반복으로 단축했다. |
| 2026-11-26 23:21 | 전체 저장소 범위 | 사용자가 예제 경로뿐 아니라 모든 OmniGibson 코드를 요구함을 재확인했다 | 전체 저장소에서 OG/Isaac import가 남은 Python 파일은 최초 조사 기준 48개였다. 23개는 `our_method`와 `our_method_test` 일부만 센 수치다. |
| 2026-11-26 23:29 | 공개 실행 진입점 | `our_method.pipeline.ACDC`와 `digital_cousins.pipeline.ACDC`가 RGB-D 입력 디렉터리를 받으면 SAPIEN 파이프라인을 실행하도록 연결했다 | 전용 환경에서 상위 패키지와 ACDC를 import할 수 있게 robomimic/OG 초기화를 package import에서 분리했다. 단일 RGB 이미지 경로는 계속 별도 포팅 대상이다. |
| 2026-11-26 23:30 | 장면 재로드 | 두 패키지의 `scripts/load_scene.py`를 SAPIEN 장면 정보 기반 재구성/렌더 명령으로 교체했다 | `scene_info.json`의 최종 포즈와 생성 메시를 사용한다. 기존 출력 재로드 이미지와 원본 장면 렌더의 픽셀 차이는 0이었다. USD 저장은 하지 않는다. 기존 GUI 카메라 조작은 아직 구현되지 않았다. |
| 2026-11-26 23:34 | 기술 래퍼 | 두 패키지의 `SkillWrapper` 기반을 SAPIEN 환경 위임 래퍼로 교체했다 | 모듈 import에서 OG를 요구하지 않고 `reset`/`step`을 전달한다. 하위 로봇 스킬과 Robomimic 환경은 아직 OG 전용이다. |
| 2026-11-26 23:35 | USD 전용 도구 | 실행 가능한 경로가 없는 `export_usd_to_urdf.py` 예제와 OG 암호화 USD 복호화 스크립트를 제거했다 | USD를 만들거나 소비하지 않는다는 사용자 결정에 따른다. 저장소 내부 참조는 없다. |
| 2026-11-26 23:36 | 테스트 진입점 | `tests`, `tests_orig`의 OG 실행 검사를 SAPIEN 장면 생성 검사 또는 저장 장면 렌더로 변경했다 | 전용 환경에서 작은 SAPIEN 장면의 물리 step을 확인했다. 전체 ML 모델 테스트 실행은 별도다. |
| 2026-11-26 23:39 | 데이터 수집기 기반 | 두 패키지의 Robomimic 데이터 수집 래퍼를 SAPIEN 위임 래퍼에 연결하고, 스킬 수집기의 회전 차이 계산을 로컬 변환 함수로 옮겼다 | 쿼터니언 연산은 CPU Torch 텐서로 확인했다. 완전한 데이터 수집 rollout은 로봇 환경 포팅 후 검증해야 한다. |
| 2026-11-26 23:44 | ACDC Step 1 연계 | Step 1의 RGB·깊이·물체 마스크·바닥 기준을 SAPIEN 입력 형식과 SAM3D spec으로 변환하는 어댑터를 추가했다 | 기존 Step 1 예제에서 7개 물체와 카메라 높이 약 0.649 m를 확인했다. 공개 ACDC 진입점에서 Step 1 결과를 지정하면 이 경로를 호출한다. 이 경로의 전체 SAM3D/GS 실행은 아직 별도 검증 전이다. |
| 2026-11-26 23:46 | 새 입력 전체 검증 | 별도 출력 폴더에서 7개 새 SAM3D 에셋, LaMa 배경, 2000회 GS 학습, SAPIEN 물리 안착·9개 시점, 합성까지 성공했다 | `..._sapien_e2e_20261126`에 장면 정보·렌더·배경 메시/GS가 생성됐다. 저장 scene 재로드 렌더와 원본 SAPIEN 렌더의 RGB 평균 절대 오차는 0.0이었다. |
| 2026-11-27 00:22 | 기존 Step 3 장면 생성 | `RealSceneGenerator`, `SimulatedSceneGenerator`, 두 시각화 진입점을 Step 1 마스크→생성 메시→SAPIEN 경로로 옮겼다 | 기존 Step 2의 OmniGibson cousin 모델은 사용하지 않고 SAM3D 자산을 만든다. `step_3_output_info.json`에 `scene_0`과 저장 scene 경로를 기록한다. 현재 여러 후보 장면과 기존 회전 카메라 동영상 기능은 지원하지 않는다. |
| 2026-11-27 00:23 | Step 1 경로 검증 | Step 1 형식으로 변환한 실제 7개 마스크에서 생성 메시를 재사용해 배경 GS·SAPIEN 렌더·합성·scene 재로드를 실행했다 | `/tmp/sapien_step1_scene_probe/call/step_3_output/step_3_output_info.json` 생성, 물체 7개, 배경 7파트, 재로드 RGB 오차 0.0. 새 SAM3D 추론은 이 검증에서 캐시로 생략했다. |
| 2026-11-27 00:24 | 태스크 자산 크기 | `TaskObjectResizing`의 OmniGibson DatasetObject 크기 측정을 생성 OBJ 또는 SAM3D 보고서의 실제 치수로 교체했다 | `resizing=False` 출력과 생성 모델 치수 조회를 확인했다. GPT에 요청하는 resize 실행은 아직 검증 전이다. |
| 2026-11-27 00:29 | 태스크 장면 생성 | 기존 OmniGibson `TaskSceneGenerator`를 SAPIEN 생성 메시의 부모 기준 배치·물리·저장·9시점 GS 합성으로 교체했다 | 우유 메시를 바구니 안에 추가한 8개 물체 장면을 생성했고, 저장 장면 재로드 렌더 RGB 오차 0.0을 확인했다. 입력 태스크 객체에는 생성 OBJ/GLB/NPZ 경로 또는 접근 가능한 모델 에셋이 필요하다. |
| 2026-11-27 00:40 | 로봇 실행 기반 | SAPIEN URDF 로봇 어댑터, 관절 드라이브, EEF 역기구학, 스킬 공통 포즈·궤적 연산, Robomimic 환경을 추가했다 | 다른 작업 공간의 FR3 URDF를 읽기 전용 시험 에셋으로 사용해 9개 관절 로드, 0.2 rad 목표 추종(약 0.194 rad), 관측·상태·행동 API를 확인했다. 이 로봇 에셋은 저장소에 포함하지 않았다. |
| 2026-11-27 00:41 | 전용 환경의 정책 의존성 | 저장소의 `deps/robomimic`을 전용 환경에서 읽고, 기존 로컬 설치의 gymnasium·farama-notifications·termcolor 패키지를 복사했다 | 네트워크 DNS가 없어 pip 설치가 실패했다. `acdc` 환경은 수정하지 않았고, 전용 환경에서 `robomimic`과 `gymnasium` import를 확인했다. |
| 2026-11-27 00:42 | 장면 기하 유틸리티 | 두 패키지의 장면 유틸리티를 생성 메시·SAPIEN 장면 정보 기반 계산으로 교체했다 | 바운딩 박스, 카메라 궤적, 점군 정렬, 바닥 오프셋을 실측 장면 정보로 확인했다. 로봇 스킬별 물체 상호작용은 아직 별도 검증 대상이다. |
| 2026-11-27 00:48 | 조작 기술과 데이터 수집 | 캐비닛 관절 스킬, 물체 이송 스킬, 작업 래퍼, HDF5 수집기를 SAPIEN 환경으로 연결했다 | FR3 관절 목표 추종, 우유를 바구니로 이동시키는 스킬, 성공 판정, 스킬 HDF5 및 데모 HDF5 기록을 실행했다. 물체 이송은 스크립트 기반 포즈 변경이며 접촉 물리 파지까지 검증한 것은 아니다. |
| 2026-11-27 00:54 | 정책 학습·평가 | SAPIEN 데모 HDF5로 BC 1 epoch 학습 후 생성 체크포인트로 평가 rollout을 실행했다 | `/tmp/sapien_train_probe`에 모델, `/tmp/sapien_eval_probe.hdf5`에 2 step 평가 궤적이 저장됐다. 성공 목표가 없는 데모라 성공률 0은 예상값이다. SAPIEN BC 설정은 `digital_cousins/configs/training/bc_sapien.json`에 둔다. |
| 2026-11-27 01:00 | ML 의존성 | 저장소의 GroundingDINO 등 모델 소스와 선택된 기존 로컬 패키지를 전용 환경에 연결했다 | `acdc`는 수정하지 않는다. 기존 FAISS 바이너리가 NumPy 2와 충돌하므로 필요한 L2 검색 API를 Torch 기반 코드로 대체했다. 추출·매칭·태스크 ML 모듈 import를 확인했다. |
| 2026-11-27 01:03 | 요청한 출력 경로 | 원래 `.../libero_twin_scene/07_pick_up_the_milk_and_place_it_in_the_basket`에서 파이프라인을 다시 실행했다 | 7개 메시, 배경 7파트, 9시점, 저장 장면 재로드 MAE 0.0. 기존 에셋과 GS는 캐시되어 이번 재실행은 렌더·합성 단계를 33.54초에 재검증했다. 별도 새 출력에서 2000회 GS 포함 전체 실행은 이전에 완료했다. |
| 2026-11-27 01:08 | 단일 RGB 진입점 | 두 공개 ACDC 진입점에서 Step 1 추출 후 cousin 카탈로그를 거치지 않고 SAM3D 메시·SAPIEN Step 3로 연결했다 | 모델 import까지 확인했고 GPT 키가 없으면 추론 전에 명확한 오류를 낸다. 외부 GPT 키가 없어 새 단일 이미지 전체 실행은 아직 하지 못했다. |
| 2026-11-27 01:12 | Step 1 모델 구동 | 전용 환경에서 DINOv2, GroundingDINO, SAM2를 포함한 `FeatureMatcher()` 초기화에 성공했다 | 기존 체크포인트와 GPU를 사용했다. 실제 이미지의 GPT 기반 추출은 외부 API 키가 없어 아직 실행하지 않았다. |
| 2026-11-27 01:16 | Step 1 추론 세부 검증 | 제공된 RGB 이미지로 DepthAnything 깊이 PNG, PerspectiveFields 카메라 K, GroundingDINO+SAM2 우유 마스크를 실제 추론했다 | `/tmp/sapien_depth_infer.png`와 `/tmp/sapien_seg_infer/milk carton_mask.png`가 생성됐다. GPT를 포함한 Step 1 전체 호출은 여전히 미검증이다. |
| 2026-11-27 01:18 | 공개 ACDC 재검증 | `digital_cousins.pipeline.acdc.ACDC().run(input_path=RGBD_DIR)`를 호출해 원래 결과 폴더까지 실행했다 | `sapien/pipeline_report.json` 반환, 물체 7개·9시점·재로드 MAE 0.0. |
| 2026-11-27 01:24 | Step 2 생성 에셋 계획 | 두 패키지의 기존 OmniGibson 카탈로그 matcher를 Step 1 마스크 기반 SAPIEN 에셋 계획 작성으로 교체했다 | 두 ACDC 진입점의 Step 2 단독 호출로 `step_2_output_info.json` 생성과 반환을 확인했다. 실제 에셋 빌드는 Step 3에서 수행한다. |
| 2026-11-27 01:30 | 태스크 객체 검색·연속 실행 | 기존 카탈로그 탐색을 생성 OBJ/GLB/NPZ 검색으로 교체하고 ACDC Step 6→크기 조정→Step 7 경로를 연결했다 | 실제 Step 1 형식 장면에서 추가 우유 메시를 검색해 바구니 안에 배치하고 9시점 합성까지 성공했다. 결과: `/tmp/sapien_acdc_task_chain_probe/task_scene_generation/sapien/scene_info.json`. 8개 물체의 저장 장면 재로드 RGB 오차도 0.0이다. 새 종류의 태스크 물체는 생성 에셋 경로 또는 자산 디렉터리가 필요하다. |
| 2026-11-27 01:34 | 기존 물체 태스크 | 태스크 대상이 이미 원래 장면에 있으면 시작 포즈를 유지하고 해당 물체를 태스크 메타데이터에 기록한다 | 우유를 바구니에 넣는 과제를 기존 7개 물체 그대로 재생성해 9시점 합성을 확인했다. 목표 포즈로 미리 옮기지 않는다. |
| 2026-11-27 | 공개 ACDC 실행 환경 | RGB-D 및 Step 1 결과를 처리하는 SAPIEN 하위 프로세스는 `SAPIEN_PYTHON` 또는 전용 `airlab_sapien/bin/python`으로 실행한다 | `acdc`에서 ACDC를 호출해도 `bgsplat` 기본 Python으로 잘못 넘어가지 않게 venv Python 심볼릭 링크 경로를 유지한다. 실제 `acdc` 호출에서 7개 물체·9시점·배경 7파트·재로드 MAE 0.0을 확인했다. |
| 2026-11-27 | 환경 클래스의 정식 경로 | 캐비닛 및 물체 이송 환경 구현을 `our_method.envs.sapien`에 두고 패키지 공개 이름도 이 경로를 사용한다 | 이전 `envs.omnigibson` 경로는 기존 호출자용 얇은 import 별칭으로 유지한다. 새 공개 경로와 별칭이 같은 SAPIEN 클래스를 가리키는지 확인했다. |
| 2026-11-27 | 남은 테스트 진입점 | `our_models_real_scene_generation.py`와 `our_models_task_generation.py`를 SAPIEN 장면·태스크 실행 CLI로 교체한다 | 실제 예제 입력에서 장면 파이프라인 보고서와 우유·바구니 태스크 장면 생성을 각각 확인했다. 저장소 Python 소스의 OmniGibson/Isaac import는 0개다. |
| 2026-11-27 | 설치 스크립트 | 루트 `install.sh`의 OmniGibson clone/install을 제거하고 전용 SAPIEN 환경 설치 스크립트로 연결한다 | `PIP_NO_INDEX=1 ./install.sh`로 기존 전용 환경에서 SAPIEN 3.0.0b1과 GS 패키지 import까지 확인했다. `acdc` 환경은 삭제하거나 변경하지 않았다. |

## 단계와 완료 조건

1. 기존 별도 저장소에 있는 실행 파일과 의존 모듈을 이 저장소로 가져온다. 모든 실행 경로가 이 저장소를 사용해야 한다.
2. SAM3D 빌더의 USD 생성과 OG 렌더를 SAPIEN용 메시·충돌체·미리보기로 교체한다.
3. 입력의 객체 위치에 생성 에셋을 대응시키고 SAPIEN에 배치해 장면 정보를 저장한다.
4. 물체 레이어 렌더를 SAPIEN으로 교체하고 기존 배경 inpaint/3DGS/합성 단계를 연결한다.
5. 입력에서 전체 실행하여 `scene_info.json`, 렌더 이미지, 배경 GS, 합성 이미지, 배경 메시가 실제로 생기는지 확인한다.
6. 실행 경로에 OmniGibson/Isaac import가 없는지 검사하고 남은 레거시 코드 범위를 기록한다.

## 현재 확인된 상태

- 입력 범위: 같은 네 파일(`scene_info.json`, `camera_info.json`, `camera_depth.npy`, `camera_rgb.png`)을 가진 LIBERO 형식 장면을 대상으로 한다. **같은 파일 형식이면 어떤 장면이든 성공한다고 검증된 것은 아니다.** 현재 마스크 초기화는 바닥을 `z=0` 평면으로 보고 깊이에서 분리된 전경 성분을 물체 포즈에 대응시킨다. 물체가 겹치거나 가려져 전경 성분이 합쳐진 경우, 바닥/카메라 가정이 다른 경우, 원격 SAM3D가 실패한 경우에는 장면 생성이 중단될 수 있다.
- `run_sapien_milk.sh`가 새 `run_sapien_pipeline.py`를 호출한다. 기존 산출물을 재사용해 7개 에셋, 9개 시점 레이어, GS 배경, 합성 이미지, 배경 메시 생성에 성공했다. 장면 7개 물체 모두 `sam3d_mesh`이며 배경 메시 7개 파트를 SAPIEN 렌더에 표시했다.
- 새 출력 폴더에서도 처음부터 끝까지 성공했다. `..._sapien_fresh_probe/sapien/pipeline_report.json` 참조. 합성 비교 이미지를 육안 확인했다.
- 정식 2000회 GS 설정의 새 출력은 `our_method_test/libero_twin_scene/07_pick_up_the_milk_and_place_it_in_the_basket_sapien_e2e_20261126`이다. 7개 SAM3D 메시, 배경 메시 7파트, 물리 안착, 9개 시점, 합성이 확인됐다. 저장된 장면을 별도 프로세스에서 재로드하여 렌더 픽셀 오차 0.0을 확인했다. 마지막 보고서는 캐시된 재검증 실행으로 갱신되어 `stages_run`에는 재실행한 단계만 표시된다.
- `run_libero_milk.sh`는 SAPIEN 실행 스크립트로 연결했다. 이전 프로세스가 종료된 뒤 교체했으며 새 실행 경로에서 `acdc`를 사용하지 않는다.
- 원래 요청한 출력 폴더에도 `sapien/scene_info.json`, `sapien/scene.png`, `sapien/composite/composite_input.png`, `sapien/pipeline_report.json`이 있다.
- 단일 RGB 이미지 기반 Step 1은 모델 초기화와 마스크·깊이·카메라 각각의 실제 추론을 확인했다. GPT API 호출을 포함한 새 이미지 전체 실행은 아직 미검증이다.
- 태스크 객체 검색은 기존 장면 에셋 풀 또는 사용자가 제공한 생성 OBJ/GLB/NPZ를 사용한다. 장면에 없고 에셋도 없는 새 종류의 물체는 추가 에셋 생성이 필요하다.

## 저장소 전체 포팅 현황

최초 `rg` 전수 조사 기준 OmniGibson/Isaac 문자열이 포함된 Python 파일은 48개였다. 현재 저장소 Python 소스의 실행 가능한 OmniGibson/Isaac import는 0개다. 공개 ACDC 입력 경로, Step 1 어댑터, Step 2 생성 에셋 계획, 장면·태스크 생성, 태스크 에셋 검색·배치, 장면 로더, 로봇 스킬·환경·데모 수집, 정책 학습·평가의 SAPIEN 경로를 실행했다. `acdc` Python에서 공개 ACDC를 호출한 뒤 실제 SAPIEN 하위 프로세스가 전용 환경에서 끝까지 수행되는 것도 재검증했다. 단일 RGB의 GPT 포함 전체 실행은 API 키가 없어 미검증이며, 물리 접촉 파지도 별도 정확도 검증이 필요하다. 제공된 LIBERO RGB-D 예제의 전체 장면 생성은 완료했다.

### 전체 완료 기준

1. 저장소의 모든 실행 가능한 Python 파일을 검사했을 때 OmniGibson/Isaac import가 0개여야 한다. import 제거만으로 완료 처리하지 않고 기존 기능의 SAPIEN 대체를 확인한다. 현재 두 테스트 진입점까지 교체해 정규식 기반 import 전수 검색에서 0개다.
2. 단일 RGB 이미지 기반 ACDC의 추출·매칭 결과가 SAPIEN 메시 장면으로 이어져야 한다. 현재 Step 1 결과를 SAPIEN 입력으로 변환하는 어댑터가 준비됐고, 제공된 LIBERO RGB-D 입력 경로는 별도로 작동한다. 단일 RGB에서 Step 1을 새 환경에서 실행하는 경로는 미검증이다.
3. 로봇 환경, 조작 기술, 데모 수집, 정책 학습·평가에 SAPIEN 로봇 모델과 카메라/관절 제어 API를 연결하고 실제 rollout으로 검증한다. FR3 URDF는 현재 외부 경로를 읽기 전용으로 사용했으며 저장소에는 로봇 에셋이 없다. 물리 접촉 파지의 정확도는 검증되지 않았다.
4. 전용 환경에서 입력부터 배경 GS, 물리 안착, 렌더·레이어·합성, 저장 장면 재로드까지 새 출력 폴더로 통과해야 한다.

## 2026-11-27 01:47 KST: 원본 입력부터 Step 1~7 실행

사용자 재확인에 따라 `scene_info.json`은 입력 필수 항목에서 제외했다. `camera_rgb.png`, `camera_depth.npy`, `camera_info.json`만 있는 폴더를 공개 `ACDC.run`에 넣으면 `run_full_sapien.py`가 Step 1 추출부터 시작한다. `--run-task` 또는 공개 진입점의 Step 4~7 선택 시 태스크 장면 생성까지 실행한다. 이전 밀크 장면 결과는 사용자가 삭제했으며 새 검증에 재사용하지 않는다. 와인 예제는 원본 입력에서 Step 1 추출과 Step 2 에셋 계획을 통과했고 Step 3의 새 SAM3D 메시를 생성 중이다. Step 3~7 완료 여부는 최종 보고서가 실제 생성된 뒤 갱신한다.

Step 1은 원본 깊이 NPY와 카메라 내부 파라미터를 사용하도록 변경했다. 기존 벽 마운트 분류의 벽 이미지 누락 오류가 발생해, 생성 메시와 SAPIEN 위치 배치에 쓰이지 않는 마운트 추론을 비활성화했다. 저장소 코드 정적 검색에서 실행 가능한 `omnigibson`, `omni`, `carb`, `isaac` import는 0건이며, 전용 환경에서 `sapien`은 있고 `omnigibson`/`omni`/`carb`는 없다. 이 검사는 실행 경로의 의존성 점검이며 모든 예제의 기능 검증을 대신하지 않는다.

## 2026-11-27 02:00 KST: 남은 실행 경로 정리

공개 `ACDC.run`이 외부 입력 폴더를 받아도 기본 출력을 이 저장소의 `our_method_test/libero_twin_scene/<입력명>`에 쓰도록 변경했다. 단일 이미지 경로도 SAPIEN 전용 Python에서 장면 생성 하위 단계를 실행한다. `run_sapien_milk.sh`는 원본 입력부터 Step 1~7을 호출하고, 와인 재실행용 `run_sapien_wine.sh`를 추가했다.

태스크 추론에서 장면에 없는 새 물체를 요구하면 Step 6이 SAPIEN용 절차 생성 메시를 만들어 Step 7로 넘긴다. 부모 물체 이름은 유일한 장면 물체와 매칭하고, 새 부모와 자식은 의존 순서대로 배치한다. 이는 미지의 물체에 대한 기본 형상이며 의미에 맞는 고품질 에셋을 보장하지 않는다. 별도의 RoboGen/PyBullet 브리지는 SAPIEN 태스크 장면 생성기로 대체되어 오래된 실행 스크립트를 제거했다. Robomimic 환경 등록 파일은 `env_sapien.py`로 옮겼고, 중복된 `envs/omnigibson` 호환 파일은 제거했다. 실제 SAPIEN 환경 클래스 선택을 확인했다.

## 2026-11-27 02:36 KST: 와인 원본 입력 전체 실행 완료

`02_put_the_wine_bottle_on_top_of_the_cabinet`의 원본 `camera_rgb.png`, `camera_depth.npy`, `camera_info.json`만 복사한 새 출력에서 `run_full_sapien.py --run-task`가 종료 코드 0으로 완료됐다. Step 1·2·3·4+5·6·7 파일 경로는 `our_method_test/libero_twin_scene/02_put_the_wine_bottle_on_top_of_the_cabinet/sapien_full_pipeline_report.json`에 있다. Step 3 보고서는 SAPIEN 물체 11개, 배경 메시 9파트, 9시점, 물리 안착, 저장 장면 재로드 RGB MAE 0.0을 기록했다. `inputs/`에는 원본 세 파일만 있고 `scene_info.json`을 입력으로 복사하거나 이전 OmniGibson 출력에서 가져오지 않았다. 렌더는 생성됐지만 일부 저신뢰 검출이 포함돼 시각 품질은 별도 개선 대상이다.

다음 검증은 사용자가 삭제한 밀크 결과를 원본 입력부터 Step 1~7로 새로 생성하는 것이다. 이 실행을 시작했다.

## 2026-11-27 02:58 KST: 밀크 검증과 공개 진입점 보완

원본 세 파일만 복사한 밀크 Step 1·2가 완료됐고 Step 3의 SAM3D 7개 메시 생성과 정렬이 진행 중이다. 현재 결과를 최종 완료로 표시하지 않는다. 공개 `ACDC.run(input_path=<RGB-D 폴더>)`는 별도 단계 플래그가 없어도 Step 1~7을 실행한다. 재실행 시 Step 3 결과 보고서가 있으면 해당 계산을 건너뛰며, 태스크 추론에는 검출 ID와 재분류된 물체 이름을 함께 제공한다. Step 6은 부모 이름이 재분류 이름과 일치하면 장면의 실제 물체 ID로 연결한다. 정적 점검에서 실행 가능한 Python 소스의 OmniGibson·Isaac import는 0건이고 `compileall`, `git diff --check`가 통과했다.

## 2026-11-27 03:03 KST: 밀크 원본 입력 전체 실행 완료

`07_pick_up_the_milk_and_place_it_in_the_basket`에 대해 `run_full_sapien.py --run-task`가 종료 코드 0으로 완료됐다. `our_method_test/libero_twin_scene/07_pick_up_the_milk_and_place_it_in_the_basket/sapien_full_pipeline_report.json`에 Step 1·2·3·4+5·6·7 경로가 모두 기록됐다. 초기 입력은 RGB·깊이·카메라 정보 세 파일이며, `camera_rgb_resize.png`는 Step 1이 내부에서 생성했다. Step 3 보고서는 SAPIEN 물체 7개, 배경 메시 7파트, 9시점, 물리 안착, 저장 장면 재로드 RGB MAE 0.0을 기록했다. 태스크 장면도 SAPIEN에 7개 물체를 보존해 생성했다. GPT는 우유와 바구니가 이미 장면에 존재한다고 판단하여 새 태스크 물체를 추가하지 않았다. 와인과 밀크 두 입력에서 전체 단계가 완료됐지만 같은 형식의 모든 장면에 대한 성공 보장은 아니다. 최종 정적 점검에서 OmniGibson·Isaac import 0건, `compileall` 및 `git diff --check` 통과.

## 2026-11-27: 바닥·배경 렌더 수정과 범위 결정

사용자가 로봇 접촉 동작은 다른 세션에서 처리한다고 지정했다. 이번 작업의 완료 범위는 입력부터 Step 1~7의 SAPIEN 장면·정보·배경 생성과 렌더다.

입력 사진과 배경 레이어를 픽셀로 비교한 결과, 마스크 밖 배경은 원본과 정확히 같았다. 그러나 SAPIEN `scene.png`에서는 기본 충돌 바닥과 배경 텍스처 메시가 같은 높이에 겹쳐 깊이 경쟁 줄무늬가 생겼다. 렌더 없는 충돌 상자로 바닥을 대체하고, 배경 메시에는 원본 색을 그대로 보여주는 발광 텍스처를 적용했다. 밀크의 비마스크 배경과 새 SAPIEN 렌더 차이는 평균 약 1.6/255였다. 와인·밀크 Step 3 및 Step 7 장면을 새 코드로 다시 렌더했고 두 Step 3 장면의 저장 후 재로드 RGB MAE는 모두 0.0이었다. 물체 자체의 모양·글자·색 차이는 SAM3D의 단일 이미지 재구성 오차가 남아 있다.
