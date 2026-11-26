# 기존 씬의 F1 / F2 / F3 / F5 Augmentation

## 실패 판별 JSON 배치 입력

현재 `augmentation_milk_failed.yaml`의 `single_scene: true`는 항목당 **최종 씬 1개**를 만드는 전달용 실행이다.
F1은 각 태스크 물체의 cousin 에셋 **1개**, F2는 기존 USD 메시·스케일·Pose를 그대로 유지한 **텍스처 색상 전이**다.
F1/F2의 태스크 물체는 직접 조작하는 물체와 목적지 모두 포함한다 (milk 태스크: 우유 팩 + 바구니).
F1은 GPT First Scene에서 분할한 물체의 context/cutout/crop을 생성 입력으로 사용한다.
해당 참조의 형상·구조·외관을 따르는 cousin 이미지를 만든 뒤 SAM3D로 재구성해 기존 씬의 에셋을 교체한다.
원본 씬의 다른 디자인을 섞거나 참조와 다른 형상을 임의로 추가하지 않는다. 배치 pose와 목표 크기는 기존 씬을 유지한다.
F2는 로고·글자·패턴의 공간적 명암을 남기면서 참조 색조를 강하게 적용하고, 최종 렌더의 분할 픽셀로 보정한다.
단색으로 텍스처 전체를 덮어쓰거나 F2에서 SAM3D로 형상을 다시 만들지 않는다.

결과는 실험 폴더의 `augmentation_top1/000_물체변경/`, `001_물체색상/`, … 아래에 저장한다.
각 폴더에 원본 `first.png`, 판별 항목 그대로의 `prediction.json`, 로드 가능한 `scene.json`/`load_scene.py`,
`preview.png` (왼쪽 GPT 첫 이미지 / 오른쪽 실제 생성 씬), 새 최종 렌더·배경 합성·orbit 프레임/영상·asset previews·ZIP을 둔다.
변경하지 않은 에셋은 원본을 참조하며, ZIP은 필요한 실제 에셋을 포함한다. LIBERO.json은 원본 그대로 복사한다.
아래의 후보 3개 설명은 `single_scene`을 쓰지 않는 이전 실험 경로에만 해당한다.

`configs/augmentation_milk_failed.yaml`은 `top1_simple.json`과 기존 milk 씬을 연결한 ON 설정이다.
이 설정은 물체 변경, 물체 색상, 물체 위치·자세, 배경 텍스처 **네 가지 의미만** 받는다.
입력 JSON의 `추론 축`을 사용하며, `GT 축`과 rollout 폴더 이름/`scene_spec.json`/상태 파일은 읽지 않는다.
`F4 배경 텍스처`는 내부 `F5`로 매핑한다. 번호만 주어진 값이나 다른 요인(로봇/조명/해당 없음)은 중단한다.

API/모델/원격 실행 없는 계획 확인:

```bash
/home/yeocy/Downloads/myanaconda/envs/acdc/bin/python our_method_test/augment_scene.py \
  --config our_method_test/configs/augmentation_milk_failed.yaml --dry-run \
  --plan-out experiments/libero_object_milk_scene07_pi05_eval/exp1_batch01/augmentation_top1_plan.json
```

연결된 배치 실행 (`OPENAI_API_KEY`, SAM3/SAM3D 원격 환경, UniDepth 및 Isaac 환경 필요):

```bash
/home/yeocy/Downloads/myanaconda/envs/acdc/bin/python our_method_test/augment_scene.py \
  --config our_method_test/configs/augmentation_milk_failed.yaml
```

`--predictions <다른 JSON>`으로 입력을 바꾸거나 `--indices 0 17 24`로 0부터 시작하는 행을 선택한다.
각 행의 `이미지` 파일을 실제로 읽어 사용한다. 전체 입력 파일의 경로·의미를 먼저 검증하고 작업을 시작한다.
입력 이미지 내용이 바뀌면 별도 작업/캐시로 분리한다. 원본 참조 이미지와 원본 씬은 수정하지 않는다.

- 물체 변경/색상/Pose: 원본 씬에서 태스크 물체 ID를 정하고, 원본 ID 주석 이미지와 실패 이미지를 비교해
  대상 인스턴스를 대응시킨 뒤 기존 SAM3 경로로 실패 이미지의 물체를 분할한다. 대응/분할 실패 시 원본으로
  조용히 대체하지 않고 해당 행을 실패로 기록한다.
- F1: GPT First Scene의 분할 결과로 context/cutout/crop 입력 전부를 만들고, 그 물체를 따르는 cousin을 재생성한다.
  생성 이미지와 alpha mask로 SAM3D를 실행한 후 기존 씬의 태스크 에셋을 교체한다.
- F2: 같은 크롭을 색상 참조로 보낸다. 형태는 기존 물체를 유지하도록 별도 조건을 사용한다.
  SAM3D 크기 측정은 원본 마스크·GT Depth를 계속 사용한다.
- F3: 실패 RGB에서 Depth를 추론하고, 실패 물체 마스크를 뺀 작업면 대응 픽셀로 GT 스케일을 맞춘다.
  분할된 표면 점군 중심의 원본→실패 이미지 XY 변위로 초기 위치를 정한다.
  보정된 추정 Depth 점군과 기존 재구성 메시를 정합해 바닥 수직축(world z) yaw를 전 범위 탐색한다.
  실루엣·깊이·양방향 점군 거리와 텍스처로 후보를 비교하며, VLM yaw는 사용하지 않는다.
  에셋 크기·높이·기존 기울기는 유지하고 XY 보정만 작은 범위로 허용한다. 경계·AABB 검사에서 yaw를 임의로 흔들지 않는다.
  `depth_yaw_registration.json`에 각도, 후보, 정합 비용과 대칭/앞뒤 모호성을 기록한다.
  위치와 yaw는 **RGB에서 얻은 근사 추정**이다. GT 물체 상태를 가져오는 방식이 아니며, 정확한 6D pose 보장은 없다.
- 배경: 실패 RGB를 보고 표면 외관 조건 3개를 추출하고, 이미지 편집에도 실패 이미지를 두 번째 참조로 보낸다.
  로봇과 물체는 빈 배경 레이어에 복사하지 않도록 요청한다.

26개 행은 내부 F1 4개/F2 13개/F3 7개/F5 2개다. 기본값으로 각 행이 씬 3개를 만들므로 모두 성공하면 78개다.
`augmentation_top1/<행별 ID>/<요인>/<해시>/manifest.json`에 결과를 저장하고,
`augmentation_top1/batch_manifest.json`에 행별 성공/실패를 기록한다. 한 행이 실패해도 나머지는 실행하고,
실패가 하나라도 남으면 CLI는 종료 코드 1을 반환한다. JSON은 참조 이미지와 씬/에셋 생성 입력이며,
실제 생성·시뮬레이터 렌더·결과물 검수까지 성공했음을 뜻하지 않는다.

씬 생성과 별도로 실행한다. 원본 `scene_0_info.json`, Step 1 검출·마스크, depth/camera 정보,
원본 SAM3D 풀을 재사용한다. 추출·매칭·씬 배치 단계를 다시 실행하지 않는다.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
/home/yeocy/Downloads/myanaconda/envs/acdc/bin/python our_method_test/augment_scene.py \
  --config our_method_test/configs/augmentation_milk.yaml
```

`OPENAI_API_KEY`는 환경변수로 설정한다. 기존 SAM3D 빌더와 동일한 Isaac/원격 SAM3D 실행 환경이 필요하다.
설정의 상대경로는 YAML 폴더 기준이다.

- `augmentation.enabled: false` (기본): 입력을 읽거나 출력 폴더를 만들지 않으며, API/서버 작업도 하지 않는다.
- `enabled: true`: 기존 씬의 객체 ID에 대해 GPT가 태스크 문장과 검출 박스 이미지로 역할을 판단한다.
  `selection.roles`의 기본값은 `[manipulated, target]`: 조작 물체와 목적지 모두 포함하고 방해 물체는 제외한다.
  조작 물체만 바꾸려면 `[manipulated]`를 사용한다. 결과와 근거는 `task_objects.json`에 저장한다.
- `factor: F1`: 참조 물체의 형태·실루엣·구조·외관을 보존한 유사 물체를 재생성한다.
  색상은 원본에 가깝게 유지하도록 요청한다.
- `factor: F2`: 같은 물체의 형태·부품·비율·무늬를 유지하며 주된 색상만 바꾸도록 요청한다.

각 선택 물체에 대해 GPT 이미지 후보 **정확히 3개**를 만들고 모든 후보를 SAM3D → USD로 생성한다.
후보 번호별로 씬 복사본 **3개**를 만든다. 예: 우유 팩과 바구니를 선택하면 에셋은 6개,
씬 0에는 각 물체의 후보 0, 씬 1에는 후보 1, 씬 2에는 후보 2를 사용한다. 3×3 조합은 생성하지 않는다.

복사본에서는 선택 물체의 `category`, `model`, `scale`만 교체한다. 스케일은 후보 메시의 크기를
원본 `bbox_extent`에 맞춘 값이다. `tf_from_cam`은 그대로 유지하며, 비대상 물체·카메라·로봇·배경 정보와
씬 그래프도 보존한다. 충돌 해결, 중력 안착, 자세 보정은 실행하지 않는다.

출력은 `<output_dir>/<F1 또는 F2>/<입력설정 해시>/` 아래에 저장한다.

- `task_objects.json`, `task_objects.png`: 기존 객체 ID별 태스크 역할 판단
- `generation/gpt_image/`: 후보 이미지와 선택 기록
- `generated_pool/`: 모든 후보 USD 및 `sam3d_assets.json`
- `asset_pool/`: 원본 에셋과 후보 에셋을 symlink로 연결한 통합 풀
- `scene_0_info.json` ~ `scene_2_info.json`: 에셋을 교체한 씬 복사본
- `manifest.json`: 원본 씬, 변경 대상, 출력 씬·풀 경로

원본 파일과 에셋은 수정하지 않는다. 통합 풀은 원본 풀과 후보 풀을 참조하므로, 셋을 함께 보관한다.
씬 복사본의 `asset_pool_root`를 `RealSceneGenerator.load_cousin_scene`와 `physics_settle.load_scene`가
읽어 에셋 풀을 등록한다. 별도 렌더러를 사용하면 manifest의 풀 경로를 전달한다.

현재 지원 입력은 기존 Step 1 검출 ID와 객체 ID가 일치하는 SAM3D 생성 씬이다.
GPT 이미지는 원본 Step 1 사진·마스크를 참조한다. 원본 풀에는 씬의 모든 물체 USD가 있어야 한다.
F2는 생성 조건으로 색상 변형을 구분한다. GPT 편집과 SAM3D 재복원은 확률적이므로 **정점 수준의 동일 형상이나
후보 간 색상 다양성을 보장하지 않는다**. 실제 결과 검수가 필요하다. 물리적 접촉·그릇 내부 여유도
에셋 교체 뒤 달라질 수 있으며, 이 파이프라인은 원본 자세를 지키기 위해 자동 재배치하지 않는다.
F4 로봇 초기 상태와 F6 조명 밝기는 아직 지원하지 않는다.

## F3: 같은 시점의 Depth 보정과 Pose 변경

`factor: F3`를 선택한다. `pose.depth.same_view: true`는 GT Depth와 RGB가 동일한 카메라 시점·화각임을
뜻한다. `prediction`에 float `.npy` 추정 Depth를 주거나, null이면 기존 UniDepthV2 모델로 RGB에서
원시 float Depth를 추론한다. 정규화된 시각화 PNG나 inverse depth는 입력하지 않는다.

작업면 마스크 안의 유효 대응 픽셀에서 `GT / 추정 Depth` 비율을 강건하게 추정하고, 추정 Depth에 배율을
적용한다. GT 단위는 미터, 카메라 평면까지의 z-depth다. 결과는 `depth_calibrated.npy`와
`depth_calibration.json`에 저장한다. **기존 씬/에셋은 이미 GT로 크기가 맞춰져 있으므로 다시 스케일링하지 않는다.**
GT 작업면 점군을 기존 씬의 카메라 좌표계로 변환해 허용 배치 영역을 얻는다. 기존 에셋 풀의 로컬 크기와
기존 scale을 사용하며, SAM3D/이미지 재생성 없이 선택한 태스크 물체의 초기 Pose만 바꾼다.

기본값은 씬 3개, XY 이동 3~10cm, 월드 수직축 회전 -30~30도다. 높이와 물체 기울기는 유지한다.
카메라·로봇·비대상 물체·에셋·스케일은 보존한다. 작업면의 가시 영역 convex hull과 물체 간 AABB를 검사해
경계 이탈·경계 상자 중첩을 제외한다. 이는 메시 수준의 물리 충돌/로봇 도달 가능성/태스크 성공 검증은 아니다.
그릇 안 물체, 벽 부착, 다른 물체 위에 놓인 물체, 자식 물체가 얹힌 물체는 그룹 처리가 필요하므로 현재 중단한다.
가려진 작업면 경계를 정확히 복원하지는 못하므로, 이 영역 검사는 가시 지지면을 근거로 한 보수적 근사다.

## F5: 변경된 배경 생성

`factor: F5`와 `background.source_dir`를 지정한다. 기존 `background_rgb.png`는 물체/로봇을 제거한
빈 배경이어야 하며, `background_depth.npy`와 같은 해상도의 동일 시점 데이터여야 한다.
세 개의 `background.prompts`에 새로운 테이블·바닥·벽 표면 텍스처 조건을 적는다.

기존 `background_layer.inpaint` 생성 코드를 재사용해 배경 이미지를 새로 생성한다. 물체/로봇 에셋이나
Pose는 변경하지 않으며, 기존 배경 Depth를 그대로 복사해 `background_mesh.grid_mesh`로 새 텍스처 메시를
만든다. `background_<i>/` 폴더의 RGB/Depth, `mesh/parts.npz`와 `tex_input.png`를 씬 복사본의
`background_dir`, `background_mesh_dir`로 연결한다. 씬 로더가 이 메시를 실제로 추가한다.

이 경로는 입력 카메라 시점용 배경 메시를 만든다. 새로운 시점의 GS 학습/가려진 배경 완성은 실행하지 않는다.
배경 생성에 기하 경계와 조명을 유지하도록 요청하지만, 생성 모델이 이미지상의 경계를 정확히 보존하는지는
결과를 확인해야 한다. 생성된 배경 이미지는 물체를 다시 그린 전체 씬 이미지가 아니다.

원본 task/input 폴더를 그대로 사용하며, 새 씬을 확인하려면 기존 뷰어에 `--scene_info`로
manifest의 씬 경로를 넘긴다. `view_twin_bg.py --task_dir <원본 task_dir> --input_dir <원본 inputs_dir>
--scene_info <생성된 scene_0_info.json>` 형식이다. F5는 생성된 배경, F3는 원본 배경을 사용한다.

CPU 검증 (API/원격 작업 없음):

```bash
/home/yeocy/Downloads/myanaconda/envs/acdc/bin/python tests/test_scene_augmentation.py
/home/yeocy/Downloads/myanaconda/envs/acdc/bin/python tests/test_sam3d_gpt_candidates.py
/home/yeocy/Downloads/myanaconda/envs/acdc/bin/python tests/test_pose_background_augmentation.py
```
