# LIBERO 입력 → SAPIEN 전체 생성

## 실행

```bash
bash our_method_test/run_sapien_milk.sh
```

다른 입력과 출력은 다음처럼 지정한다.

```bash
/home/yeocy/Downloads/myanaconda/envs/airlab_sapien/bin/python \
  our_method_test/run_full_sapien.py --input INPUT_DIR --output OUTPUT_DIR --run-task
```

원본 입력 폴더에는 `camera_info.json`, `camera_depth.npy`, `camera_rgb.png`가 필요하다. `scene_info.json`은 필요하지 않다. Step 1은 입력 RGB, 깊이와 카메라 내부 파라미터에서 물체를 추출한다. GPT 호출용 `OPENAI_API_KEY`와 모델 체크포인트가 필요하다. Step 2는 검출 물체별 생성 에셋 계획을 만들고, Step 3에서 SAM3D 메시·배경 GS·SAPIEN 장면과 렌더를 생성한다. `--run-task`는 Step 4~7의 태스크 물체 추론·에셋 검색·SAPIEN 태스크 장면까지 실행한다.

이미 `scene_info.json`과 물체 포즈가 있는 입력으로 장면만 재생성하려면 저수준 도구 `run_sapien_pipeline.py`를 직접 호출할 수 있다. 이 경로는 Step 1~7 전체 검증을 의미하지 않는다.

기존 ACDC Step 1 결과 파일이 있다면 `our_method_test/step1_to_sapien_input.py --step1 STEP1_JSON --input NEW_INPUT_DIR --output OUTPUT_DIR`로 같은 입력 형식과 SAM3D spec을 만들 수 있다. `our_method.pipeline.ACDC.run(step_1_output_path=..., run_step_3=True, run_step_1=False)`도 변환과 전체 SAPIEN 파이프라인을 호출한다. 이 경로는 실제 7개 물체의 Step 1 형식 마스크, 배경 GS, SAPIEN 장면과 합성까지 검증했다. 단일 RGB 이미지에서 Step 1을 새로 추론하려면 GPT API 키와 모델 체크포인트가 필요하다.

## 환경과 경계

- 실행 Python: `/home/yeocy/Downloads/myanaconda/envs/airlab_sapien/bin/python`. `bgsplat`의 패키지를 읽는 별도 venv이며 SAPIEN 3.0.0b1, Open3D, Trimesh가 설치되어 있다. OmniGibson은 이 환경에 없다.
- `acdc` 환경은 그대로 둔다. 새 실행 스크립트는 사용하지 않는다.
- 로컬 실행 단계: 입력 마스크 추출 → 메시 크기 조정과 텍스처 생성 → SAPIEN 에셋 렌더 → 배경 LaMa 보간 → gsplat 학습 → 배경 메시 → SAPIEN 장면/레이어 렌더 → 합성.
- SAM3D 추론만 외부 `sam3d_from_mask.sh`에 의존한다. 기본 경로는 `/home/yeocy/robotics/Kist/Kist/SAM3D/sam3d_from_mask.sh`이고 `SAM3D_FROM_MASK` 환경변수로 바꿀 수 있다. 로컬과 원격은 PNG 이미지, NPY 마스크, GLB 메시를 주고받는다.
- `--inpaint-model lama`가 기본값이라 배경 생성에 외부 이미지 API를 사용하지 않는다. `--gs-iters`로 GS 반복 횟수를 조정한다.

## 출력

전체 경로의 상태는 `OUTPUT_DIR/sapien_full_pipeline_report.json`에 기록된다. Step 3 장면은 `OUTPUT_DIR/step_3_output/scene_0/sapien/scene_info.json`, 태스크 장면은 `OUTPUT_DIR/task_scene_generation/sapien/scene_info.json`이다. Step 3 폴더 안의 `sapien/scene.png`, `layers/*.npz`, `composite/composite_input.png`, `pipeline_report.json`과 `background/gs/background_gs.ply`, `background/gs/mesh/parts.npz`가 렌더·배경 결과다. `sam3d_pool/_build/*.npz`가 생성 에셋이며 SAPIEN용 OBJ/MTL/PNG는 `sapien/meshes/`에 저장된다. `scene.png`는 배경 메시를 포함한 SAPIEN 직접 렌더이고, `composite/composite_input.png`는 배경 GS와 물체 레이어를 합친 이미지다.

`scene_info.json`은 장면 재구성의 진입점이다. 아래 명령은 저장된 물체 포즈, 생성 메시와 카메라 정보를 사용해 SAPIEN 장면을 다시 만들고 `scene_reloaded.png`를 렌더한다. 원본 입력 폴더를 다시 읽지 않는다.

```bash
/home/yeocy/Downloads/myanaconda/envs/airlab_sapien/bin/python \
  our_method/scripts/load_scene.py --scene_info_path OUTPUT_DIR/step_3_output/scene_0/sapien/scene_info.json
```

기존 예제 출력에서 재로드를 실행해 7개 개체를 확인했고, `scene.png`와 `scene_reloaded.png`의 RGB 평균 절대 차이는 0이었다.

## 현재 구현 한계

에셋은 SAPIEN의 동적 강체로 배치한 뒤 240 step(1초) 물리 안착을 수행한다. 충돌체는 물체의 축 정렬 상자여서 오목한 바구니 내부와 정밀 접촉은 아직 근사한다. 배경 메시는 SAPIEN Scene에 정적 시각 개체로 로드된다. GS는 별도 합성에도 사용한다. 단일 RGB-D 사진으로 가려진 면은 LaMa와 GS가 추정하므로, 원본에 보이지 않은 표면의 질감은 정확하게 복원되지 않는다. SAM3D 물체 메시·글자·색에도 단일 시점 재구성 오차가 남는다. 로봇 물리 접촉 동작은 사용자 지시에 따라 별도 세션에서 다룬다.
