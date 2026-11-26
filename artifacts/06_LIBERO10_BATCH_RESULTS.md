# 섹션 6: LIBERO-10 배치 결과와 실패 원인 (관절 없는 7개 태스크)

> 2026-10-10 첫 실행: SAM3D 생성 모드(Step 1 → 1.5 → 2 → 3) + 로봇 배치를 **코드/설정 수정 없이** 끝까지 돌린 결과.
> 2026-10-11: 아래 4절의 수정을 넣고 00, 01, 05 를 다시 생성했다. 현재 상태는 2절 표, 수정 내역은 4절.
> 설계 배경은 [05_SAM3D_ASSET_ALIGNMENT.md](05_SAM3D_ASSET_ALIGNMENT.md) 를 본다.

## 1. 실행 정보

| 항목 | 값 |
|---|---|
| 실행 | `our_method_test/run_libero10_batch.sh 0 1 5 6 7 8 4` |
| config | `configs/libero10_NN.yaml` (SAM3D 생성 모드, `gpus: auto` = 원격 서버의 빈 GPU 1개만 사용) |
| 입력 | `inputs_libero_10/NN_*/` (`extract_libero10_inputs.py`: 로봇 제거 입력, SAM3D 2048px, `robot_pose.json`, 로봇 포함 사진) |
| 결과 | `libero_10_sam3d/NN_*/` (씬 `step_3_output/scene_0/`, `task_info.json`, `robot_extrinsic/compare.png`) |
| 로그 | `libero_10_sam3d/logs/NN.log`, `batch.log` |
| 비교 그림 | `libero_10_sam3d/compare_all.png` (7개 전부. 실패 태스크는 원본 + FAILED + 에러 줄) |

제외한 태스크: 02(스토브 켜기), 03(서랍 닫기), 09(전자레인지 닫기). 관절이 필요하다.

## 2. 결과 요약 (2026-10-11 현재)

| 태스크 | 현재 결과 | 남긴 물체 / 뺀 물체 (필터) | 경과 |
|---|---|---|---|
| 00 soup·소스 → 바구니 | **성공** (재생성) | keep 8 (태스크 3 + distractor 5) / 테이블(D0), 배경 상자(D1) | 첫 실행: 케첩 크기 오류(E). 재생성 중 주스팩이 벽까지 늘어남(F) → 둘 다 수정 |
| 01 크림치즈·버터 → 바구니 | **성공** (재생성) | keep 8 (태스크 3 + distractor 5) / 테이블(D0), TV·TV 받침(D1) | 첫 실행: 케첩이 가늘고 길게 늘어남(E) → 수정 |
| 04 머그 → 접시 | **성공** | keep 머그 3, 접시 2 / 테이블(D0), TV 2(D1) | 첫 실행 결과 그대로 (필터 v1) |
| 05 책 → 캐디 | **성공** (재생성) | keep 머그, 정리함, 책 / 화분·캐비닛(D1) | Step 2 KeyError(A) → 카메라가 바닥 아래(D) → 둘 다 수정 |
| 06 머그 → 접시, 푸딩 | **성공** | keep 접시, 머그 2, 푸딩 상자 / 없음 | 첫 실행 결과 그대로 (필터 v1) |
| 07 soup·크림치즈 → 바구니 | **실패** (Step 1) | (Step 1 에서 멈춤) | 원인 B (미수정) |
| 08 모카포트 → 스토브 | **실패** (Step 3) | keep 스토브, 모카포트 2 / 주방 캐비닛 3(D1) | Step 2 KeyError(A) 수정 후 Step 3 에서 원인 C (미수정) |

- 00, 01, 05 는 4절의 수정을 모두 넣고 다시 만들었다: 필터 v4(태스크 물체 + 작업면 위 distractor 전부), overlay refine 포함.
  04, 06 은 첫 실행 결과(필터 v1, overlay refine 없음)다.
- 끝까지 돈 태스크는 모두 씬, 로봇 배치, `task_info.json`(language instruction + 로봇 pose)이 생성됐다.
- 성공한 태스크도 파이프라인 종료 시 **exit 139**(Isaac 종료 segfault)가 난다. 결과는 그 전에 저장되므로 문제없다.

## 3. 실패 원인

### 근본 원인: 필터 결과가 앞뒤 단계에 반영되지 않는다

SAM3D 모드에서 "씬에 넣을 물체" 는 Step 1.5 의 GPT 필터가 정한다. 그런데 필터 **앞**(Step 1)과 **뒤**(Step 2)에 검출 **전부**를 처리하는 단계가 남아 있다.

```
Step 1    검출 전부에 대해 관절(문/서랍) 개수를 GPT 에게 묻는다   <- 필터보다 먼저 (07 실패)
Step 1.5  GPT 필터가 keep/discard, keep 만 SAM3D 로 만든다
Step 2    다시 검출 전부를 매칭한다                               <- 필터 결과 무시 (05, 08 실패)
Step 3    discard 는 배치하지 않는다
```

| 태스크 | 직접 원인 | 근본 원인 |
|---|---|---|
| 05, 08 | Step 2 가 필터가 뺀 관절 물체(캐비닛)를 매칭하려다 KeyError | 필터 결과가 Step 2 에 반영되지 않음 |
| 07 | Step 1 에서 GPT 응답 형식 오류(목록 밖 이름)로 전체가 멈춤 | 필터 전에 모든 물체의 관절을 묻고, 응답 오류에 대한 처리가 없음 |

04 에서는 discard 된 TV 가 관절 물체가 아니어서 Step 2 가 아무 카테고리로 매칭했다가 Step 3 에서 빠졌기 때문에 드러나지 않았다.

### A. 관절 물체로 센 배경 물체가 Step 2 에서 KeyError (05, 08)

```
KeyError: 'cabinet_0'           (05)
KeyError: 'kitchen_cabinet_0'   (08)
  matching.py:282  _process_single_object:  og_categories = self.selected_categories[name]
```

흐름:

1. **Step 1** 이 배경 캐비닛을 검출하고 `_update_articulation_counts` 에서 GPT 로 문/서랍 수를 세어 **관절 물체**로 기록한다.
2. **Step 1.5 필터**는 캐비닛을 배경(D1)으로 discard 한다. 그래서 SAM3D 풀에는 캐비닛 에셋이 없다.
3. **Step 2 카테고리 선택** (`matching.py` 196~206 줄): 관절 물체는 풀의 관절 카테고리에서만 후보를 고르는데, SAM3D 풀에는 관절 카테고리가 없다. 그래서 "asset pool 에 articulated 카테고리가 없어 … 건너뛴다" 경고를 내고 **`selected_categories` 에서 빠진다.**
4. **Step 2 매칭 루프** (`_match_all_objects`)는 Step 1 의 **모든 검출**을 돈다. 건너뛴 캐비닛에서 `selected_categories[name]` 이 없어 KeyError 로 멈춘다.

핵심: SAM3D 모드에서는 Step 1.5 필터가 discard 한 물체를 Step 2 가 다시 처리하고 있다. 04 에서는 TV(D1)가 관절 물체가 아니라서 아무 카테고리로 매칭됐다가 Step 3 에서 빠졌기 때문에 드러나지 않았다.

### B. Step 1 GPT 응답이 검출 목록 밖의 이름 (07)

```
ValueError: Got invalid caption! Valid options are: dict_keys(['tin can', 'cardboard box',
            'ketchup bottle', 'woven basket']), got: table(s)
  extraction.py:1137  _update_articulation_counts
```

- Step 1 이 관절 물체 개수를 셀 때 GPT 가 검출 캡션 목록에 없는 `table(s)` 를 답했고, 코드가 바로 `ValueError` 로 멈춘다.
- GPT 응답이 실행마다 달라서 생기는 비결정적 오류다. 같은 입력으로 다시 돌리면 통과할 수 있다.

### C. 검출 이름 깨짐 → Step 3 prim 경로 오류 (08 재실행 실패)

처음에는 Step 2 에서 먼저 멈춰서 드러나지 않았다. A 를 고친 재실행에서 Step 3 까지 가서 이것 때문에 실패했다.

```
AssertionError: Each component of relative prim path /##top_espresso_maker_0 must start with a letter!
  real_scene_generation.py:328  _process_individual_objects -> DatasetObject(name=...)
  omnigibson/prims/prim_base.py:40
[batch] task 08 pipeline exit=139
[batch] task 08 FAILED: scene_0_info.json 없음
```

Step 1 검출 이름 (`step_1_detected_categories.json`):

| names (`phrases` 에서 만든 이름) | phrases_recaptioned |
|---|---|
| `stoveo_electric_stove_0` | electric stove |
| `stovetop_espresso_maker_electric_stove_0` | stovetop espresso maker |
| `##top_espresso_maker_0` | stovetop espresso maker |

흐름:

1. Step 1 캡션(`phrases`)에 토크나이저 하위 토큰 흔적(`##top`)과 붙은 단어(`stoveo`, `... electric stove`)가 남는다. 다시 캡션한 `phrases_recaptioned` 는 정상인데, 검출 이름(`names`)은 깨진 `phrases` 로 만들어진다.
2. Step 1.5 는 검출 이름에서 '_' 등을 뺀 이름으로 모델을 만들므로 (`##topespressomaker0` → 모델명 `topespressomaker0`) 풀 생성은 통과한다.
3. Step 3 은 **검출 이름 그대로** OmniGibson 객체 이름(= USD prim 경로 `/World/scene_0/<name>`)으로 쓴다. USD prim 이름은 글자로 시작해야 해서 `##top_espresso_maker_0` 에서 assertion 이 난다.
4. 이 예외로 Step 3 이 씬을 저장하기 전에 멈추고(exit 139 는 그 뒤 Isaac 종료 segfault), `scene_0_info.json` 이 없어 배치가 실패로 기록한다.

같은 씬의 다른 두 물체(스토브, 첫 모카포트)는 정렬 pose 로 정상 배치까지 됐다. 이름만 문제다.

### D. 위쪽(z) 방향 부호가 뒤집혀 카메라가 바닥 아래에 놓임 (05 재실행)

파이프라인은 에러 없이 끝나지만 결과 씬이 틀렸다. 에셋(overview.png)과 정렬(alignment.png)은 정상이다.
twin 렌더에는 머그 바닥(검은 원)과 책, 정리함의 모서리 선만 보인다. 카메라가 바닥 **아래**에서 위를 보고 있기 때문이다.

| 태스크 | Step 3 카메라 위치 z | Step 1 `z_direction` (카메라 프레임) |
|---|---|---|
| 00, 04, 06 | +0.70 ~ +0.95 | (0, -0.71, -0.71) |
| **05** | **-0.90** | **(0, +0.71, +0.71)** ← 부호 반대 |

흐름 (`pipeline/extraction.py: _compute_z_direction_and_tilt`):

1. 받침면(이 씬은 테이블, 월드 z≈0.88)을 평면으로 맞추면 법선 방향은 나오지만 부호(위/아래)는 모른다.
2. 부호는 "**검출 앞 3개** 물체의 중앙값 평균이 평면보다 위에 있다" 로 정한다.
3. 05 의 검출 순서는 `mug, potted_plant, desk_organizer, book, cabinet` 이다. 앞 3개에 **화분**이 들어간다. 화분은 테이블 뒤 1.8m, 방 바닥(z≈0.5)에 있다.
4. 세 중앙값의 평균 높이가 0.81 로 테이블(0.88)보다 낮아져 부호가 뒤집힌다. z 축이 뒤집힌 채 Step 3 이 카메라를 놓으면 카메라가 바닥 아래로 간다.

그래서 필터(Step 1.5)가 화분을 빼도 소용없다. 부호 판정은 필터보다 먼저 일어난다. 배경 물체가 검출 앞쪽에 오는 씬이면 같은 일이 생긴다.

### E. 마스크에 섞인 배경 깊이 픽셀 하나가 크기 측정을 망침 (00, 01 케첩)

- 케첩 마스크 점 약 5,000개 중 95% 는 중심에서 2.6cm 안인데, **1개** 점이 12.5cm 떨어져 있었다. 병 틈으로 보인 뒤쪽 배경의 깊이(1.48m, 병은 1.33m)다.
- 실치수 측정(`sam3d_asset_builder.measure`)이 점들 사이 **최대 거리**로 지름을 재서 "지름 13cm 병" 이 됐다.
  - 00: 정렬이 그 값에서 시작해 0.10×0.11×0.18m 의 뚱뚱한 병.
  - 01: 정렬이 크기를 못 맞추고 z 배율을 1.47 까지 늘려 0.085×0.083×0.233m 의 가늘고 긴 병.
- 짠 바구니도 틈으로 보인 방 바닥 점(테이블보다 낮은 z=0.43)이 섞여 지름이 30.4cm 로 커져 있었다.

### F. 벽 정렬이 실치수 모델을 벽까지 늘림 (00 재생성 중)

- Step 1 GPT 가 테이블 위 주스팩을 "벽에 붙은 물체" 로 판단했다 (`detected_categories.mount[*].wall`).
- Step 3 벽 정렬(`align_obj_with_wall`)이 물체를 벽까지 늘려 x 배율 39.7, 길이 1.67m 의 막대가 됐다.
- "SAM3D 에셋은 Step 3 에서 스케일을 바꾸지 않는다" 는 규칙이 이 경로에는 없었다.

### G. Step 3 렌더 카메라 화각이 입력 카메라와 다름 (전 태스크, 렌더만)

- Step 3 는 viewer camera 해상도만 맞추고 화각은 OmniGibson 기본값을 썼다. 렌더가 입력보다 약 0.65 배 작게 중앙에 찍혀 `scene_0_visualization.png` 가 입력과 겹치지 않았다.
- 물체 배치에는 영향이 없다 (배치는 점군 기준). 그러나 렌더를 입력과 비교하는 overlay refine 은 이것 때문에 IoU 0 이 나와 동작하지 않았다.
- 물리 안착이 씬을 다시 로드할 때 `og.clear()` 가 viewer camera 를 새로 만들어 화각을 다시 기본값으로 되돌린다.

## 4. 수정 내역과 남은 제안

### 4.1 수정 완료 (2026-10-11)

모두 물체 종류에 대한 규칙 없이 일반적으로 고쳤다.

| 원인 | 수정 | 위치 | 확인 |
|---|---|---|---|
| A | Step 2 가 `selected_categories` 에 없는 검출을 경고 후 건너뛴다 (`metadata.skipped`). SAM3D 모드에서 Step 1.5 필터의 discard 를 Step 2 `skip_objs` 와 Step 3 discard 에 넘긴다 | `pipeline/matching.py`, `pipeline/gaia.py` | 05, 08 이 Step 2 통과 |
| D | Step 1 위쪽 방향(`z_direction`)을 카메라 extrinsic(camera_info.json)에서 가져온다 (월드 +z 를 카메라 프레임으로). extrinsic 이 없으면 받침면 법선을 쓰고 부호는 카메라 기준(카메라는 받침면 위) | `pipeline/extraction.py`, `pipeline/gaia.py`, `our_models_task_generation.py` | 05 카메라 z -0.90 → +0.90. 00/04/06 의 저장값과 extrinsic 값 일치 |
| E | 실치수 측정과 정렬 전에 점군의 외딴 점을 뺀다: 중심에서 xy 거리가 **95 백분위의 1.5 배**를 넘는 점. 정렬 버전(`ALIGN_METHOD`)을 올려 캐시된 풀은 mesh 단계부터 다시 만든다 | `utils/sam3d_pose_alignment.py: drop_outliers`, `sam3d_asset_builder.measure`, `pipeline/sam3d_asset_generation.py` | 케첩 0.06×0.05×0.15m (00, 01), 다른 물체 크기 변화 없음 |
| F | 실치수가 구워진 모델(SAM3D)은 벽 정렬(스케일 변경)을 건너뛴다 | `pipeline/real_scene_generation.py` | 00 막대 사라짐, 스케일 전부 1 |
| G | viewer camera 화각을 Step 1 K 에 맞춘다 (`set_viewer_intrinsics`). 물리 안착 뒤 refine 과 최종 사진 직전에 다시 맞춘다 | `utils/scene_utils.py`, `pipeline/real_scene_generation.py` | 렌더가 입력과 픽셀 단위로 겹침 |
| 필터 | v2(태스크 물체만) → v3(+ 바로 옆) → **v4: 태스크 물체 + 작업면 위 distractor 전부**. 빼는 것은 테이블·배경·방 구조·중복·엉뚱한 매칭뿐이고, 애매하면 남긴다 | `models/gpt.py: payload_filter_scene_objects`, `pipeline/scene_object_filter.py` (`FILTER_VERSION`) | 00, 01 keep 8 |

### 4.2 추가 기능: overlay refine (2026-10-11)

물리 안착이 끝난 씬을 입력 카메라 시점에서 렌더해 입력 이미지와 겹치고, 물체마다 xy, yaw 를 다듬은 뒤 다시 안착한다.

- 비용: 1 - IoU(렌더 instance 마스크, Step 1 마스크). 다른 물체에 가려진 부분은 양쪽에서 같이 빠진다.
- 탐색: 마스크 중심 맞추기(받침면 위 한 번 이동) → x, y, yaw 좌표 하강. 처음 위치에서 5cm, 20° 이내. IoU 가 0.005 이상 좋아질 때만 움직인다. 높이와 크기는 바꾸지 않는다.
- 설정: `RealSceneGenerator.call.overlay_refine` (LIBERO config 전부 `enabled: true`). 코드: `utils/overlay_refine.py`.
- 결과: `step_3_output/scene_0/overlay_refine/` (before.png, after.png, before_after.png, report.json).

| 태스크 | refine 전 IoU | 움직인 물체 |
|---|---|---|
| 00 | 0.70 ~ 0.90 | 주스팩 0.859 → 0.932 (0.9cm, -4°) |
| 01 | 0.70 ~ 0.91 | 없음 |
| 05 | 0.64 ~ 0.88 | 없음 |

정렬(Step 1.5) 단계에서 이미 위치가 잘 맞아 refine 이 움직인 물체는 적다. 남은 차이는 위치보다 모양·크기다
(바구니가 조금 작음, 책·작은 상자의 윤곽). 위치만 바꾸는 refine 으로는 줄지 않는다.

### 4.3 남은 제안 (미적용)

| 원인 | 제안 | 위치 |
|---|---|---|
| B (07) | GPT 가 목록 밖 이름을 답하면 멈추지 않고 (1) 같은 질문을 재시도하고 (2) 그래도 안 되면 그 응답은 무시한다 (관절 개수 0) | `pipeline/extraction.py: _update_articulation_counts` |
| C (08) | (1) 검출 이름을 USD prim 규칙(글자로 시작, 영숫자와 `_`)에 맞게 정리한다 (`##` 제거). (2) 근본적으로는 Step 1 이 이름을 깨진 `phrases` 가 아니라 하위 토큰을 합친 캡션(또는 `phrases_recaptioned`)으로 만든다 | Step 1 이름 생성 (`pipeline/extraction.py`) |
| 04, 06 | 위 수정(필터 v4, overlay refine 등)을 넣고 다시 생성 | `run_libero10_batch.sh 4 6` |
| 상자 yaw 모호성 | 앞뒤가 비슷한 상자의 yaw 는 렌더 비교로 못 가린다 (`ambiguous`). VLM 검증 등 (05 문서) | `utils/sam3d_pose_alignment.py` |

## 5. 운영 메모

- **원격 SAM3D 서버는 공유다.** 처음에 GPU 를 고정했다가 다른 사용자(gh, Octo 파인튜닝)가 같은 GPU 를 잡아 OOM 이 났다. 지금은 `gpus: auto` 가 아무도 안 쓰는 GPU 1개만 쓴다. SAM3D 본체와 mesh 디코더 합쳐 약 11GB 라 RTX 3090 한 장에 들어간다.
- **원격 프로세스는 로컬을 꺼도 남는다.** 중단할 때는 원격 `sam3d_driver.py` 도 따로 종료한다.
- **백그라운드 실행은 절대경로로.** 작업 폴더 이동이 먹지 않아 `No such file` 로 바로 끝난 적이 있다.
