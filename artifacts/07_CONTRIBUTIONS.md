# Contribution 정리 — 경쟁 연구 대비 (초안)

최종 갱신: 2026-10-12

이 문서는 airlab_twin(GAIA) 파이프라인이 RoboSnap, RoLA, SimFoundry 등과 비교해 내세울 수 있는 차별점을 정리한다.
씬 생성(Step 1~3, SAM3D, 안착/정제, 배경)을 먼저 다루고, 태스크 조건 씬 보강(Step 4~7)은 뒤에 따로 적는다.
경쟁 연구의 내용은 arXiv 본문 요약으로 확인한 것이라 **원문 대조가 필요하다** (7절).

---

## 1. 경쟁 연구 요약

| 논문 | 입력 | 에셋 | 크기·자세 | 물리 | 배경 | 언어/태스크 |
|---|---|---|---|---|---|---|
| RoLA (CoRL'25, 2509.22970) | 단일 RGB, Depth Pro 추정 깊이 | Wonder3D | 등방 rescale + ICP | LLM이 질량·마찰 추정, 받침면 | inpaint 이미지 + z-buffer 합성 | 없음 (모션 플래너·grasp 정책) |
| SimFoundry (2606.28276) | RGB 비디오, 추정 깊이 | Hunyuan3D | FoundationPose (사람 보정 시 F1 0.81–0.92 → 0.93–0.99) | PyBullet 안착 | 3DGS | 보이는 물체로 할 수 있는 태스크를 VLM이 제안 (scene → task) |
| RoboSnap (2607.06699) | 단일 RGB, VGGT | SAM 3D | SAM 3D 크기 그대로 + fixed-scale ICP | SDF와 물리 교대 최적화, VLM 씬 그래프 | inpaint → Marble 3DGS → ICP 정렬, 깊이 합성 | 없음 |
| SimuScene (2606.03994) | RGB, MoGe | SAM3D (가림 대응 DPO 파인튜닝) | 보이는 면 Chamfer + FoundationPose + **중력축 1개 stretch** | 물체를 하나씩 순차 물리 진단 | — | 없음 |
| ARSTAG (2609.24563) | 단일 RGB + 명령 | SAM3D | SAM3D 추정 + 받침 관계 보정 | 중력 안착 | HDRI 랜덤화 | 명령으로 **보이는 물체만** 고름 |
| DREAM (2608.29078) | RGB 비디오 + 명령 | 3DGS 분해 | 로봇 기준 Sim(3) | TAMP | 3DGS | 보이는 물체만, 술어로 목표 정의 |
| Agentic RSR (2610.10479) | RGB 비디오 + 명령 | 에이전트가 Blender로 모델링 | 로봇 기준 Sim(3) | MuJoCo | 시각 전용 | 보이는 물체만 |

공통점: **관절 물체**는 RoboSnap, SimFoundry, Agentic RSR가 지원한다. **sim-real 상관(Pearson, MMRV)** 평가는 RoboSnap, SimFoundry, DREAM이 표준처럼 쓴다.

---

## 2. 단계별 비교 (씬 생성)

| 단계 | 우리 | RoLA | SimFoundry | RoboSnap | SimuScene |
|---|---|---|---|---|---|
| 입력 | RGB + **metric depth + 카메라 extrinsic** | RGB | 비디오 | RGB | RGB |
| 물리 대상 / 시각 대상 분리 | GPT 규칙 필터 (작업면=바닥 D0, 배경 D1) | 수동 | VLM | VLM | — |
| 가려진 물체 | **amodal 완성(SynergyAmodal + LaMa)으로 SAM3D 입력을 만들고, 실치수·자세는 보이는 마스크로** | ✗ | 순차 inpainting 제거 | 한계로 명시 | DPO 파인튜닝 + 재샘플 |
| 크기 | **x/y/z 3축 각각** depth 정합해서 메시에 굽기 | 등방 | FoundationPose | SAM3D 고정 | 등방 + 중력축 1개 |
| 자세 | 가림을 고려한 실루엣·깊이·색 render-and-compare, 대칭/모호 판정 | ICP | FoundationPose | fixed-scale ICP | FoundationPose |
| 물리 | 씬 그래프 AABB로 들어올리기 → 중력 안착 → xy·yaw가 크게 바뀌면 되돌림 | 받침면 | PyBullet | SDF와 물리 교대 | 순차 진단 |
| **안착 후 관측과 대조** | **시뮬 렌더 IoU로 x, y, yaw 재정제 → 다시 안착** | ✗ | ✗ | ✗ (기하 손실만) | ✗ (앞선 추정을 고칠 수 없음을 한계로 명시) |
| 배경 | 이미지 API로 시점 생성 → 3DGS (입력 카메라 = GS 좌표계) + GS를 메시로 변환 | inpaint 이미지 | 3DGS | Marble 3DGS + ICP | — |

관련 코드:

| 단계 | 코드 |
|---|---|
| 필터 | [scene_object_filter.py](../our_method/pipeline/scene_object_filter.py) |
| 가림 채우기 | [occlusion_fill.py](../our_method/pipeline/occlusion_fill.py), [occfill/](../occfill/) |
| SAM3D 에셋 생성 | [sam3d_asset_generation.py](../our_method/pipeline/sam3d_asset_generation.py), [sam3d_asset_builder.py](../our_method_test/sam3d_asset_builder.py) |
| 자세·크기 정합 | [sam3d_pose_alignment.py](../our_method/utils/sam3d_pose_alignment.py) |
| 물리 안착 | [physics_settle.py](../our_method/utils/physics_settle.py) |
| 안착 후 재정제 | [overlay_refine.py](../our_method/utils/overlay_refine.py) |
| 배경 | [background_layer.py](../our_method_test/background_layer.py), [background_gs.py](../our_method_test/background_gs.py), [background_mesh.py](../our_method_test/background_mesh.py), [composite_layers.py](../our_method_test/composite_layers.py) |

---

## 3. 씬 생성 Contribution

### S1. 관측과의 폐루프: 물리적으로 안정적이면서 관측과도 일치하는 씬 (핵심)

- 관측과 맞추는 일을 두 번 한다.
  1. **에셋을 만들 때**: 실루엣, 깊이, 색으로 자세와 3축 크기를 맞춘다.
  2. **물리 안착 뒤**: 시뮬 렌더를 입력 사진과 다시 비교해서 고치고, 다시 안착시킨다.
- 물리 안착은 관통과 부유를 없애는 대신 자세를 바꿔서 관측과 다시 어긋나게 만든다. 경쟁 연구는 안착 결과를 그대로 쓴다. RoboSnap은 기하 손실까지만 보고, SimuScene은 앞서 정한 추정을 고칠 수 없다는 점을 한계로 적었다.
- 주장: "물리 안정성"과 "관측 일치"라는 서로 충돌하는 두 조건을 루프로 함께 만족시킨다.

### S2. 학습 없는 가림 처리 + 외형과 실치수 분리

- 많이 가려진 물체는 amodal로 완성한 이미지를 SAM3D 입력으로 써서 외형과 형상을 만든다.
- 실치수와 자세는 **보이는 픽셀의 depth로만** 정한다. 채운 부분은 기하 기준에 섞지 않는다.
- SimuScene은 같은 문제를 SAM3D 파인튜닝(DPO)으로 풀었다. 우리는 기성 모델만 조합하고 학습하지 않는다.

### S3. 비등방 3축 metric 보정 (S1의 구성 요소)

- 가로, 세로, 높이 배율을 따로 정해서 메시에 굽는다. RoboSnap은 SAM3D 크기를 그대로 쓰고, SimuScene은 중력축 하나만 늘린다.
- 현재 근거: LIBERO-04에서 GT 대비 지름 오차가 수 mm, 정합 IoU 0.87–0.98 ([05_SAM3D_ASSET_ALIGNMENT.md](05_SAM3D_ASSET_ALIGNMENT.md)).
- 차이 폭이 작아서 단독 contribution으로는 약하다. S1에 묶는다.

### S4. 시뮬레이터 종속성이 없는 배경 레이어 (시스템 기여)

- 배경 GS를 입력 카메라 좌표계에 바로 만들어서 정렬(ICP)이 필요 없다.
- 시점 생성은 비디오 diffusion 대신 이미지 API로 "렌더 → 빈 곳 inpaint → 깊이로 올리기"를 반복한다.
- GS를 텍스처 메시로 바꿔서 GS를 렌더링할 수 없는 시뮬레이터(Isaac Sim 4.1, OmniGibson)에도 넣는다.
- 엔지니어링 성격이라 메인 contribution이 아니라 시스템 기여로 둔다.

---

## 4. 태스크 조건 씬 보강 Contribution (Step 4~7)

### C1. Task → Scene: 명령을 수행할 수 있는 씬으로 완성

- 언어 명령과 실제 사진 한 장을 받아서 두 가지를 동시에 한다.
  - 사진에 있는 물체는 재구성한다.
  - **태스크에 필요하지만 사진에 없는 물체**는 추론하고 검색해서, 공간 관계(on, inside)에 맞게 삽입한다.
- 관련 코드: [task_object_extraction_and_spatial_reasoning.py](../our_method/pipeline/task_object_extraction_and_spatial_reasoning.py), [task_object_retrieval.py](../our_method/pipeline/task_object_retrieval.py), [task_scene_generation.py](../our_method/pipeline/task_scene_generation.py)
- 경쟁 연구와의 차이:
  - RoboSnap과 RoLA는 언어 조건이 없다.
  - SimFoundry는 보이는 물체로 할 수 있는 태스크를 제안하는 scene → task 방향이다. 추가하는 것은 무작위 distractor뿐이다.
  - ARSTAG, DREAM, Agentic RSR는 언어를 쓰지만 **보이는 물체 중에서 고르는 데만** 쓴다.

### C2. 용기 안 내용물(containment)을 물리적으로 성립하게 배치

- 이미 보이는 내용물은 용기 영역을 잘라 확인하고 풀의 어휘에 맞춘다 (`observed_contents` 모드).
- 보이지 않는 내용물은 용기 안쪽 반경에 여러 조각을 떨어뜨려 안착시키고, 밖으로 나가면 다시 시도한다 (`inside_mode="drop"`, `place_inside_contents`).
- 낟알형 내용물 에셋도 만든다 ([build_soup_grains_asset.py](../our_method_test/build_soup_grains_asset.py)).
- RoboSnap은 granular를 한계로 적었다. 경쟁 연구는 대부분 받침(on-top) 관계만 다룬다.

---

## 5. Contribution에서 뺄 것

| 항목 | 이유 |
|---|---|
| 배경 레이어의 깊이 합성 | RoboSnap eq.3과 RoLA의 받침면 ray casting을 그대로 가져왔다 |
| 물리 안착 자체 | 모든 경쟁 연구가 한다 |
| 관절 물체 | 지원하지 않는다 (필터로 뺌). 범위 밖이라고 명시한다 |
| VLM으로 물체 분류·필터 | RoboSnap, SimFoundry도 한다 |

---

## 6. 약점과 대응

| 약점 | 대응 |
|---|---|
| metric GT depth와 extrinsic이 필요하다 (경쟁 연구는 RGB만) | "로봇에 달린 RGB-D 카메라" 설정으로 정당화하거나, 추정 깊이(MoGe, VGGT)에서도 S1이 효과가 있음을 보인다 |
| 다운스트림 지표(정책 성공률, sim-real 상관)가 없다 | LIBERO와 실로봇(Kinova) 평가를 추가한다 |
| 견고성: LIBERO-10에서 5/7 성공 (07: GPT 응답 형식, 08: 이름 깨짐) | [06_LIBERO10_BATCH_RESULTS.md](06_LIBERO10_BATCH_RESULTS.md)의 원인 B, C를 고친다 |
| 안착 후 재정제가 x, y, yaw만 고친다 | 높이와 크기는 물리 안착이 정한다는 설계로 설명하거나, 범위를 넓힌다 |

---

## 7. 필요한 실험

1. **S1 ablation (LIBERO GT 기준)**
   - 비교 대상: SAM3D 원본 / + fixed-scale ICP (RoboSnap식) / + FoundationPose (SimFoundry·SimuScene식) / + 우리 정합 / + 물리 안착 / + 안착 후 재정제
   - 지표: 자세 오차, 크기 오차, 마스크 IoU, 안착 후 이동량, 관통률
2. **S2**: 가림이 심한 물체 하위 집합에서 occfill 켜기/끄기, 그리고 SimuScene과 비교한다.
3. **C1**: 같은 사진에 "사진에 없는 물체가 필요한 명령"을 준다. ARSTAG식(보이는 물체만 재구성) vs 우리 방식으로 태스크 실행 가능률과 정책 성공률을 비교한다.
4. **C2**: inside 관계 태스크에서 내용물 안착 성공률과 안정성을 잰다.
5. **원문 대조**: ARSTAG("새 물체를 넣지 않는다")와 SimuScene("중력축 1개만 stretch")를 원문에서 확정한다.

---

## 8. 추천 구도

- **안 A (씬 생성 중심)**: S1을 중심 주장으로 두고, S2와 S3를 구성 요소로 넣는다. RoboSnap과 정면으로 비교해야 하고, 경쟁이 가장 치열하다.
- **안 B (태스크 중심)**: C1과 C2를 메인 주장으로 두고, S1~S3는 그 기반이 되는 "관측 일관 트윈"으로 둔다. 비어 있는 자리라 차별점이 더 분명하다.

---

## 참고 문헌

- RoLA: https://arxiv.org/abs/2509.22970
- SimFoundry: https://arxiv.org/abs/2606.28276
- RoboSnap: https://arxiv.org/abs/2607.06699
- SimuScene: https://arxiv.org/abs/2606.03994
- ARSTAG: https://arxiv.org/abs/2609.24563
- DREAM: https://arxiv.org/abs/2608.29078
- Agentic RSR: https://arxiv.org/abs/2610.10479
- Measuring Asset and Scene Reconstruction Effects in Real-to-Sim Robot Evaluation: https://arxiv.org/abs/2610.00731
