# 와인 장면 배경 흰 점선 진단

대상: `our_method_test/libero_twin_scene/02_put_the_wine_bottle_on_top_of_the_cabinet/step_3_output/scene_0`

## 관찰과 원인

- `background/mask.png`는 와인랙 본체 대부분을 덮지만, 상단 이미지 경계의 일부 조각과 손잡이·그림자 전체를 제거하지는 못한다.
- `background/background_rgb.png`와 `inpaint_raw.png`에는 어두운 잔상과 손잡이 형태가 이미 남아 있다. 이는 색/인페인팅 문제다. 마스크를 단순히 넓히는 것만으로 인페인팅 품질이 보장되지 않는다.
- `background/background_depth.npy`에는 마스크 경계와 기존 물체 가장자리의 깊이 불연속이 있다. 마스크 경계 9 px 안에서 3 cm가 넘는 깊이 점프가 2,280개 검출됐다.
- `background_mesh.py`의 깊이 비율 검사(`max_ratio=1.04`)는 이런 격자 칸의 삼각형을 생략한다. 배경만 렌더했을 때 그 틈으로 SAPIEN의 밝은 배경색이 보이며 왼쪽 와인랙 자리의 흰 점선이 된다. 원본 RGB에 흰 점선 텍스처가 들어 있는 것은 아니다.

## 수정

`background_mesh.py`는 입력 깊이 격자의 뒤에 동일한 RGB를 입힌 카메라 기준 원거리 사각형(삼각형 2개)을 추가한다. 깊이 경계의 삼각형 제거 기준은 유지하되, 빠진 칸에서 렌더러 배경색이 드러나지 않도록 했다. 이 수정은 장면별 좌표를 쓰지 않아 다른 입력에도 적용된다. 다만 새 시점에서 보이는 배경의 실제 기하를 복원하는 방법은 아니므로 큰 카메라 이동에는 별도 다중 시점 메시/깊이 보정이 필요하다.

와인 장면의 `background/gs/mesh/parts.npz`를 다시 생성하고, `step_3_output/scene_0/sapien/background_meshes/input.obj` 및 `task_scene_generation/sapien/background_meshes/input.obj`를 새 데이터로 재출력했다. `input` 파트에는 정점 4개와 면 2개가 추가됐다. 배경만 렌더한 이미지의 왼쪽 상단 영역(x<700, y<600)에서 평균 RGB가 150을 넘는 밝은 점 230개가 수정 후 0개다.

비교 이미지: `background/diagnostics/background_only_before.png`, `background_only_after.png`, `background_only_comparison.png`.

## 남은 색 잔상

와인랙 자리의 어두운 그림자와 손잡이 모양은 수정 후에도 보인다. 이를 제거하려면 실제 실루엣과 접촉 그림자를 포함하는 별도 마스크를 지정한 뒤 `background_layer.py`의 인페인팅을 다시 실행하고, 새 RGB·깊이에서 GS/메시를 재생성해야 한다. 넓은 dilation 하나로 주변 정상 배경을 함께 지우는 방식은 피한다. 이 진단에서는 색 인페인팅 결과를 변경하지 않았다.
