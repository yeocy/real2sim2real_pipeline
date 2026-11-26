"""
task_twin — 태스크 문장에서 출발하는 twin 씬 생성 (기존 GAIA Step 1~3 파이프라인과 별개).

기존 파이프라인은 사진의 물체를 전부 검출한 뒤 GPT 필터로 뺄 것을 고른다. 그래서 태스크와 무관한 배경 물체
(캐비닛, 벽걸이 조리도구, 화분, 싱크대)까지 SAM3D 로 만들다가 형상이 깨지고, 씬 좌표계도 사진에서 다시 추정한다.
여기서는 순서를 뒤집는다.

  parse       (GPT)    태스크 문장 + 사진 -> 조작 물체(manipulated) / 목표(target) 목록, 받침면 이름
  segment     (SAM3)   물체마다 텍스트 프롬프트로 마스크. 후보가 여럿이면 GPT 가 번호를 고른다
  assets      (SAM3D)  복원할 물체만 SAM3D 메시 -> 실치수 + 입력 카메라 정합 pose -> OG USD
                       (our_method_test/sam3d_asset_builder.py 의 sam3d,mesh,align,usd 단계)
  background           복원한 물체를 사진에서 지운 배경 RGB + 배경 depth (받침면 평면으로 채움)
  scene       (Isaac)  입력 카메라의 월드 좌표에 물체를 정합 pose 그대로 놓고, 받침면 충돌판 위에 물리 안착,
                       입력 카메라로 렌더 -> 배경과 depth 합성, 입력 마스크와 IoU
  gs          (선택)   배경을 3DGS 로 (our_method_test/background_gs.py, bgsplat env). 다른 시점 렌더용

좌표계: 씬 월드 = 입력 camera_info.json 의 월드 (z-up). 카메라 pose 를 다시 추정하지 않는다.
실행: python -m our_method.task_twin.pipeline --config our_method_test/configs/task_twin/<task>.yaml
"""
