# GPT reference redraws → SAM3D assets

`our_models_task_generation.py`의 `SAM3DAssetGenerator` 옵션:

```yaml
pipeline:
  SAM3DAssetGenerator:
    call:
      enabled: true
      gpt_image:
        enabled: false       # true: GPT 유사 이미지 각각을 SAM3D 에 입력
        n_candidates: 3      # 객체당 3~5개, 생략하면 3
```

- OFF (기본): 기존 이미지/마스크를 사용하는 SAM3D 경로를 유지한다.
- ON: 원본 장면과 객체 크롭을 참조하여 모양·비율·색·재질·무늬·부품을 보존하도록 GPT 이미지 편집 API에 요청한다. 모든 후보를 각각 SAM3D로 생성하고, mesh → align → USD → retrieval render 단계를 모두 실행한다. 예: 객체 2개 × 후보 3개 = 에셋 6개.
- 실제 크기와 위치는 원본 마스크·depth로 맞춘다. 생성 이미지의 픽셀 크기로 실측하지 않는다.
- GPT가 고른 후보는 기존 객체 모델 ID를 유지해 씬 생성에 사용한다. 나머지 후보도 동일한 풀에 별도 모델로 저장한다. 씬에 후보 전부를 겹쳐 배치하지 않는다.
- API 실패나 투명 마스크 오류 시 중단한다. 후보 개수를 줄이거나 원본으로 조용히 대체하지 않는다.

기존 `--gpt_api_key` 또는 `OPENAI_API_KEY`를 사용한다. 기본 이미지 모델은 `gpt-image-1`이며 `gpt_image.image_model`로 바꿀 수 있다. 모델이 동일 인스턴스의 외형을 완전히 보존하는지는 생성 결과로 확인해야 한다.

출력 (`<save_dir>` 기준):

- `gpt_image/<검출>/cand0.png`, `cand1.png`, …: 생성 이미지.
- `gpt_image/<검출>/choice.json`: 후보 목록과 씬에 사용할 후보.
- `sam3d/spec.yaml`: 모든 후보의 SAM3D/빌더 입력.
- `sam3d/mesh_scene_<검출>_gptcandN_0.glb`: 추가 후보 메시. 선택된 후보는 기존 파일명을 유지한다.
- `sam3d_pool/og_dataset/objects/<category>/<model>/usd/`: 모든 후보의 USD 에셋.
- `sam3d_pool/sam3d_assets.json`: `source_detection`, `gpt_candidate_index` (0부터 시작), `gpt_selected`, `gpt_image`로 원본 객체와 각 후보를 추적한다. `pool_root` 설정 시 해당 위치에 저장한다.

Milk, LIBERO10-06, Wine의 기존 실행 설정에는 OFF와 기본 3개 값을 명시했다. 설정 생략 시에도 기본 OFF/3개다. 별도 `task_twin` 실행 경로는 기존 구현을 유지한다.

API 요청 형식: [OpenAI image edit reference](https://developers.openai.com/api/reference/python/resources/images/methods/edit).

로컬 검증 (API/서버 작업 없이 실행):

```bash
/home/yeocy/Downloads/myanaconda/envs/acdc/bin/python tests/test_sam3d_gpt_candidates.py
```
