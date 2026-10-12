# occfill — 가려진 부분 채우기 모듈 (RGB + 깊이)

**사진 + 깊이 + 카메라 정보만 넣으면 됩니다.** 장면의 물체를 찾아 어떤 물체가 무엇에 가려졌는지(또는 사진 테두리에 잘렸는지) 판단하고, 가려진 부분의 **색과 깊이를 채운 결과**를 물체별로 저장합니다.
로봇 팔처럼 **지우고 싶은 대상을 글자로 지정**하면, 그 자리를 배경으로 채운 사진과 깊이도 만듭니다.
팀 파이프라인에서는 **Step 1 다음, Step 1.5(SAM 3D) 앞**에 들어갈 예정입니다. 가려진 물체를 채운 RGB와 완성 윤곽을 SAM 3D 입력으로 쓰게 됩니다.
현재는 **독립 모듈**이며, 팀 코드는 읽기만 하고 수정하지 않습니다(아직 통합 전).

---

## 1. 빠른 시작

아래 순서대로 하면 처음 받은 컴퓨터에서 첫 결과까지 나옵니다. 경로 `~/kist_demo/...`는 예시이니 각자 환경에 맞게 바꾸세요.

```bash
# ① 코드 받기 (이 폴더가 레포 안의 occfill/)
cd real2sim2real_pipeline/occfill

# ② 모델별 conda env 만들기 (3절의 명령을 그대로 실행; 팀 env r2s2r_twin은 이미 있다고 가정)

# ③ 외부 저장소 받기 (코드만; 가중치는 ④)
git clone https://github.com/imlixinyang/SynergyAmodal ~/kist_demo/occlusion_articulation/repos/SynergyAmodal
git -C ~/kist_demo/occlusion_articulation/repos/SynergyAmodal checkout f6e30d6
git clone https://github.com/princeton-vl/OMNI-DC ~/kist_demo/occlusion_articulation/repos/OMNI-DC
git -C ~/kist_demo/occlusion_articulation/repos/OMNI-DC checkout a5ecd35

# ④ 가중치 받기 (3절 표; SynergyAmodal 16 GB + SD2 미러 2.5 GB는 직접, 나머지는 첫 실행 때 자동)
export HF_HOME=~/kist_demo/occlusion_articulation/hf_cache
python -c "from huggingface_hub import snapshot_download as d; d('cloudyfall/DeoccAnything'); d('alwold/stable-diffusion-2-inpainting')"

# ⑤ 설정 파일 복사 후 수정 (env 이름, 저장소 경로, 가중치 경로, 팀 레포 경로)
cp config.example.yaml config.yaml          # config.yaml은 git에 올라가지 않습니다
vi config.yaml

# ⑥ 사진 + 깊이만으로 실행 (GPT 물체 목록을 쓰므로 키 필요; 키는 환경변수로만)
export OPENAI_API_KEY=...
python -m occfill --rgb inputs/camera_rgb.png --depth inputs/camera_depth.npy \
                  --camera inputs/camera_info.json --out out/kist

# ⑦ 결과 확인
cat out/kist/summary.json                    # 어떤 물체를 채웠는지
cat out/kist/occlusion.json                  # 물체별 가려짐·잘림 판단
ls  out/kist/objects/<물체이름>/               # rgb_filled.png, depth_filled.npy, amodal_mask.png ...
```

오케스트레이터(`python -m occfill`)는 아무 python 3.9 이상에서 돌고, `numpy scipy pillow pyyaml`만 있으면 됩니다. 모델은 각자의 env에서 하위 프로세스로 실행됩니다.

---

## 2. 필요 사양

| 항목 | 값 (검증한 컴퓨터: RTX 3070 8 GB, RAM 31 GB) |
|---|---|
| GPU 메모리 | 모델을 하나씩 순서대로 돌리므로 8 GB면 충분합니다. 측정 최대값: SynergyAmodal 3.8 GB, OMNI-DC 4.7 GB(1024 px), LaMa 1.0 GB, MoGe·GroundingDINO·SAM2 각 수 GB |
| RAM | **SynergyAmodal이 15.5 GB 체크포인트를 CPU에서 읽습니다** (메모리 매핑, 모델은 fp32로 만든 뒤 fp16 변환). 다른 프로그램을 띄운 상태라면 RAM 여유가 14 GB 이상 필요합니다. `config.yaml`의 `mem_limit_gb.synergy: 14`를 켜 두면, 넘쳤을 때 이 작업만 종료되고 데스크톱의 다른 프로그램은 살아 있습니다(systemd-run 사용) |
| 디스크 | 가중치 약 25 GB (3절 표) |
| 시간 | 물체 1개를 채우는 데 약 25초. 자동 모드에서 물체 10개 장면, 8개 채우면 약 3분 (대부분 모델 로딩) |
| 세라프(SERAPH) | 로컬에 SAM3가 없어서 **SAM3 텍스트 마스크만** 세라프에서 만들고 `--masks-npz`로 읽는 방법이 있습니다(`seraph/README.md`, sbatch 템플릿). 모듈 전체를 세라프에서 돌리는 것은 아직 검증하지 않았습니다(같은 env를 만들고 같은 명령을 sbatch로 돌리면 됨) |

---

## 3. 설치

### 3.1 conda env (모델마다 하나)

```bash
# LaMa
conda create -y -n oa_lama python=3.10 && conda activate oa_lama
pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121
pip install simple-lama-inpainting==0.1.2 "numpy<2" scipy

# SynergyAmodal
conda create -y -n oa_synergy python=3.10 && conda activate oa_synergy
pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121
pip install diffusers==0.31.0 transformers==4.45.0 accelerate==1.0.1 pytorch_lightning==2.5.0 omegaconf==2.3.0 \
            addict==2.4.0 easydict==1.13 numpy==1.26.4 opencv-python==4.11.0.86 huggingface_hub==0.26.5 scipy

# OMNI-DC (mmcv/mmseg는 설치하지 않음: occfill/stubs/omnidc 가 import 전용 대체 모듈)
conda create -y -n oa_omnidc python=3.10 && conda activate oa_omnidc
pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121
pip install "numpy<2" timm einops huggingface_hub==0.26.5 opencv-python matplotlib scipy Pillow tqdm

# MoGe (깊이 보정 옵션 --depth-bg moge 에만 필요)
conda create -y -n oa_moge python=3.10 && conda activate oa_moge
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install "git+https://github.com/microsoft/MoGe.git@a8c37341bc0325ca99b9d57981cc3bb2bd3e255b"
```

| 역할 | env (config `envs`) | 비고 |
|---|---|---|
| 자동 마스크 (기본) | `r2s2r_twin` | **팀 파이프라인 env를 그대로** 씁니다 (groundingdino, SAM-2, openai). 새로 설치하지 않음. UniDepth가 없어도 됨(occfill이 import 전용 대체 모듈을 넣음) |
| 대체 검출기 (선택) | `r2s2r` | transformers 4.41 GroundingDINO + SAM-2. 팀 코드 없이 돌릴 때만 |

### 3.2 가중치

| 가중치 | 받는 곳 | 용량 | 받는 방법 |
|---|---|---|---|
| SynergyAmodal | HF `cloudyfall/DeoccAnything` (ldm_ckpt_dir, vae_ckpt_dir) | 16 GB | 빠른 시작 ④ (직접) |
| SD2 inpainting 미러 (SynergyAmodal이 구조를 빌림) | HF `alwold/stable-diffusion-2-inpainting` | 2.5 GB | 빠른 시작 ④ (직접) |
| OMNI-DC | HF `zuoym15/OMNI-DC` (+ Depth-Anything-V2-Large 1.3 GB) | 1.6 GB | 첫 실행 때 자동 (`HF_HOME`) |
| LaMa | big-lama.pt (simple-lama 릴리스) | 197 MB | 첫 실행 때 자동, 또는 `weights.lama` 경로 |
| MoGe | HF `Ruicheng/moge-vitl` | 1.2 GB | 첫 실행 때 자동 |
| 팀 Step 1 | 팀 레포 `checkpoints/` (groundingdino_swint_ogc.pth 662 MB, sam2_hiera_large.pt 857 MB) | 1.5 GB | 팀 파이프라인 설치 때 받은 것 사용 |
| 대체 검출기 | HF `IDEA-Research/grounding-dino-base` 892 MB + sam2_hiera_large.pt | 1.7 GB | 선택 |

### 3.3 설정 파일 (`config.example.yaml` → `config.yaml`)

반드시 바꿀 것: `conda_prefix`, `envs`, `repos.synergyamodal`, `repos.omnidc`, `repos.team`(팀 레포 경로, 읽기만 함), `hf_home`, `weights.*`.
경로에 `*`를 쓰면 첫 번째로 맞는 파일을 씁니다(HF snapshot 폴더용). GPT 비용 기록이 필요하면 `gpt.ledger`에 파일 경로를 넣으세요.

---

## 4. 실행 모드

| 모드 | 명령 예 | 마스크 출처 | GPT |
|---|---|---|---|
| **자동 (기본)** | `python -m occfill --rgb .. --depth .. --camera .. --out out` | 팀 Step 1 코드 (GPT 물체 목록 → GroundingDINO → SAM2 → 겹침 정리 → 이름 붙이기) | 호출 1회, 약 $0.002 |
| 팀 Step 1 결과 폴더 사용 | `... --step1-dir acdc_out/step_1_output` | 이미 돌린 Step 1 결과의 `segmented_objects/*_nonprojected_mask.png` | 없음 |
| 수동 마스크 | `... --mask 인덕션=vis.png --mask 냄비=occ.png --target 인덕션 [--occluder-mask occ.png]` | 직접 준 PNG | 없음 |
| 로봇 지우기 | `... --remove "robot arm"` | 자동 마스크 + 그 글자로 찾은 영역 | 호출 1회 |
| 로봇 지우기 (영역 지정) | `... --remove-mask robot_mask.png` | 직접 준 영역 | 없음 |
| 세라프 SAM3 마스크 | `... --masks-npz sam3_dir [--remove "robot arm"]` | `seraph/sam3_text_worker.py` 결과 | 없음 |
| 대체 검출기 | `... --detector gsam` | GPT 목록 → HF GroundingDINO → SAM2 (팀 코드 없이) | 호출 1회 |

자주 쓰는 옵션:
- `--target 이름`: 채울 물체만 지정 (기본: "가림"으로 판단된 모든 물체. 테이블처럼 큰 물체도 포함되니 필요하면 지정하세요)
- `--depth-bg omnidc|moge`: 채울 곳의 깊이를 OMNI-DC(기본)로, 또는 MoGe를 주변 실측 깊이에 맞춰서
- `--plane-mask 파일` / `--plane-text "table"`: 그 영역(테이블 등)은 평면으로 깊이 채우기 (지우기 모드에서 권장)
- `--object-depth d.npy --object-depth-mask m.png`: 외부 깊이(예: SAM 3D 렌더)를 마지막에 덮어쓰기
- `--keep-work`: 중간 파일(`out/work/`) 남기기

예: 로봇을 지우고, 테이블은 평면, 나머지 배경은 MoGe 보정 깊이로
```bash
python -m occfill --rgb rgb.png --depth depth.npy --camera camera_info.json --out out/robot \
                  --remove "robot arm" --depth-bg moge --plane-text "table"
```

---

## 5. 입력·출력

### 입력
| 항목 | 형식 |
|---|---|
| `--rgb` | PNG/JPG (H, W, 3) |
| `--depth` | `.npy`, 미터 단위, (H, W) 또는 (H, W, 1). 0 또는 NaN = 모름. RGB와 같은 크기 (팀 `camera_depth.npy` 그대로) |
| `--camera` | JSON. 팀 `camera_info.json`의 `intrinsics.fx/fy/cx/cy`, 또는 최상위 `fx/fy/cx/cy`, 또는 `K` |
| 마스크(선택) | PNG, 127보다 크면 안쪽. 크기가 다르면 최근접 보간으로 맞춤 (팀 Step 1 마스크는 1600 px) |

### 출력 (`--out` 폴더)
| 파일 | 내용 |
|---|---|
| `occlusion.json` | **물체별 판단 결과** (아래 예시) |
| `summary.json` | 실행 요약: 모드, 채운 물체, 물체별 픽셀 수, SynergyAmodal 자가 점검 결과, 깊이 방법·평면·MoGe 맞춤 값, 시간 |
| `masks/<이름>.png` | 물체별 보이는 마스크 (지우기 모드는 `masks/_removal.png`도) |
| `objects/<이름>/rgb_filled.png` | 가려진 부분을 채운 RGB (가린 물체 자리에 대상의 숨은 부분을 그림) |
| `objects/<이름>/depth_filled.npy` | 채운 깊이 (m). 가린 물체 자리의 깊이를 대상 표면 쪽으로 다시 채움 |
| `objects/<이름>/amodal_mask.png` | 완성 윤곽 (보이는 부분 + 숨은 부분) |
| `objects/<이름>/visible_mask.png` | 보이는 마스크 |
| `objects/<이름>/filled_rgb_mask.png`, `filled_depth_mask.png` | 색·깊이를 새로 채운 영역 |
| `objects/<이름>/synergy_amodal_rgba.png` | SynergyAmodal 원본 출력 (대상만, 배경 투명) |
| `scene/rgb_filled.png`, `scene/depth_filled.npy`, `scene/filled_mask.png` | 지우기 모드: 지운 장면, 깊이, 지운 영역 (`plane_mask.png`는 평면 옵션 때) |
| `workers.log` | 모델 하위 프로세스 로그 |

### `occlusion.json` 예시 (인덕션·라면 장면, 일부)
```json
{
  "rules": {"ring_px": 5, "in_front_m": 0.01, "large_share": 0.1, "occluder_min_share": 0.01, "border_px": 2},
  "mask_source": {"source": "team Step 1 code (GPT -> GroundingDINO -> SAM2)"},
  "removal": null,
  "objects": {
    "portable_electric_stove_0": {
      "mask_px": 9346, "ring_px": 3737,
      "occluded": true, "occluding_share": 0.303, "large_occlusion": true,
      "occluders": [{"name": "cooking_pot_bowl_0", "px": 1115, "ring_share": 0.298}],
      "truncated": false, "truncated_sides": []
    },
    "bowl_0": {
      "mask_px": 1612, "ring_px": 1137,
      "occluded": true, "occluding_share": 0.120, "large_occlusion": true,
      "occluders": [{"name": "unknown", "px": 133, "ring_share": 0.117}],
      "truncated": false, "truncated_sides": []
    }
  }
}
```
- `occluded`: 가린 물체가 하나라도 있으면 true
- `occluders`: 가린 물체 이름과, 물체 바깥 5 px 띠 중 그 물체가 앞에 있는 비율. 마스크가 없는 가림은 `unknown`, 지우기 영역은 `remove:<글자>`
- `large_occlusion`: 띠의 10% 이상이 가려졌으면 true (정보용)
- `truncated` / `truncated_sides`: 마스크가 사진 테두리 2 px 안에 닿았는지, 어느 쪽인지

---

## 6. 동작 방식 (기본값 = 아래 검증 수치를 만든 값, `config.yaml`에서 변경)

1. **마스크**: 4절의 출처 중 하나. 지우기 모드에서는 글자로 찾은 영역(점수 0.5 이상, 없으면 최고점 하나) → 구멍 메움 → 물체 픽셀 제외 → 물체가 아닌 쪽으로만 6 px 확장.
2. **가려짐 판단**: 물체 마스크 바깥 5 px 띠에서, 가장 가까운 물체 픽셀보다 깊이가 1 cm 이상 앞인 픽셀 → 그 픽셀을 덮은 마스크가 가린 물체 (없으면 `unknown`). 띠의 1% 이상인 것만 기록(잡음 하한). **잘림**: 테두리 2 px.
3. **물체 채우기** (가려짐으로 판단된 물체, 또는 `--target`):
   1. SynergyAmodal (입력 사진 + 보이는 마스크) → 완성 윤곽. **알려진 가린 물체 마스크와 2 px 간격**을 둔 마스크를 입력으로 씀 *(추가 규칙, 8절)*. 두 단계 중 **두 번째 단계가 보이는 마스크 밖으로 첫 단계의 절반도 못 채우면 첫 단계 결과를 씀** *(추가 규칙, 8절)*
   2. LaMa: 구멍 = (완성 윤곽 − 보이는 마스크)를 5 px 넓힌 영역
   3. 깊이: 가린 물체 마스크를 3 px 넓힌 영역(가린 물체가 `unknown`이면 숨은 부분)의 깊이를 지우고 OMNI-DC(LaMa RGB 입력)로 채움. 또는 MoGe(주변 40 px 띠의 실측 깊이에 배율·이동 맞춤), 평면(RANSAC 1 cm, 500회)
4. **지우기**: 지울 영역을 LaMa로 채우고, 깊이는 3과 같은 방법.

---

## 7. 검증 결과 (2026-10-12, RTX 3070)

### 7.1 같은 입력이면 이전 실험과 같은 값이 나오는가 (`eval/verify_previous.py`, 추가 규칙 끈 설정)
| 케이스 | 완성 윤곽 | 채운 RGB | 채운 깊이 |
|---|---|---|---|
| 인덕션 (냄비에 가림), 수동 마스크 | 동일 | 동일 | 동일 |
| 그릇 (라면에 가림), 수동 마스크 | 동일 | 133 px가 1/255 차이 | RMSE 0.11 cm |
| 로봇 지우기 장면 1, LaMa + OMNI-DC | – | 동일 | 동일 |
| 로봇 지우기 장면 1, 최종 조합 (평면 + MoGe + SAM 3D 렌더) | – | – | 렌더·평면 동일, MoGe 부분 RMSE 0.06 cm |

차이 원인: 그릇은 이전 스크립트가 한 프로세스에서 인덕션 다음에 돌린 LaMa 두 번째 호출 값(같은 순서면 0 px 차이). 로봇 MoGe는 세라프 GPU 대신 로컬 GPU.

### 7.2 수동 마스크 vs 자동 (사진+깊이만), 정답 대비 (현재 기본값, 시드 0)
| 장면 | 마스크 | 판단 (가린 물체) | 완성 윤곽 IoU | 숨은 부분 색 PSNR | 숨은 부분 깊이 RMSE |
|---|---|---|---|---|---|
| 인덕션 | 수동 | 냄비 | 0.990 | 24.7 dB | 6.6 cm |
| 인덕션 | **자동** | cooking_pot_bowl_0 (30%) ✓ | **0.987** | 26.2 dB | 7.9 cm |
| 그릇 | 수동 | 라면 | 0.972 | 18.4 dB | 5.1 cm |
| 그릇 | **자동** | unknown (12%) — 라면 마스크 없음 | **0.982** | 14.9 dB | 4.4 cm |

| 장면 | 마스크 | 판단 (가린 물체) | 지울 영역 IoU | 로봇 영역 PSNR / 깊이 RMSE | 케첩 숨은 부분 PSNR / 깊이 RMSE |
|---|---|---|---|---|---|
| 로봇 지우기 장면 1 | 수동 클릭 | 로봇 | 기준 | 20.9 dB / 19.0 cm | 15.3 dB / 20.9 cm |
| 로봇 지우기 장면 1 | **자동 `--remove "robot arm"`** | 케첩 ← remove:robot arm (5%) ✓ | 0.978 | 20.8 dB / 18.4 cm | 15.1 dB / 18.3 cm |

- 인덕션 SynergyAmodal 시드 0~3 (완성 윤곽 IoU): 자동 0.987 / 0.978(첫 단계 사용) / 0.982 / 0.985, 수동 0.990 / 0.986 / 0.990 / 0.988 — **모두 성공** (추가 규칙 전 자동은 0.544 / 0.682 / 0.987 / 0.978로 2/4)
- 자동 vs 수동 직접 비교: 인덕션 색 PSNR 27.9 dB, 깊이 1.9 cm / 그릇 21.5 dB, 14.0 cm(그릇은 깊이 구멍이 다름: 자동은 라면 마스크가 없어 그릇의 숨은 부분만, 수동은 라면 전체) / 로봇 32.8 dB, 5.4 cm
- 다른 경로: 세라프 SAM3 마스크(`--masks-npz`) → 로봇 지울 영역이 이전 버전 1과 IoU 1.000. 대체 검출기(`--detector gsam`) → IoU 0.973, 단 케첩을 "orange juice carton"으로 이름 붙임
- 지우기 + `--depth-bg moge --plane-text "table"` (세라프 SAM3 마스크 입력): 테이블 마스크 정밀도 1.00 / 재현율 0.976, 로봇 영역 깊이 RMSE 14.1 cm (테이블 6.2, 벽·바닥 19.1) — 이전 버전 1 최종 조합(SAM 3D 렌더 깊이 제외)과 같은 수준
- 깊이 정답은 대상만 렌더한 깊이라, 인덕션·그릇의 깊이 오차에는 가린 물체 자리(냄비·라면 밑)를 대상 표면으로 채운 오차가 포함됨

---

## 8. 한계와 추가 규칙

- **받침을 가린 물체로 잡음**: 물체가 받침 위에 놓이면, 띠의 아래쪽 받침 면이 물체 아래 픽셀보다 앞에 있어 "가림"으로 나옴 (예: 냄비 ← 인덕션, 집게·컵 ← 테이블, 띠의 1~2%). 테이블도 위의 물체들에 가려진 것으로 판단되어 채우기 대상이 됨. 필요한 물체는 `--target`으로 지정하세요.
- **음식은 마스크가 없음**: 팀 Step 1의 GPT 지시가 그릇 속 내용물을 물체로 세지 않으므로, 라면 같은 가림은 `unknown`이 되고 깊이 구멍이 대상의 숨은 부분으로만 잡힘 (그릇 깊이가 수동과 다른 이유).
- **SynergyAmodal 무작위성과 자가 점검 규칙** *(인덕션 자동 실행 실패를 보고 추가한 규칙)*: SynergyAmodal의 두 번째 단계(잘라서 다듬기)는 시드에 따라 첫 단계가 채운 숨은 부분을 거의 지우는 경우가 있고, 보이는 마스크가 가린 물체에 **틈 없이 붙어 있을 때** 잘 일어났음 (자동 마스크 시드 0·1 실패, 수동 마스크에 틈을 메우면 똑같이 실패). 그래서 두 규칙을 추가함: ① 알려진 가린 물체 마스크와 2 px 간격 (`fill.occluder_gap_px`), ② 두 번째 단계가 보이는 마스크 밖으로 첫 단계의 0.5배 미만만 채우면 첫 단계 결과 사용 (`fill.synergy_fallback_ratio`). 둘 다 0으로 하면 이전과 같은 동작. 이 두 규칙은 실패를 본 뒤 정했고, 검증 케이스는 3개뿐입니다.
- **테두리 잘림 미해결**: 잘림은 판단만 하고, 사진 밖을 채우는 기능(outpainting)은 없습니다.
- **지우기 모드에서 가려졌던 물체**는 LaMa 색 + 배경 깊이로 채워짐. 물체 모양을 살리려면 SAM 3D 렌더 깊이를 `--object-depth`로 넣어야 함 (SAM 3D·정렬은 이 모듈 밖).
- **자동 마스크의 물체 이름은 실행마다 조금 달라질 수 있음** (GPT; 예: induction cooktop ↔ portable electric stove).
- OMNI-DC는 원래 입력 깊이에서 0이던 픽셀도 다시 채웁니다(이전 실험과 같은 동작).

---

## 9. 팀 파이프라인과의 관계

- **팀 코드는 읽기만 하고 수정하지 않습니다.** `occfill/` 폴더 안에서만 동작하고, 자동 마스크는 팀 레포의 `our_method/pipeline/extraction.py`(`RealWorldExtractor`)와 `our_method/models/gpt.py`, `grounded_sam_v2.py`를 **import해서** 그 순서·상수 그대로 부릅니다 (사진 1600 px 조정 → GPT 물체 목록 → GroundingDINO → SAM2 → 겹침 정리 → 이름 붙이기). 바닥·벽·깊이 추정 단계는 부르지 않습니다. 팀 GPT 클래스의 로그는 출력 폴더 안에 저장됩니다.
- **입력은 팀 Step 1.5와 같은 파일** (`inputs/camera_rgb.png`, `camera_depth.npy`, `camera_info.json`)이고, Step 1 결과 폴더도 그대로 읽습니다(`--step1-dir`).
- **나중에 통합할 위치 (제안, 통합 조사 기준)**: Step 1 다음, `our_method/pipeline/sam3d_asset_generation.py`가 SAM 3D 입력을 만드는 곳(105~111행 근처) 앞에서 occfill을 부르고, `step_1_5_output/occlusion.json`과 물체별 `rgb_filled.png`·`amodal_mask.png`를 SAM 3D 입력으로 사용. 통합 전에 정할 것: 채우기 기준(`occluded` 또는 `large_occlusion`), 받침 오검출 처리, 이름 없는 가림 처리, 마스크 해상도(팀 1600 px vs 입력 1024 px).

---

## 10. 라이선스와 제3자 고지

- occfill 자체 코드의 라이선스는 아직 정하지 않았습니다 (레포 정책에 따름).
- **`third_party/synergyamodal/synergy_worker.py`는 SynergyAmodal 코드를 고친 것이라 CC BY-NC-SA 4.0입니다** — 비상업적 연구 목적만, 출처 표시, 이 파일을 고치면 같은 라이선스로 공유 (`third_party/synergyamodal/LICENSE.md`). 레포의 다른 파일에는 적용되지 않습니다. 상업적 용도라면 이 폴더를 빼고 원 저장소에서 받아 쓰세요.
- `workers/omnidc_worker.py`는 OMNI-DC 코드 일부를 고친 것 (BSD 3-Clause, Copyright (c) 2024 Princeton University).
- LaMa(simple-lama-inpainting, Apache-2.0), MoGe(MIT), GroundingDINO·SAM 2(Apache-2.0)는 설치된 패키지를 부르기만 합니다. 가중치는 이 레포에 포함하지 않습니다 (SD2 inpainting은 CreativeML Open RAIL++-M 사용 제한 있음).
- 전체 고지와 OMNI-DC 라이선스 원문: `THIRD_PARTY_NOTICES.md`.

---

## 폴더

| 폴더 | 내용 |
|---|---|
| `occfill/` | 오케스트레이터: CLI, 설정, 마스크 출처, 가려짐 판단, 깊이 계산, 파이프라인 |
| `workers/` | 모델별 하위 프로세스: lama, omnidc, moge, team_step1_detect, gsam, gpt_objects |
| `third_party/synergyamodal/` | SynergyAmodal 워커 (CC BY-NC-SA 4.0) |
| `stubs/omnidc/` | OMNI-DC용 import 전용 mmcv/mmseg 대체 모듈 |
| `eval/` | 검증 스크립트와 그림 (`verify_previous.py`, `verify_auto.py`, `verify_fix.py`, `make_fig.py`; 이전 결과 경로는 `previous_paths.example.json`) |
| `seraph/` | 세라프 클러스터 전용 SAM3 텍스트 마스크 (계정 값은 템플릿 자리표시자) |
