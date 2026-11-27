# SAPIEN 전용 환경

현재 Python은 `/home/yeocy/Downloads/myanaconda/envs/airlab_sapien/bin/python`이다. `bgsplat`의 Torch, gsplat, LaMa 패키지를 공유하는 venv이며, SAPIEN과 Open3D는 이 환경에 설치되어 있다. 저장소의 Robomimic 및 ML 모델 소스는 `.pth`로 등록했다. 필요한 ML Python 패키지는 기존 `acdc`에서 전용 환경으로 **복사**했다. `acdc`는 삭제하거나 수정하지 않았으며 실행 시 `acdc` 또는 `xsim` Python을 호출하지 않는다.

공개 `ACDC.run`을 다른 Python에서 호출해도 RGB-D/Step 1 장면 생성 하위 프로세스는 전용 환경을 사용한다. 설치 경로가 다르면 `SAPIEN_PYTHON=/path/to/airlab_sapien/bin/python`으로 지정한다. Python 심볼릭 링크를 실제 `bgsplat` 실행 파일로 풀면 전용 환경에만 설치한 패키지가 빠지므로, 링크 경로 그대로 실행해야 한다.

재생성할 때는 아래 명령을 사용한다. 공유 기반인 `bgsplat`을 유지해야 한다.

저장소 루트의 `./install.sh`는 이제 `sapien_porting/setup_env.sh`를 실행한다. 이전의 OmniGibson 설치 단계는 제거했다. 기본 전용 환경 경로를 바꾸려면 `SAPIEN_ENV_DIR`, 공유 기반 Python을 바꾸려면 `BGSPLAT_PYTHON`을 지정한다.

```bash
/home/yeocy/Downloads/myanaconda/envs/bgsplat/bin/python -m venv --system-site-packages \
  /home/yeocy/Downloads/myanaconda/envs/airlab_sapien
/home/yeocy/Downloads/myanaconda/envs/airlab_sapien/bin/python -m pip install \
  'sapien==3.0.0b1' 'trimesh==4.10.1' 'open3d==0.19.0' \
  'fast-simplification==0.2.0' 'xatlas==0.0.11'
/home/yeocy/Downloads/myanaconda/envs/airlab_sapien/bin/python \
  sapien_porting/sync_local_ml_deps.py
```

`sync_local_ml_deps.py`는 `acdc`의 선택된 패키지만 읽어 복사한다. 네트워크 없이 재구성하려면 원래 `acdc` 설치, 저장소의 `deps/` 모델 소스, `checkpoints/`의 GroundingDINO·SAM2·DepthAnything 체크포인트와 로컬 Torch Hub 모델 캐시가 있어야 한다. FAISS는 기존 바이너리가 NumPy 2와 호환되지 않아 저장소의 `our_method.utils.faiss_compat`가 해당 사용 범위의 L2 검색을 수행한다. 단일 RGB의 GPT 호출에는 별도 API 키가 필요하다.

파이프라인에서 로컬 단계 간 데이터는 `scene_info.json`/`camera_info.json`(포즈와 카메라), PNG/NPY(사진·깊이·마스크), GLB(SAM3D 원격 결과), NPZ(로컬 메시·레이어), PLY(GS), OBJ/MTL/PNG(SAPIEN 렌더 메시)를 사용한다. 원격 SAM3D 서비스와의 경계는 PNG 이미지 + NPY 마스크 입력, GLB 메시 출력이다. 이 서비스의 별도 실행 환경은 SAPIEN 환경에 합치지 않았다.

검증 명령:

```bash
/home/yeocy/Downloads/myanaconda/envs/airlab_sapien/bin/python -c \
  'import sapien, gsplat, open3d, trimesh; print(sapien.__version__)'
```
