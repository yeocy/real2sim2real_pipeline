"""
occlusion_fill.py — Step 1.5 앞단: 가려진 물체의 숨은 부분(색 + 완성 윤곽)을 채워 SAM3D 입력으로 쓴다.

occfill 모듈(레포의 occfill/, README 참고)을 부른다. occfill 코드는 고치지 않는다.
모델(SynergyAmodal, LaMa, OMNI-DC)은 기본으로 세라프 클러스터에서 sbatch 로 돌린다 (backend: seraph).
  입력(RGB, depth, camera, Step 1 마스크)과 로컬 occfill/ 코드를 올리고 -> 작업 제출 -> 끝날 때까지 기다림 -> 결과 회수.
  세라프 쪽 env/가중치/설정: <root>/{envs/oa_*, repos/, hf_cache/, weights/, config.yaml}, 설치는 <root>/setup.sh
  1) Step 1 마스크(--step1-dir)와 입력 depth 로 물체별 가려짐을 판단한다 (occfill.occlusion.judge, GPT 호출 없음)
  2) keep 된 물체 중 가려짐 기준(fill_when)을 넘는 것만 --target 으로 채운다
       SynergyAmodal -> 완성 윤곽, LaMa -> 숨은 부분 색, OMNI-DC -> 깊이 (깊이는 지금 SAM3D 에 쓰지 않는다)
  3) 결과 <save_dir>/occfill/objects/<검출이름>/{rgb_filled.png, amodal_mask.png, filled_rgb_mask.png}

SAM3D 입력으로 바꾸는 것은 SAM3D 이미지와 마스크뿐이다. 실치수(mesh), 정렬(align), overview 는 depth 와 맞아야 하므로
지금처럼 보이는 마스크(sam3/<stem>/<검출>.npy)를 쓴다.

config (pipeline.SAM3DAssetGenerator.call.occfill, 없으면 기본값으로 켜짐):
  enabled: true
  fill_when: large_occlusion     # large_occlusion (띠의 10% 이상 가림, 받침 오검출 1~2% 는 제외) | occluded | all
  min_added: 0.05               # 완성 윤곽이 보이는 마스크보다 이 비율 미만으로만 늘면 그 물체는 원래 입력을 쓴다
                                 # (실제로 안 가려진 물체를 가림으로 잘못 판단했을 때 LaMa 가 가장자리만 흐리게 만든다)
  backend: seraph                # seraph (세라프 sbatch) | local (이 컴퓨터, occfill/config.yaml 필요)
  config: null                   # local: occfill 설정 파일. null = occfill/config.yaml
  use_cache: true                # 같은 대상이면 이전 occfill 결과를 다시 쓴다
  seraph:                        # backend: seraph (아래가 기본값)
    host: ariel                  # ~/.ssh/config 의 Host (키 로그인)
    root: /ceph_data/ducksdud08/occfill
    partition: batch_grad
    qos: qos_ducksdud08_2026_2
    gres: gpu:normal:1
    mem: 48G                     # SynergyAmodal 이 15.5 GB 체크포인트를 CPU 에서 읽는다
    time: "01:00:00"
    poll_s: 30
"""
import json
import os
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
from loguru import logger as log

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OCCFILL_ROOT = os.path.join(REPO, "occfill")
FILL_WHEN = ("large_occlusion", "occluded", "all")
SERAPH = {"host": "ariel", "root": "/ceph_data/ducksdud08/occfill", "partition": "batch_grad",
          "qos": "qos_ducksdud08_2026_2", "gres": "gpu:normal:1", "mem": "48G", "time": "01:00:00", "poll_s": 30}


def occfill_call(call):
    """SAM3DAssetGenerator.call 의 occfill 설정 (기본값을 채운다)"""
    c = {"enabled": True, "fill_when": "large_occlusion", "min_added": 0.05, "backend": "seraph", "config": None,
         "use_cache": True}
    user = dict(call.get("occfill") or {})
    c["seraph"] = {**SERAPH, **(user.pop("seraph", None) or {})}
    c.update(user)
    if c["fill_when"] not in FILL_WHEN:
        raise ValueError(f"occfill.fill_when 은 {FILL_WHEN} 중 하나: {c['fill_when']}")
    if c["backend"] not in ("seraph", "local"):
        raise ValueError(f"occfill.backend 는 seraph 또는 local: {c['backend']}")
    return c


def _occfill_modules():
    if OCCFILL_ROOT not in sys.path:
        sys.path.insert(0, OCCFILL_ROOT)
    from occfill import config as C, masks as M
    from occfill.io import load_depth
    from occfill.occlusion import judge
    return C, M, load_depth, judge


class OcclusionFiller:
    def __call__(self, step_1_dir, keep_names, inputs_dir, out_dir, fill_when="large_occlusion",
                 min_added=0.05, backend="seraph", seraph=None, config_path=None, use_cache=True):
        """
        Args:
            step_1_dir (str): Step 1 출력 폴더 (step_1_detected_categories.json, segmented_objects/)
            keep_names (list of str): 필터가 keep 한 검출 이름. 이 중에서만 채운다
            inputs_dir (str): camera_rgb.png, camera_depth.npy, camera_info.json 이 있는 입력 폴더
            out_dir (str): occfill 출력 폴더
            backend (str): seraph (세라프 sbatch) | local
            seraph (dict): backend=seraph 접속/작업 설정 (SERAPH 기본값 위에 덮는다)

        Returns:
            dict: {검출 이름: occfill 물체 출력 폴더} (채운 물체만)
        """
        C, M, load_depth, judge = _occfill_modules()
        config_path = os.path.abspath(config_path) if config_path else os.path.join(OCCFILL_ROOT, "config.yaml")
        if backend == "local" and not os.path.exists(config_path):
            raise FileNotFoundError(
                f"[occfill] 설정 파일이 없다: {config_path} (occfill/config.example.yaml 을 복사해 env/가중치 경로를 "
                f"적을 것. 끄려면 SAM3DAssetGenerator.call.occfill.enabled: false)")
        # 가려짐 판단 규칙: 로컬 설정이 있으면 그것, 없으면 occfill 기본값 (세라프 config.yaml 도 기본값을 쓴다)
        cfg = C.load(config_path if os.path.exists(config_path) else None)

        depth_path = os.path.join(inputs_dir, "camera_depth.npy")
        camera_path = os.path.join(inputs_dir, "camera_info.json")
        depth = load_depth(depth_path)
        # occfill 은 RGB 와 depth 크기가 같아야 한다. 입력 RGB 가 다르면 depth 크기로 맞춘 사본을 쓴다
        os.makedirs(out_dir, exist_ok=True)
        rgb_path = os.path.join(inputs_dir, "camera_rgb.png")
        rgb = cv2.imread(rgb_path)
        if rgb.shape[:2] != depth.shape:
            rgb_path = os.path.join(out_dir, "input_rgb.png")
            cv2.imwrite(rgb_path, cv2.resize(rgb, depth.shape[::-1], interpolation=cv2.INTER_AREA))

        # 1) 가려짐 판단 (occfill 과 같은 규칙, 같은 마스크)
        objs, _ = M.from_step1_dir(step_1_dir, depth.shape)
        judg = {n: judge(n, objs[n], {k: v for k, v in objs.items() if k != n}, depth, cfg["occlusion"])
                for n in keep_names if n in objs}
        if fill_when == "all":
            targets = sorted(judg)
        else:
            targets = sorted(n for n, r in judg.items() if r[fill_when])
        for n, r in judg.items():
            occ = ", ".join(f"{o['name']}({o['ring_share']:.0%})" for o in r["occluders"]) or "-"
            log.info(f"[occfill] {n:20s} 가림 {r['occluding_share']:5.1%}  가린 물체: {occ}"
                     f"{'  -> 채움' if n in targets else ''}")
        if not targets:
            log.info(f"[occfill] 채울 물체 없음 (기준 {fill_when})")
            return {}

        # 2) 채우기 (같은 대상의 결과가 있으면 재사용)
        summary_path = os.path.join(out_dir, "summary.json")
        obj_dir = lambda n: os.path.join(out_dir, "objects", n)
        done = use_cache and os.path.exists(summary_path) and \
            sorted(json.load(open(summary_path)).get("targets", [])) == targets and \
            all(os.path.exists(os.path.join(obj_dir(n), "amodal_mask.png")) for n in targets)
        if done:
            log.info(f"[occfill] 같은 대상의 결과가 있다 -> 재사용: {out_dir}")
        else:
            log.info(f"[occfill] {len(targets)}개 물체 채우기 ({backend}): {targets}")
            if backend == "seraph":
                _run_seraph({**SERAPH, **(seraph or {})}, rgb_path, depth_path, camera_path, step_1_dir, targets,
                            out_dir)
            else:
                cmd = [sys.executable, "-m", "occfill", "--rgb", os.path.abspath(rgb_path),
                       "--depth", os.path.abspath(depth_path), "--camera", os.path.abspath(camera_path),
                       "--out", os.path.abspath(out_dir), "--config", config_path,
                       "--step1-dir", os.path.abspath(step_1_dir)]
                for n in targets:
                    cmd += ["--target", n]
                ret = subprocess.run(cmd, cwd=OCCFILL_ROOT).returncode
                if ret != 0:
                    raise RuntimeError(f"[occfill] 실패 (exit {ret}), 로그: {os.path.join(out_dir, 'workers.log')}")
            missing = [n for n in targets if not os.path.exists(os.path.join(obj_dir(n), "amodal_mask.png"))]
            if missing:
                raise RuntimeError(f"[occfill] 결과가 없는 물체: {missing} ({out_dir})")
        per = json.load(open(summary_path)).get("per_object", {})
        used = {}
        for n in targets:
            p = per.get(n, {})
            added = (p.get("amodal_px", 0) - p.get("visible_px", 0)) / max(p.get("visible_px", 1), 1)
            if added < min_added:
                log.info(f"[occfill] {n}: 완성 윤곽이 {added:+.1%} 만 늘었다 (< {min_added:.0%}) -> 원래 입력 사용")
            else:
                log.info(f"[occfill] {n}: 완성 윤곽 {added:+.1%} ({p.get('synergy', {}).get('used')}) -> SAM3D 입력으로 사용")
                used[n] = obj_dir(n)
        return used


def _ssh(host, cmd, check=True):
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", host, cmd], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"[occfill] ssh {host} 실패: {cmd}\n{r.stderr.strip()}")
    return r.stdout.strip()


def _rsync(src, dst, *opts):
    r = subprocess.run(["rsync", "-az", *opts, src, dst], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"[occfill] rsync 실패: {src} -> {dst}\n{r.stderr.strip()}")


def _run_seraph(sc, rgb_path, depth_path, camera_path, step_1_dir, targets, out_dir):
    """세라프에서 occfill 을 sbatch 로 돌리고 결과를 out_dir 로 받아온다."""
    host, root = sc["host"], sc["root"]
    job = f"{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    rjob = f"{root}/jobs/{job}"
    # 올릴 것: 입력 3개 + Step 1 마스크 (step_1_detected_categories.json, segmented_objects/*_nonprojected_mask.png)
    up = os.path.join(out_dir, "_seraph_upload")
    shutil.rmtree(up, ignore_errors=True)
    os.makedirs(os.path.join(up, "step_1_output", "segmented_objects"))
    for src, name in ((rgb_path, "rgb.png"), (depth_path, "depth.npy"), (camera_path, "camera_info.json")):
        shutil.copy(src, os.path.join(up, name))
    shutil.copy(os.path.join(step_1_dir, "step_1_detected_categories.json"), os.path.join(up, "step_1_output"))
    seg = os.path.join(step_1_dir, "segmented_objects")
    for f in os.listdir(seg):
        if f.endswith("_nonprojected_mask.png"):
            shutil.copy(os.path.join(seg, f), os.path.join(up, "step_1_output", "segmented_objects"))
    tgt = " ".join(f"--target {n}" for n in targets)
    script = f"""#!/bin/bash
#SBATCH -J occfill
#SBATCH -p {sc['partition']}
#SBATCH -q {sc['qos']}
#SBATCH --gres={sc['gres']}
#SBATCH -c 4
#SBATCH --mem={sc['mem']}
#SBATCH -t {sc['time']}
#SBATCH -o {rjob}/slurm.out
set -o pipefail
echo "NODE $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
export HF_HOME={root}/hf_cache TORCH_HOME={root}/torch_cache PYTHONUNBUFFERED=1
cd {root}/code
{root}/envs/oa_lama/bin/python -m occfill --rgb {rjob}/in/rgb.png --depth {rjob}/in/depth.npy \
    --camera {rjob}/in/camera_info.json --step1-dir {rjob}/in/step_1_output --out {rjob}/out \
    --config {root}/config.yaml {tgt}
echo "exit $?"
"""
    with open(os.path.join(up, "job.sbatch"), "w") as f:
        f.write(script)
    # 코드는 매번 로컬 occfill/ 와 맞춘다 (세라프 config.yaml 은 건드리지 않는다)
    _ssh(host, f"mkdir -p {rjob}/in {root}/code")
    _rsync(OCCFILL_ROOT + "/", f"{host}:{root}/code/", "--delete", "--exclude", "config.yaml",
           "--exclude", "__pycache__", "--exclude", "out/")
    _rsync(up + "/", f"{host}:{rjob}/in/")
    jid = _ssh(host, f"sbatch --parsable {rjob}/in/job.sbatch").split(";")[0]
    log.info(f"[occfill] 세라프 작업 {jid} 제출 ({host}:{rjob}), 끝날 때까지 기다린다")
    t0, last = time.time(), None
    while True:
        st = _ssh(host, f"squeue -h -j {jid} -o %T", check=False)
        if not st:
            break
        if st != last:
            log.info(f"[occfill] 작업 {jid}: {st}")
            last = st
        time.sleep(sc["poll_s"])
    state = _ssh(host, f"sacct -n -X -j {jid} -o State", check=False).split()
    os.makedirs(out_dir, exist_ok=True)
    _rsync(f"{host}:{rjob}/out/", out_dir + "/")
    _rsync(f"{host}:{rjob}/slurm.out", os.path.join(out_dir, "seraph_slurm.out"))
    log.info(f"[occfill] 작업 {jid} 끝 ({state[0] if state else '?'}, {time.time() - t0:.0f}s), "
             f"로그: {os.path.join(out_dir, 'seraph_slurm.out')}")
    if not os.path.exists(os.path.join(out_dir, "summary.json")):
        raise RuntimeError(f"[occfill] 세라프 작업 {jid} 실패 ({state[0] if state else '?'}), "
                           f"로그: {os.path.join(out_dir, 'seraph_slurm.out')}, {os.path.join(out_dir, 'workers.log')}")
    shutil.rmtree(up, ignore_errors=True)


def sam3d_input(obj_dir, image):
    """occfill 결과를 SAM3D 입력 해상도로 옮긴다.

    채운 영역(filled_rgb_mask)만 occfill RGB 를 키워서 덮고 나머지는 SAM3D 원본 이미지(고해상도일 수 있다)를 그대로 쓴다.

    Args:
        obj_dir (str): occfill objects/<검출이름> 폴더
        image (np.ndarray): SAM3D 입력 이미지 (BGR, H x W x 3)

    Returns:
        (np.ndarray, np.ndarray): 채운 이미지 (BGR), 완성 윤곽 마스크 (bool, H x W)
    """
    h, w = image.shape[:2]
    filled = cv2.imread(os.path.join(obj_dir, "rgb_filled.png"))
    hole = cv2.imread(os.path.join(obj_dir, "filled_rgb_mask.png"), cv2.IMREAD_GRAYSCALE)
    amodal = cv2.imread(os.path.join(obj_dir, "amodal_mask.png"), cv2.IMREAD_GRAYSCALE)
    filled = cv2.resize(filled, (w, h), interpolation=cv2.INTER_CUBIC)
    hole = cv2.resize(hole, (w, h), interpolation=cv2.INTER_NEAREST) > 127
    amodal = cv2.resize(amodal, (w, h), interpolation=cv2.INTER_NEAREST) > 127
    return np.where(hole[..., None], filled, image), amodal
