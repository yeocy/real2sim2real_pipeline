"""실측 깊이 맵의 빈 곳(0/NaN)을 OMNI-DC 깊이 보완 모델로 채워서 갈아끼운다.

RealSense 같은 센서는 금속, 투명, 먼 표면에서 깊이가 빈다. 빈 깊이는 물체 크기 측정을 틀리게 하고(금속 냄비),
배경 Gaussian Splatting 을 망가뜨린다. 측정값이 있는 픽셀은 그대로 두고 빈 픽셀만 예측으로 채운다.

OMNI-DC 는 세라프 클러스터(ssh 호스트 ariel)에 이미 설치된 환경에서 Slurm 작업으로 돈다. 클러스터에 닿지 않거나
작업이 실패하면 주변 깊이를 이어 붙이는 OpenCV 인페인팅으로 채운다 (파이프라인이 멈추지 않게).

    python depth_fill.py INPUT_DIR        # INPUT_DIR/camera_depth.npy 를 채운 것으로 바꾸고 원본은 camera_depth_raw.npy 로 둔다
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

CLUSTER = {"host": "ariel", "root": "/ceph_data/ducksdud08/occfill", "partition": "batch_grad",
           "qos": "qos_ducksdud08_2026_2", "gres": "gpu:normal:1", "poll_s": 20, "timeout_s": 1800}
MIN_HOLE_FRACTION = 0.005     # 빈 픽셀이 이보다 적으면 채우지 않는다
RAW_NAME = "camera_depth_raw.npy"


def _ssh(command: str, check: bool = True, timeout: int = 120) -> str:
    result = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", CLUSTER["host"], command],
                            capture_output=True, text=True, timeout=timeout)
    if check and result.returncode != 0:
        raise RuntimeError(f"ssh failed: {command}\n{result.stderr.strip()}")
    return result.stdout.strip()


def _rsync(source: str, target: str) -> None:
    subprocess.run(["rsync", "-az", "-e", "ssh -o BatchMode=yes -o ConnectTimeout=20", source, target],
                   check=True, timeout=600)


def _omnidc(rgb_path: Path, depth: np.ndarray) -> np.ndarray:
    """RGB 와 성긴 깊이(빈 곳 0)를 클러스터에 올려 조밀한 깊이 예측을 받는다."""
    root = CLUSTER["root"]
    job = f"depthfill_sapien_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    remote = f"{root}/jobs/{job}"
    with tempfile.TemporaryDirectory() as local:
        local = Path(local)
        shutil.copy(rgb_path, local / "rgb.png")
        np.save(local / "depth.npy", depth.astype(np.float32))
        (local / "job.sbatch").write_text("\n".join([
            "#!/bin/bash", "#SBATCH -J depthfill", f"#SBATCH -p {CLUSTER['partition']}", f"#SBATCH -q {CLUSTER['qos']}",
            f"#SBATCH --gres={CLUSTER['gres']}", "#SBATCH -c 4", "#SBATCH --mem=32G", "#SBATCH -t 00:30:00",
            f"#SBATCH -o {remote}/slurm.out",
            f"export HF_HOME={root}/hf_cache TORCH_HOME={root}/torch_cache PYTHONUNBUFFERED=1",
            f"export PYTHONPATH={root}/code/stubs/omnidc",
            f"cd {root}/repos/OMNI-DC/src",
            f"{root}/envs/oa_omnidc/bin/python {root}/code/workers/omnidc_worker.py zuoym15/OMNI-DC "
            f"{remote}/in/rgb.png {remote}/in/depth.npy {remote}/out/pred.npy",
            'echo "exit $?"']) + "\n")
        _ssh(f"mkdir -p {remote}/in {remote}/out")
        _rsync(str(local) + "/", f"{CLUSTER['host']}:{remote}/in/")
        job_id = _ssh(f"sbatch --parsable {remote}/in/job.sbatch").split(";")[0]
        print(f"[depth-fill] OMNI-DC job {job_id} submitted", flush=True)
        deadline = time.time() + CLUSTER["timeout_s"]
        while _ssh(f"squeue -h -j {job_id} -o %T", check=False):
            if time.time() > deadline:
                _ssh(f"scancel {job_id}", check=False)
                raise TimeoutError(f"OMNI-DC job {job_id} did not finish in {CLUSTER['timeout_s']} s")
            time.sleep(CLUSTER["poll_s"])
        _rsync(f"{CLUSTER['host']}:{remote}/out/", str(local / "out") + "/")
        prediction = local / "out" / "pred.npy"
        if not prediction.is_file():
            raise RuntimeError(f"OMNI-DC produced no prediction (see {remote}/slurm.out on {CLUSTER['host']})")
        return np.load(prediction).astype(np.float32)


def _neighbour_fill(depth: np.ndarray, hole: np.ndarray) -> np.ndarray:
    scale = float(np.percentile(depth[~hole], 99))
    encoded = np.clip(depth / scale * 65535, 0, 65535).astype(np.uint16)
    return cv2.inpaint(encoded, hole.astype(np.uint8), 5, cv2.INPAINT_NS).astype(np.float32) / 65535 * scale


def fill_depth(inputs_dir: Path, force: bool = False) -> dict:
    """inputs_dir/camera_depth.npy 를 채운 깊이로 바꾼다. 원본은 camera_depth_raw.npy 에 남긴다."""
    inputs_dir = Path(inputs_dir)
    depth_path, raw_path = inputs_dir / "camera_depth.npy", inputs_dir / RAW_NAME
    report_path = inputs_dir / "camera_depth_fill.json"
    if raw_path.is_file() and report_path.is_file() and not force:
        return json.loads(report_path.read_text())
    original = np.load(raw_path if raw_path.is_file() else depth_path)
    depth = (original[..., 0] if original.ndim == 3 else original).astype(np.float32)
    hole = ~np.isfinite(depth) | (depth <= 1e-3)
    report = {"hole_fraction": float(hole.mean())}
    if hole.mean() < MIN_HOLE_FRACTION:
        report["method"] = "none (no holes)"
        report_path.write_text(json.dumps(report, indent=2))
        return report
    sparse = np.where(hole, 0.0, depth).astype(np.float32)
    try:
        prediction = _omnidc(inputs_dir / "camera_rgb.png", sparse)
        if prediction.shape != depth.shape:
            prediction = cv2.resize(prediction, depth.shape[::-1], interpolation=cv2.INTER_LINEAR)
        error = np.abs(prediction[~hole] - depth[~hole])
        report.update(method="omnidc", prediction_error_median_m=float(np.median(error)),
                      prediction_error_p90_m=float(np.percentile(error, 90)))
        fill = prediction
    except Exception as failure:  # noqa: BLE001 - 클러스터 문제로 파이프라인을 멈추지 않는다
        print(f"[depth-fill] OMNI-DC unavailable ({failure}); filling from neighbouring depth instead", flush=True)
        report.update(method="neighbour_inpaint", omnidc_error=str(failure)[:300])
        fill = _neighbour_fill(sparse, hole)
    filled = np.where(hole, fill, depth).astype(np.float32)
    remaining = ~np.isfinite(filled) | (filled <= 1e-3)
    if remaining.any():
        filled = np.where(remaining, _neighbour_fill(np.where(remaining, 0, filled), remaining), filled)
    if not raw_path.is_file():
        shutil.copy2(depth_path, raw_path)
    np.save(depth_path, filled[..., None] if original.ndim == 3 else filled)
    cv2.imwrite(str(inputs_dir / "camera_depth_fill_mask.png"), hole.astype(np.uint8) * 255)
    report["filled_range_m"] = [float(filled[hole].min()), float(filled[hole].max())]
    report_path.write_text(json.dumps(report, indent=2))
    print(f"[depth-fill] {report['method']}: filled {hole.mean() * 100:.1f}% of the depth map", flush=True)
    return report


if __name__ == "__main__":
    print(json.dumps(fill_depth(Path(sys.argv[1]), force="--force" in sys.argv), indent=2))
