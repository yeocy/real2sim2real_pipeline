"""
depth_fill.py — 실측 depth 의 구멍(0/NaN)을 OMNI-DC(occfill 의 depth completion, 세라프)로 채운다.

L515 같은 실측 센서는 검은/반사/투명 표면에서 depth 가 비어 있다 (KIST 실측 씬: 전체 40%, 인덕션 82%, 냄비 41%).
실측값이 있는 픽셀은 그대로 두고 구멍만 OMNI-DC 예측으로 채운다 (OMNI-DC 는 RGB + 성긴 depth -> 조밀 depth).
결과: <inputs>/camera_depth_filled.npy ((H, W, 1), m), camera_depth_filled_mask.png (채운 픽셀), camera_depth_filled.png (미리보기)
빌더(sam3d_asset_builder.py)는 spec 의 depth_file 로 이 파일을 크기 측정(mesh)과 정렬(align)에 쓴다.

사용: python -m our_method.utils.depth_fill <inputs_dir>
"""
import json
import os
import shutil
import sys
import time

import cv2
import numpy as np

FILLED = "camera_depth_filled.npy"
MAX_DEV_M = 0.10     # 주변 실측을 이어 붙인 기준과 이만큼 넘게 다른 예측은 믿지 않는다 (구멍으로 남긴다)


def merge_prediction(dep, hole, pred, max_dev=MAX_DEV_M):
    """구멍만 예측으로 채운다. 단, 주변 실측 depth 를 이어 붙인 기준(cv2.inpaint)과 max_dev 넘게 다른 예측은
    버리고 0(모름)으로 남긴다. KIST 실측: 검은 유리 인덕션 구멍을 OMNI-DC 가 3.9 m(바닥/배경)로 채워 크기 측정이
    9 배로 커졌다. 측정/정렬은 0 을 무시하므로 버린 픽셀은 쓰지 않는다.
    Returns: (filled (H,W) float32, rejected (H,W) bool)"""
    valid = ~hole
    scale = float(np.percentile(dep[valid], 99)) if valid.any() else 1.0
    d8 = np.clip(dep / max(scale, 1e-6) * 65535, 0, 65535).astype(np.uint16)
    ref = cv2.inpaint(cv2.resize(d8, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST),
                      cv2.resize(hole.astype(np.uint8), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST), 5,
                      cv2.INPAINT_TELEA)
    ref = cv2.resize(ref, (dep.shape[1], dep.shape[0]), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 65535 * scale
    rejected = hole & (np.abs(pred - ref) > max_dev)
    filled = np.where(hole & ~rejected, pred, np.where(hole, 0.0, dep)).astype(np.float32)
    return filled, rejected


def fill_depth_holes(inputs_dir, out_name=FILLED, force=False):
    from our_method.pipeline.occlusion_fill import SERAPH, OCCFILL_ROOT, _rsync, _ssh
    out = os.path.join(inputs_dir, out_name)
    if os.path.exists(out) and not force:
        return out
    sc = SERAPH
    rgb = os.path.join(inputs_dir, "camera_rgb.png")
    dep = np.load(os.path.join(inputs_dir, "camera_depth.npy"))
    dep = (dep[..., 0] if dep.ndim == 3 else dep).astype(np.float32)
    hole = ~np.isfinite(dep) | (dep <= 1e-3)
    dep_in = np.where(hole, 0.0, dep).astype(np.float32)
    job = f"depthfill_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    rjob = f"{sc['root']}/jobs/{job}"
    up = os.path.join(inputs_dir, "_depthfill_upload")
    shutil.rmtree(up, ignore_errors=True)
    os.makedirs(up)
    shutil.copy(rgb, f"{up}/rgb.png")
    np.save(f"{up}/depth.npy", dep_in)
    cfg_omni = f"{sc['root']}/repos/OMNI-DC/src"
    script = "\n".join([
        "#!/bin/bash", "#SBATCH -J depthfill", f"#SBATCH -p {sc['partition']}", f"#SBATCH -q {sc['qos']}",
        f"#SBATCH --gres={sc['gres']}", "#SBATCH -c 4", "#SBATCH --mem=32G", "#SBATCH -t 00:30:00",
        f"#SBATCH -o {rjob}/slurm.out",
        f"export HF_HOME={sc['root']}/hf_cache TORCH_HOME={sc['root']}/torch_cache PYTHONUNBUFFERED=1",
        f"export PYTHONPATH={sc['root']}/code/stubs/omnidc",
        f"cd {cfg_omni}",
        f"{sc['root']}/envs/oa_omnidc/bin/python {sc['root']}/code/workers/omnidc_worker.py zuoym15/OMNI-DC "
        f"{rjob}/in/rgb.png {rjob}/in/depth.npy {rjob}/out/pred.npy",
        'echo "exit $?"']) + "\n"
    open(f"{up}/job.sbatch", "w").write(script)
    _ssh(sc["host"], f"mkdir -p {rjob}/in {rjob}/out {sc['root']}/code")
    _rsync(OCCFILL_ROOT + "/", f"{sc['host']}:{sc['root']}/code/", "--delete", "--exclude", "config.yaml",
           "--exclude", "__pycache__", "--exclude", "out/")
    _rsync(up + "/", f"{sc['host']}:{rjob}/in/")
    jid = _ssh(sc["host"], f"sbatch --parsable {rjob}/in/job.sbatch").split(";")[0]
    print(f"[depth_fill] 세라프 OMNI-DC 작업 {jid} ({hole.mean():.0%} 구멍)", flush=True)
    while _ssh(sc["host"], f"squeue -h -j {jid} -o %T", check=False):
        time.sleep(sc["poll_s"])
    _rsync(f"{sc['host']}:{rjob}/out/", up + "/out/")
    _rsync(f"{sc['host']}:{rjob}/slurm.out", up + "/slurm.out")
    pred_p = f"{up}/out/pred.npy"
    if not os.path.exists(pred_p):
        raise RuntimeError(f"[depth_fill] OMNI-DC 실패, 로그: {up}/slurm.out")
    pred = np.load(pred_p).astype(np.float32)
    filled, rejected = merge_prediction(dep, hole, pred)
    np.save(out, filled[..., None])
    cv2.imwrite(os.path.join(inputs_dir, out_name.replace(".npy", "_mask.png")), hole.astype(np.uint8) * 255)
    vis = np.clip(filled / max(np.percentile(filled, 99), 1e-3), 0, 1)
    cv2.imwrite(os.path.join(inputs_dir, out_name.replace(".npy", ".png")),
                cv2.applyColorMap((vis * 255).astype(np.uint8), cv2.COLORMAP_TURBO))
    # 실측이 있는 픽셀에서 예측이 얼마나 맞는지 (채운 값의 신뢰도 참고)
    err = np.abs(pred[~hole] - dep[~hole])
    json.dump({"hole_frac": float(hole.mean()), "rejected_frac_of_holes": float(rejected.sum() / max(hole.sum(), 1)), "pred_vs_measured_abs_err_median_m": float(np.median(err)),
               "pred_vs_measured_abs_err_p90_m": float(np.percentile(err, 90)), "job": jid},
              open(os.path.join(inputs_dir, out_name.replace(".npy", ".json")), "w"), indent=1)
    print(f"[depth_fill] 저장 {out} (실측 픽셀에서 예측 오차 중앙값 {np.median(err) * 1000:.1f} mm)")
    return out


def remerge(inputs_dir, out_name=FILLED):
    """세라프를 다시 돌리지 않고 저장된 OMNI-DC 예측으로 병합만 다시 한다."""
    dep = np.load(os.path.join(inputs_dir, "camera_depth.npy"))
    dep = (dep[..., 0] if dep.ndim == 3 else dep).astype(np.float32)
    hole = ~np.isfinite(dep) | (dep <= 1e-3)
    dep = np.where(hole, 0.0, dep)
    pred = np.load(os.path.join(inputs_dir, "_depthfill_upload", "out", "pred.npy")).astype(np.float32)
    filled, rejected = merge_prediction(dep, hole, pred)
    np.save(os.path.join(inputs_dir, out_name), filled[..., None])
    meta_p = os.path.join(inputs_dir, out_name.replace(".npy", ".json"))
    meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
    meta.update(rejected_frac_of_holes=float(rejected.sum() / max(hole.sum(), 1)), max_dev_m=MAX_DEV_M)
    json.dump(meta, open(meta_p, "w"), indent=1)
    print(f"[depth_fill] 병합 다시: 구멍 {hole.mean():.0%} 중 {rejected.sum() / max(hole.sum(), 1):.0%} 는 예측을 버리고 0 으로 남김")


if __name__ == "__main__":
    if "--remerge" in sys.argv:
        remerge(sys.argv[1])
    else:
        fill_depth_holes(sys.argv[1], force="--force" in sys.argv)
