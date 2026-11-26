"""Match existing USD albedo textures to segmented input RGB using camera-matched renders.

Uses monotonic RGB tone curves: geometry, poses, UVs, and black/white endpoints
remain unchanged. Every fit is checked by a fresh renderer process (no texture cache).
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
COLOR_MATCH_METHOD = 'segmentation_render_independent_rgb_median_gamma_v2'


def refresh_matching_previews(task):
    """Keep cached matching collages consistent with the updated pool renders."""
    from PIL import Image
    count = 0
    for meta in (task / 'step_2_output').rglob('*_feature_matcher_results.json'):
        candidates = json.loads(meta.read_text()).get('candidates', [])
        vis = meta.with_name(meta.stem + '_visualization.png')
        if not candidates or not vis.exists():
            continue
        old = np.array(Image.open(vis).convert('RGB'))
        h, total_width = old.shape[:2]
        width = total_width // (len(candidates) + 2)
        if width * (len(candidates) + 2) != total_width:
            raise ValueError(f'Unexpected matching collage layout: {vis}')
        panels = [old[:, :2 * width]] + [np.array(Image.open(p).convert('RGB').resize((width, h))) for p in candidates]
        Image.fromarray(np.hstack(panels)).save(vis)
        count += 1
    for meta in (task / 'step_2_output').glob('*/cousin_results.json'):
        for i, cousin in enumerate(json.loads(meta.read_text())['cousins']):
            vis = meta.parent / 'cousin_visualization' / f'cousin{i}_visualization.png'
            if vis.exists():
                old = np.array(Image.open(vis).convert('RGB'))
                h, w = old.shape[:2]
                candidate = np.array(Image.open(cousin['snapshot']).convert('RGB').resize((w // 2, h)))
                Image.fromarray(np.hstack([old[:, :w // 2], candidate])).save(vis)
                count += 1
    return count


def color_match_ready(task_dir, config_path):
    """Ensure a cached scene has color correction for the configured object set."""
    cfg = yaml.safe_load(Path(config_path).read_text()).get('pipeline', {}).get('TextureColorMatcher', {}).get('call', {})
    if not cfg.get('enabled', False):
        return True
    try:
        task = Path(task_dir)
        scene_bytes = (task / 'step_3_output/scene_0/scene_0_info.json').read_bytes()
        si = json.loads(scene_bytes)
        targets = cfg.get('objects')
        if targets is None:
            targets = [name for name, info in si['objects'].items()
                       if not cfg.get('categories') or any(c.lower() in info['category'].lower() for c in cfg['categories'])]
        report = json.loads((task / 'color_match/report.json').read_text())
        if (not report.get('complete') or set(report['objects']) != set(targets)
                or report.get('method') != COLOR_MATCH_METHOD
                or report.get('scene_sha256') != hashlib.sha256(scene_bytes).hexdigest()):
            return False
        for name in targets:
            obj = si['objects'][name]
            tex = task / 'sam3d_pool/og_dataset/objects' / obj['category'] / obj['model'] / 'usd/textures' / f"{obj['model']}_albedo.png"
            if hashlib.sha256(tex.read_bytes()).hexdigest() != report['texture_sha256'][name]:
                return False
        return True
    except (OSError, ValueError, KeyError):
        return False


def color_renders_ready(task_dir):
    """Invalidate full-scene previews whenever any object texture changes."""
    try:
        task = Path(task_dir)
        si = json.loads((task / 'step_3_output/scene_0/scene_0_info.json').read_text())
        latest = max((task / 'sam3d_pool/og_dataset/objects' / o['category'] / o['model'] /
                      'usd/textures' / f"{o['model']}_albedo.png").stat().st_mtime for o in si['objects'].values())
        latest = max(latest, (task / 'step_3_output/scene_0/scene_0_info.json').stat().st_mtime)
        return all((task / p).stat().st_mtime >= latest for p in
                   ('scene_render/twin.png', 'scene_bg/composite/composite_input.png'))
    except (OSError, ValueError, KeyError):
        return False


def scene_previews_ready(task_dir):
    """Pose changes invalidate scene/orbit previews even with identical textures."""
    try:
        task = Path(task_dir)
        root = task / 'step_3_output/scene_0'
        si = json.loads((root / 'scene_0_info.json').read_text())
        latest = max((task / 'sam3d_pool/og_dataset/objects' / o['category'] / o['model'] /
                      'usd/textures' / f"{o['model']}_albedo.png").stat().st_mtime for o in si['objects'].values())
        latest = max(latest, (root / 'scene_0_info.json').stat().st_mtime)
        frames = list((root / 'scene_visualization').glob('vis_frame_*.png'))
        paths = frames + [root / 'scene_0_visualization.png', root / 'visualization_video.mp4',
                          task / 'scene_render/twin.png']
        return len(frames) == 110 and all(p.stat().st_mtime >= latest for p in paths)
    except (OSError, ValueError, KeyError):
        return False


def fit_gamma(reference, rendered, mask):
    if int(mask.sum()) < 100:
        raise ValueError('Too few overlapping segmented pixels to calibrate color')
    # Trim independently: changing render brightness must not change the target
    # statistic sampled from an otherwise identical observed mask.
    medians = []
    counts = []
    for image in (reference, rendered):
        lum = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        lo, hi = np.percentile(lum[mask], [10, 90])
        valid = mask & (lum >= lo) & (lum <= hi)
        if valid.sum() < 100:
            valid = mask
        medians.append(np.median(image[valid], axis=0).astype(float))
        counts.append(int(valid.sum()))
    target, actual = medians
    # Power curves preserve contrast ordering, highlights, shadows, and texture detail.
    gamma = np.log(np.clip(target / 255, .025, .975)) / np.log(np.clip(actual / 255, .025, .975))
    gamma = np.clip(gamma, .4, 2.5)
    return gamma, target, actual, min(counts)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--task_dir', required=True)
    ap.add_argument('--objects', nargs='+')
    ap.add_argument('--categories', nargs='+')
    ap.add_argument('--config', help='Read pipeline.TextureColorMatcher.call settings')
    ap.add_argument('--reset_to_original', action='store_true',
                    help='Fit from the backed-up original textures, avoiding cumulative correction')
    ap.add_argument('--iterations', type=int, default=5)
    ap.add_argument('--tolerance', type=float, default=5.0)
    args = ap.parse_args()
    if args.config:
        cfg = yaml.safe_load(Path(args.config).read_text()).get('pipeline', {}).get('TextureColorMatcher', {}).get('call', {})
        if not cfg.get('enabled', False):
            print('[color] disabled; keeping original textures', flush=True)
            return
        args.objects = cfg.get('objects', args.objects)
        args.categories = cfg.get('categories', args.categories)
        args.iterations = int(cfg.get('iterations', args.iterations))
        args.tolerance = float(cfg.get('tolerance', args.tolerance))
    task = Path(args.task_dir).resolve()
    pool, inputs = task / 'sam3d_pool', task / 'inputs'
    scene_path = task / 'step_3_output/scene_0/scene_0_info.json'
    si = json.loads(scene_path.read_text())
    if args.objects is None:
        args.objects = [name for name, info in si['objects'].items()
                        if not args.categories or any(c.lower() in info['category'].lower() for c in args.categories)]
    if not args.objects:
        raise ValueError('No reconstructed objects matched the requested color calibration targets')
    work = task / 'color_match'
    work.mkdir(exist_ok=True)
    reference = cv2.cvtColor(cv2.imread(str(inputs / 'camera_rgb.png')), cv2.COLOR_BGR2RGB)
    textures = {}
    for name in args.objects:
        info = si['objects'][name]
        usd_dir = pool / 'og_dataset/objects' / info['category'] / info['model'] / 'usd'
        paths = sorted((usd_dir / 'textures').glob('*albedo.png'))
        if len(paths) != 1:
            raise ValueError(f'{name}: expected one albedo texture, found {paths}')
        textures[name] = paths[0]
        backup = work / 'original_textures' / name / paths[0].name
        backup.parent.mkdir(parents=True, exist_ok=True)
        if not backup.exists():
            shutil.copy2(paths[0], backup)
        elif args.reset_to_original:
            shutil.copy2(backup, paths[0])
    report_path = work / 'report.json'
    report = {'method': COLOR_MATCH_METHOD, 'objects': args.objects,
              'scene_sha256': hashlib.sha256(scene_path.read_bytes()).hexdigest(),
              'reference': str(inputs / 'camera_rgb.png'), 'scene': str(scene_path), 'passes': []}
    env = dict(os.environ, PYTHONPATH=str(HERE.parent) + os.pathsep + os.environ.get('PYTHONPATH', ''))
    env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONUNBUFFERED='1')
    for iteration in range(args.iterations + 1):
        out = work / f'render_{iteration}'
        capture = out / 'instances.npz'
        capture.unlink(missing_ok=True)
        cmd = [sys.executable, str(HERE / 'render_scene_layers.py'), '--scene_info', str(scene_path),
               '--camera_info', str(inputs / 'camera_info.json'), '--pool', str(pool), '--out', str(out),
               '--capture_instances']
        with (work / f'render_{iteration}.log').open('w') as log:
            result = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=300)
        if not capture.exists():
            raise RuntimeError(f'Render failed (exit {result.returncode}): {work / f"render_{iteration}.log"}')
        obs = np.load(capture)
        rgb = obs['rgb']
        ref = cv2.resize(reference, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_AREA)
        record = {'iteration': iteration, 'render': str(out / 'twin.png'), 'objects': {}}
        all_good = True
        pending = []
        for name, texture in textures.items():
            mask_path = task / 'step_1_output/segmented_objects' / f'{name}_nonprojected_mask.png'
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise FileNotFoundError(mask_path)
            mask = cv2.resize(mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST) > 127
            rendered_mask = obs[name].astype(bool)
            overlap = cv2.erode((mask & rendered_mask).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            gamma, target, actual, count = fit_gamma(ref, rgb, overlap)
            error = float(np.abs(target - actual).mean())
            record['objects'][name] = {'target_rgb': target.tolist(), 'rendered_rgb': actual.tolist(),
                                      'median_channel_error': error, 'gamma': gamma.tolist(),
                                      'pixels': count, 'texture': str(texture)}
            print(f'[color] pass {iteration} {name}: reference={target} rendered={actual} error={error:.2f} gamma={gamma}', flush=True)
            if error > args.tolerance:
                all_good = False
                pending.append((name, texture, gamma))
        report['passes'].append(record)
        report['converged'] = all_good
        report_path.write_text(json.dumps(report, indent=2) + '\n')
        if all_good or iteration == args.iterations:
            shutil.copy2(out / 'twin.png', work / 'after.png')
            shutil.copy2(work / 'render_0/twin.png', work / 'before.png')
            break
        for name, texture, gamma in pending:
            bgr = cv2.imread(str(texture))
            adjusted = np.round(255 * np.power(bgr[:, :, ::-1].astype(float) / 255, gamma)).clip(0, 255).astype(np.uint8)
            cv2.imwrite(str(texture), adjusted[:, :, ::-1])
            model = si['objects'][name]['model']
            for extra in (pool / '_build' / f'{model}_albedo.png',
                          pool / '_build/stage' / si['objects'][name]['category'] / model / 'usd/textures' / texture.name):
                if extra.exists():
                    shutil.copy2(texture, extra)
    # Retrieval snapshots must use the same corrected textures as the final scene.
    models = sorted({si['objects'][name]['model'] for name in textures})
    spec_path = task / 'sam3d/spec.yaml'
    started = time.time()
    preview_cmd = [sys.executable, str(HERE / 'sam3d_asset_builder.py'), '--spec', str(spec_path),
                   '--stages', 'render', '--only', *models]
    with (work / 'refresh_pool_previews.log').open('w') as log:
        result = subprocess.run(preview_cmd, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=600)
    for name in textures:
        obj = si['objects'][name]
        snapshot = pool / 'objects' / obj['category'] / 'snapshot' / f"{obj['category']}_{obj['model']}.png"
        if not snapshot.exists() or snapshot.stat().st_mtime < started:
            raise RuntimeError(f'Corrected pool preview missing (exit {result.returncode}): {snapshot}')
    with (work / 'refresh_pool_overview.log').open('w') as log:
        result = subprocess.run([sys.executable, str(HERE / 'sam3d_asset_builder.py'), '--spec', str(spec_path),
                                 '--stages', 'overview'], env=env, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'Pool overview refresh failed: {work / "refresh_pool_overview.log"}')
    report['matching_previews_refreshed'] = refresh_matching_previews(task)
    subprocess.run([sys.executable, str(HERE / 'refresh_sam3d_alignment_previews.py'),
                    '--task_dir', str(task)], env=env, check=True, timeout=300)
    report['complete'] = True
    report['texture_sha256'] = {name: hashlib.sha256(path.read_bytes()).hexdigest()
                                for name, path in textures.items()}
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    print(f'[color] finished -> {report_path}', flush=True)


if __name__ == '__main__':
    main()
