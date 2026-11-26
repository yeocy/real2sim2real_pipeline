"""Refresh image-based alignment diagnostics using the current baked textures."""
import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from our_method.utils.sam3d_pose_alignment import CropRenderer, render_overlay


def refresh(task):
    pool = task / 'sam3d_pool'
    rows = json.loads((pool / 'sam3d_assets.json').read_text())
    info = json.loads((task / 'inputs/camera_info.json').read_text())
    depth = np.load(task / 'inputs/camera_depth.npy').squeeze()
    h, w = depth.shape
    scale = min(256 / w, 256 / h)
    size = (round(w * scale), round(h * scale))
    K = np.array(info['intrinsics']['matrix'], dtype=float)
    K[0] *= size[0] / w
    K[1] *= size[1] / h
    info['intrinsics']['matrix'] = K.tolist()
    depth = cv2.resize(depth, size, interpolation=cv2.INTER_NEAREST)
    rgb = cv2.resize(cv2.imread(str(task / 'inputs/camera_rgb.png'))[:, :, ::-1], size)
    panels = []
    for row in rows:
        reg = row['registration']
        d = np.load(pool / '_build' / f"{row['model']}.npz")
        source = row.get('source_detection') or row['detection']
        mask = cv2.imread(str(task / 'step_1_output/segmented_objects' / f'{source}_nonprojected_mask.png'), 0)
        if mask is None:
            raise FileNotFoundError(f'Missing observed mask for {source}')
        mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST) > 127
        tex = cv2.imread(str(d['tex']))[:, :, ::-1]
        rd = CropRenderer(d['verts'], d['faces'], d['uvs'], tex, depth, info, rgb, mask)
        t = np.array(reg['t_place'])
        cells = render_overlay(rd, reg['yaw'], t)
        before = CropRenderer(d['verts'] / d['align_scale'], d['faces'], d['uvs'], tex,
                              depth, info, rgb, mask)
        initial = reg['yaw_only']
        prior = render_overlay(before, initial['yaw'], np.array(initial['t']))[2]
        iou = rd.score(rd.render(reg['yaw'], t))[1]['iou']
        label = np.zeros((240, 320, 3), np.uint8)
        text = [row['detection'], f"model: {row['model']}", 'Current corrected texture',
                f'Observed mask IoU {iou:.3f}', 'Registration; not a GT model']
        for j, line in enumerate(text):
            cv2.putText(label, line, (8, 28 + 32 * j), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1)
        panels.append(np.hstack([label] + [cv2.resize(x, (240, 240))
                                          for x in [cells[0], prior, cells[1], cells[2]]]))
    header = np.full((40, panels[0].shape[1], 3), 30, np.uint8)
    cv2.putText(header, 'Input | initial pose | aligned render | overlay (current textures; image-based estimates)',
                (8, 26), cv2.FONT_HERSHEY_SIMPLEX, .45, (230, 230, 230), 1)
    temporary = pool / '.alignment_current.png'
    cv2.imwrite(str(temporary), np.vstack([header] + panels)[:, :, ::-1])
    os.replace(temporary, pool / 'alignment.png')
    return len(panels)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task_dir', required=True)
    args = parser.parse_args()
    print(f'Refreshed {refresh(Path(args.task_dir).resolve())} alignment previews', flush=True)
