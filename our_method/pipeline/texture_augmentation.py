"""F2: segmentation-conditioned albedo transfer in a PRIVATE USD copy; no geometry generation."""
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image


def strong_recolor(tex, target, strength=.9, contrast=.85):
    """Replace the base hue strongly while keeping the texture's spatial light/dark pattern."""
    lab = cv2.cvtColor(tex, cv2.COLOR_RGB2LAB).astype(np.float32)
    target_lab = cv2.cvtColor(np.uint8([[target]]), cv2.COLOR_RGB2LAB)[0,0].astype(np.float32)
    center = np.median(lab.reshape(-1,3), axis=0)
    result = lab.copy()
    result[...,0] = target_lab[0] + contrast*(lab[...,0]-center[0])
    result[...,1:] = target_lab[1:] + (1-strength)*(lab[...,1:]-center[1:])
    return cv2.cvtColor(np.clip(result,0,255).round().astype(np.uint8),cv2.COLOR_LAB2RGB)


def retexture_objects(scene, selected, source_pool, reference, out):
    source_pool, out = Path(source_pool), Path(out)
    pool = out / 'retextured_pool'
    source_rows = json.loads((source_pool / 'sam3d_assets.json').read_text())
    by_model = {(r['category'], r['model']): r for r in source_rows}
    image = np.array(Image.open(reference['image']).convert('RGB'))
    rows, changes = [], {}
    for name in selected:
        obj = scene['objects'][name]
        pair = obj['category'], obj['model']
        if any(n not in selected and (o['category'], o['model']) == pair for n, o in scene['objects'].items()):
            raise ValueError('Target and non-target share a model; isolate the model ID before color transfer')
        src = source_pool / 'og_dataset/objects' / pair[0] / pair[1]
        dest = pool / 'og_dataset/objects' / pair[0] / pair[1]
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(src, dest)
        mask = cv2.imread(reference['masks'][name], cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != image.shape[:2]:
            raise ValueError(f'Invalid reference mask for {name}')
        pixels = image[mask > 127]
        if len(pixels) < 10:
            raise ValueError(f'Too few target pixels for {name}')
        target = np.median(pixels, axis=0).astype(float)
        textures = list((dest / 'usd/textures').glob('*albedo.png'))
        if len(textures) != 1:
            raise ValueError(f'{name}: expected exactly one albedo texture')
        texture = textures[0]
        tex = np.array(Image.open(texture).convert('RGB'))
        actual = np.median(tex.reshape(-1, 3), axis=0).astype(float)
        # Keep spatial label/pattern detail; strongly replace its dominant hue and base tone.
        new_tex = strong_recolor(tex, target)
        Image.fromarray(new_tex).save(texture)
        # USD and mesh bytes stay identical. Only its relative albedo image changes.
        usd_name = f'{pair[1]}.usd'
        if (src/'usd'/usd_name).read_bytes() != (dest/'usd'/usd_name).read_bytes():
            raise RuntimeError('F2 must preserve USD geometry')
        row = dict(by_model[pair], source_detection=name)
        rows.append(row)
        changes[name] = {'reference_rgb': target.tolist(), 'texture_median_before': actual.tolist(),
                         'pattern_preserved': True, 'color_strength': .9, 'pixels': int(len(pixels)), 'geometry_unchanged': True,
                         'usd_sha256': hashlib.sha256((dest/'usd'/usd_name).read_bytes()).hexdigest()}
    (pool/'sam3d_assets.json').write_text(json.dumps(rows, indent=2))
    report = {'method': 'segmented_reference_lab_strong_recolor', 'objects': changes, 'sam3d_run': False}
    (out/'texture_transfer.json').write_text(json.dumps(report, indent=2))
    return str(pool), rows, report
