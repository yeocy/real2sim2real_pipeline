"""Execute one final scene per VLM row and export reviewable, portable deliveries."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
from augment_scene import resolve_config


def write(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2))


def credentials():
    if not os.getenv('OPENAI_API_KEY'):
        source = REPO.parent / 'real2sim2real_pipeline/execute'
        match = re.search(r'^export OPENAI_API_KEY=(.+)$', source.read_text(), re.M)
        if not match:
            raise RuntimeError('OPENAI_API_KEY not configured')
        os.environ['OPENAI_API_KEY'] = shlex.split(match.group(1))[0]
    return os.environ['OPENAI_API_KEY']


def package_scene(cfg, result, root, baseline):
    from make_scene_package import write_background_usda
    si = json.loads(Path(result['scenes'][0]).read_text())
    spec = deepcopy(baseline)
    by_name = {o['name']: o for o in spec['objects']}
    cam = np.eye(4)
    cam[:3,:3] = Rotation.from_quat(si['cam_pose'][1]).as_matrix()
    cam[:3,3] = si['cam_pose'][0]
    for name, obj in si['objects'].items():
        dest = root / 'assets' / obj['category'] / obj['model']
        source = Path(si['asset_pool_root']) / 'og_dataset/objects' / obj['category'] / obj['model']
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.is_symlink() and dest.resolve() != source.resolve():
            dest.unlink()
        if not dest.exists():
            dest.symlink_to(source.resolve(), target_is_directory=True)
        T = cam @ np.asarray(obj['tf_from_cam'])
        by_name[name].update(category=obj['category'], model=obj['model'], scale=obj['scale'],
                             position=T[:3,3].tolist(), quaternion_xyzw=Rotation.from_matrix(T[:3,:3]).as_quat().tolist(),
                             usd=str(dest.relative_to(root) / 'usd' / f"{obj['model']}.usd"))
    used_models = {(root/o['usd']).parent.parent for o in spec['objects']}
    for model_dir in (root/'assets').glob('*/*'):
        if model_dir.is_symlink() and model_dir not in used_models:
            model_dir.unlink()
    mesh = si.get('background_mesh_dir') or str(Path(cfg['source_scene']) / 'background/gs/mesh')
    background = root / 'background'
    if not si.get('background_mesh_dir'):
        shared = root.parent / '_shared/background'
        if not (shared/'background.usda').exists():
            write_background_usda(mesh, str(shared))
        if not background.exists():
            background.symlink_to(shared.resolve(), target_is_directory=True)
    else:
        write_background_usda(mesh, str(background))
    spec['background'] = {'usd':'background/background.usda', 'source':mesh}
    # Exact source evaluation camera and LIBERO metadata; never synthesize camera fields.
    if (spec['camera']['image_width'], spec['camera']['image_height']) != (256,256):
        raise ValueError('Expected the verified 256x256 evaluation camera')
    write(root/'scene.json', spec)
    write(root/'scene_info.json', si)
    shutil.copy2(Path(cfg['source_scene'])/'LIBERO.json', root/'LIBERO.json')
    shutil.copy2(HERE/'scene_package/load_scene.py', root/'load_scene.py')
    return spec


def render(root, final=False):
    output = root/'render.png'
    output.unlink(missing_ok=True)
    cmd = [sys.executable, str(root/'load_scene.py'), '--headless', '--render', str(output), '--capture-instances']
    if final:
        cmd += ['--orbit-frames','24']
    env = dict(os.environ, OMNIGIBSON_HEADLESS='1', PYTHONUNBUFFERED='1')
    if os.getenv('PRISM_GPU_LOCK_DIR'):
        env['CUDA_VISIBLE_DEVICES'] = os.getenv('PRISM_RENDER_CUDA_VISIBLE_DEVICES', '0')
    with (root/'render.log').open('w') as log:
        ret = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=600)
    if not output.exists() or not (root/'render_instances.npz').exists():
        raise RuntimeError(f'Render failed ({ret.returncode}); see {root}/render.log')


def calibrate_texture_colors(root, cfg, result):
    reference_meta = Path(result['scenes'][0]).parent/'reference/objects.json'
    reference = json.loads(reference_meta.read_text())
    rgb = np.array(Image.open(reference['image']).convert('RGB'))
    spec = json.loads((root/'scene.json').read_text())
    objects = {o['name']: o for o in spec['objects']}
    records = []
    # All task objects, including the destination/receptacle (user-requested subset).
    for iteration in range(4):
        render(root)
        capture = np.load(root/'render_instances.npz')
        errors, pending = {}, []
        for name in result['selected']:
            mask = cv2.imread(reference['masks'][name],0)>127
            pixels = rgb[mask]
            target = np.median(pixels,axis=0).astype(float)
            visible = capture[name].astype(bool)
            if visible.sum()<5:
                raise ValueError(f'No rendered pixels for target {name}')
            actual = np.median(capture['rgb'][visible],axis=0).astype(float)
            error = float(np.abs(target-actual).mean())
            errors[name] = {'target_rgb':target.tolist(),'rendered_rgb':actual.tolist(),'error':error}
            gamma = np.clip(np.log(np.clip(target/255,.025,.975))/np.log(np.clip(actual/255,.025,.975)),.4,2.5)
            pending.append((name,gamma))
        records.append({'iteration':iteration,'objects':errors})
        if max(v['error'] for v in errors.values())<=8 or iteration==3:
            break
        for name,gamma in pending:
            obj = objects[name]
            texture_dir = (root/obj['usd']).parent/'textures'
            paths = list(texture_dir.glob('*albedo.png'))
            if len(paths)!=1:
                raise ValueError(f'Ambiguous albedo for {name}')
            # Only a newly generated F1 or privately copied F2 texture may be written.
            resolved = paths[0].resolve()
            if not resolved.is_relative_to(root.resolve()):
                raise RuntimeError('Refusing to modify an original asset texture')
            tex = np.array(Image.open(resolved).convert('RGB'))
            Image.fromarray(np.clip(255*(tex.astype(float)/255)**gamma,0,255).round().astype(np.uint8)).save(resolved)
    write(root/'color_match.json',{'method':'segmented_reference_vs_render_gamma','objects':result['selected'],
                                  'passes':records, 'final_max_error':max(v['error'] for v in errors.values())})


def finish(root, create_archive=True):
    render(root,final=True)
    first = Image.open(root/'first.png').convert('RGB').resize((256,256))
    changed = Image.open(root/'render.png').convert('RGB')
    image = Image.new('RGB',(512,282),'#161a20')
    image.paste(first,(0,26));image.paste(changed,(256,26))
    draw=ImageDraw.Draw(image)
    draw.text((8,7),'GPT first scene',fill='white');draw.text((264,7),'Augmented scene',fill='white')
    image.save(root/'preview.png')
    image.save(root/'comparison.png')
    # rendered scene already contains the refreshed textured 3D background.
    shutil.copy2(root/'render.png',root/'background_composite.png')
    if (root/'error.log').exists():
        history = root/'_work/previous_error.log'
        history.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(root/'error.log', history)
    if not create_archive:
        return
    destination = root/'delivery.zip'
    with zipfile.ZipFile(destination,'w',zipfile.ZIP_DEFLATED) as z:
        for current, dirs, files in os.walk(root,followlinks=True):
            dirs[:] = [d for d in dirs if d not in ('_work','__pycache__')]
            for filename in files:
                path = Path(current)/filename
                if path!=destination and filename not in ('render.log','render_instances.npz'):
                    z.write(path,str(path.relative_to(root)))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--indices',nargs='+',type=int)
    parser.add_argument('--manifest-name',default='manifest.json')
    args=parser.parse_args()
    path=Path(args.config).resolve()
    cfg=resolve_config(yaml.safe_load(path.read_text())['augmentation'],path.parent)
    key=credentials()
    from our_method.pipeline.augmentation import run_augmentation
    from our_method.pipeline.augmentation_batch import inferred_factor
    rows=json.loads(Path(cfg['predictions']).read_text())
    output=Path(cfg['output_dir']);output.mkdir(parents=True,exist_ok=True)
    baseline=json.loads((output/'source_scene.json').read_text())
    manifest_path=output/args.manifest_name
    manifest_path.parent.mkdir(parents=True,exist_ok=True)
    initial = manifest_path if manifest_path.exists() else output/'manifest.json'
    manifest=json.loads(initial.read_text()) if initial.exists() else {'source_scene':cfg['source_scene'],'results':{}}
    manifest['execution']='running'
    names={'F1':'물체변경','F2':'물체색상','F3':'물체자세','F5':'배경텍스처'}
    indices=args.indices if args.indices is not None else range(len(rows))
    for i in indices:
        row=rows[i];factor=inferred_factor(row['추론 축'])
        root=output/f'{i:03d}_{names[factor]}';root.mkdir(exist_ok=True)
        if manifest['results'].get(str(i),{}).get('status')=='complete' and (root/'delivery.zip').exists():
            print(f'[{i:03d}] already complete',flush=True);continue
        shutil.copy2(row['이미지'],root/'first.png');write(root/'prediction.json',row)
        manifest['results'][str(i)]={'status':'running','factor':factor,'folder':str(root)};write(manifest_path,manifest)
        print(f'[{i:03d}] START {factor}',flush=True)
        try:
            job=deepcopy(cfg)
            job.update(single_scene=True,factor=factor,reference_image=row['이미지'],output_dir=str(root.resolve()))
            job['selection_cache_dir'] = str(output/'_shared'/'task_objects')
            result=run_augmentation(job,key)
            if len(result['scenes'])!=1:
                raise RuntimeError('Exactly one final scene is required per row')
            write(root/'generation.json',result)
            package_scene(job,result,root,baseline)
            if factor in ('F1','F2'):
                calibrate_texture_colors(root,job,result)
            finish(root)
            manifest['results'][str(i)]={'status':'complete','factor':factor,'folder':str(root),'selected':result['selected']}
            print(f'[{i:03d}] COMPLETE',flush=True)
        except Exception as exc:
            import traceback
            (root/'error.log').write_text(traceback.format_exc())
            manifest['results'][str(i)]={'status':'failed','factor':factor,'folder':str(root),'error':str(exc)}
            print(f'[{i:03d}] FAILED {type(exc).__name__}: {exc}',flush=True)
        write(manifest_path,manifest)
    manifest['complete']=len(manifest['results'])==len(rows) and all(r['status']=='complete' for r in manifest['results'].values())
    manifest['execution']='complete' if manifest['complete'] else 'incomplete'
    write(manifest_path,manifest)
    if any(manifest['results'][str(i)]['status']!='complete' for i in indices):
        raise SystemExit(1)


if __name__=='__main__':
    main()
