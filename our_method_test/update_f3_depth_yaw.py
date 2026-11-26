"""Refresh the seven already matched F3 scenes using calibrated predicted-depth yaw."""
import os,sys,json,shutil,zipfile,subprocess
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from apply_failed_augmentations import write,package_scene,finish
from augment_scene import resolve_config
import yaml
from our_method.pipeline.pose_augmentation import prepare_pose_variants

repo=Path(__file__).resolve().parents[1]
p=repo/'our_method_test/configs/augmentation_milk_failed.yaml'
cfg=resolve_config(yaml.safe_load(p.read_text())['augmentation'],p.parent)
output=Path(cfg['output_dir']);base=Path(cfg['source_scene']);delivery=base/'iter1_augmentation_top1'
baseline=json.loads((output/'source_scene.json').read_text())
source=json.loads(Path(cfg['scene']).read_text());step=json.loads(Path(cfg['step_1']).read_text())
manifest=json.loads((output/'manifest.json').read_text())
delivery_manifest=json.loads((delivery/'manifest.json').read_text())
for i in range(17,24):
 entry=manifest['results'][str(i)];root=Path(entry['folder']);previous=json.loads((root/'generation.json').read_text())
 work=Path(previous['scenes'][0]).parent
 reference=json.loads((work/'reference/objects.json').read_text())
 pose_cfg=dict(cfg.get('pose',{}),n_scenes=1,reference=reference)
 print(f'[{i:03d}] F3 DEPTH YAW START',flush=True)
 entry['status']='running';manifest.update(complete=False,execution='running');write(output/'manifest.json',manifest)
 variants,reports=prepare_pose_variants(source,previous['selected'],step,cfg['inputs_dir'],cfg['source_pool'],work,pose_cfg)
 assert len(variants)==1
 variant=variants[0];variant['asset_pool_root']=str(Path(cfg['source_pool']).resolve())
 write(previous['scenes'][0],variant)
 previous.update(reports=reports,rotation_method='calibrated_predicted_depth_yaw_registration')
 write(root/'generation.json',previous)
 shutil.copy2(work/'depth_yaw_registration.json',root/'depth_yaw_registration.json')
 shutil.copy2(work/'depth_calibration.json',root/'depth_calibration.json')
 package_scene(cfg,previous,root,baseline)
 finish(root)
 target=delivery/root.name
 with zipfile.ZipFile(root/'delivery.zip') as z:
  assert z.testzip() is None
  z.extractall(target)
 entry.update(status='complete',rotation_method=previous['rotation_method']);entry.pop('error',None)
 delivery_manifest['results'][str(i)].update(status='complete',rotation_method=previous['rotation_method'])
 manifest['completed']=sum(e['status']=='complete' for e in manifest['results'].values())
 write(output/'manifest.json',manifest)
 write(delivery/'manifest.json',delivery_manifest)
 print(f'[{i:03d}] F3 DEPTH YAW COMPLETE',flush=True)
manifest.update(complete=True,execution='complete',completed=26)
write(output/'manifest.json',manifest)
subprocess.run([sys.executable,'/tmp/validate_augmentation26.py'],check=True)
shutil.copy2(output/'all_previews.jpg',delivery/'all_previews.jpg')
shutil.copy2(output/'validation.json',delivery/'validation.json')
summary={}
for i in range(17,24):
 root=Path(manifest['results'][str(i)]['folder']);summary[str(i)]=json.loads((root/'depth_yaw_registration.json').read_text())
write(delivery/'F3_depth_yaw_results.json',summary)
print('F3 ALL 7 COMPLETE; delivery and all_previews refreshed',flush=True)
