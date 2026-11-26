"""Fresh, independent scene generation for every inferred Top-k axis; no Top1 output reuse."""
import argparse,json,os,shutil,sys,time,traceback,zipfile,hashlib
from pathlib import Path
from copy import deepcopy
from PIL import Image,ImageDraw
import yaml,numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parent))
from apply_failed_augmentations import credentials,write,package_scene,calibrate_texture_colors,finish
from augment_scene import resolve_config
from our_method.pipeline.augmentation_batch import plan_batch
from our_method.pipeline.augmentation import run_augmentation,select_task_objects
from our_method.pipeline.sam3d_asset_generation import SAM3DAssetGenerator

LABELS={'F1':'물체변경','F2':'물체색상','F3':'물체자세','F5':'배경텍스처'}

def atomic(path,data):
    path=Path(path);temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,ensure_ascii=False,indent=2));temp.replace(path)

def initialize(config):
    p=Path(config).resolve();cfg=resolve_config(yaml.safe_load(p.read_text())['augmentation'],p.parent)
    destination=Path(cfg.pop('delivery_dir'));work=Path(cfg['output_dir'])
    allow_existing=cfg.pop('allow_existing_delivery_dir',False)
    assert not work.exists(),'Use a new work directory for fresh generation'
    assert not destination.exists() or (allow_existing and destination.is_dir()),'Use a new delivery directory'
    plan=plan_batch(cfg,cfg['predictions']);rows=json.loads(Path(cfg['predictions']).read_text())
    if not plan['n_jobs']:
        raise ValueError('No augmentation jobs')
    reserved=['manifest.json','validation.json','README.txt','all_previews.jpg',Path(cfg['predictions']).name]
    reserved += [f"{j['index']:03d}_rank{j['rank']}_{j['factor']}_{LABELS[j['factor']]}" for j in plan['jobs']]
    assert not any((destination/name).exists() for name in reserved),'Delivery contains conflicting generated paths'
    destination.mkdir(parents=True,exist_ok=allow_existing);work.mkdir(parents=True)
    baseline=json.loads((Path(cfg['source_scene'])/'scene.json').read_text())
    atomic(work/'source_scene.json',baseline)
    scene=json.loads(Path(cfg['scene']).read_text());step=json.loads(Path(cfg['step_1']).read_text());det=json.loads(Path(step['detected_categories']).read_text())
    selection=work/'_shared/task_objects';selection.mkdir(parents=True)
    selected=select_task_objects(scene,det,cfg['instruction'],step['input_rgb'],selection,{'roles':['manipulated','target']},credentials())
    print('Fresh task selection:',selected,flush=True)
    f1_index=other_index=0
    for job in plan['jobs']:
        factor=job['factor'];name=f"{job['index']:03d}_rank{job['rank']}_{factor}_{LABELS[factor]}"
        job['name']=name;job['folder']=str(destination/name)
        job['config'].update(single_scene=True,selection_cache_dir=str(selection),fresh_topk_generation=Path(cfg['predictions']).stem)
        if factor=='F1':job['worker']='a' if f1_index%2==0 else 'b';f1_index+=1
        else:job['worker']='c' if other_index%2==0 else 'd';other_index+=1
        target=destination/name;target.mkdir()
        shutil.copy2(job['reference_image'],target/'first.png');write(target/'prediction.json',rows[job['index']])
        write(target/'augmentation.json',{'row':job['index'],'rank':job['rank'],'factor':factor,'fresh_generation':True,'reused_top1_scene':False})
    plan.update(config=cfg,delivery_dir=str(destination),work_dir=str(work),fresh_generation=True,reused_top1_scenes=0)
    atomic(work/'plan.json',plan)
    shutil.copy2(cfg['predictions'],destination/Path(cfg['predictions']).name)
    (destination/'README.txt').write_text(f"{len(rows)} reference images; {plan['n_jobs']} newly generated scenes.\nNo previous augmentation scene outputs were reused.\nEach scene: first.png, prediction.json, augmentation.json, scene.json, load_scene.py, assets/, background/, preview.png, orbit.mp4.\nRun python load_scene.py inside a scene folder in an OmniGibson environment.\nF1: segmented First Scene -> reference-faithful Cousin -> SAM3D -> asset replacement.\nF2: preserve mesh and pattern; strong target color transfer.\nF3: calibrated predicted-depth yaw registration about the floor-normal axis; fixed scale/height.\nF5: changed empty-background texture with source geometry/depth.\n")
    print('Initialized',plan['n_jobs'],plan['counts'],'at',destination,flush=True)


def validate_job(root,job,baseline):
    scene=json.loads((root/'scene.json').read_text());source={o['name']:o for o in baseline['objects']}
    assert scene['camera']==baseline['camera'] and scene['robot']==baseline['robot']
    assert (root/'first.png').read_bytes()==Path(job['reference_image']).read_bytes()
    result=json.loads((root/'generation.json').read_text());selected=set(result['selected'])
    if job['factor']!='F5':
        verified=json.loads((root/'instance_verification.json').read_text())['objects']
        assert len(verified)==len(selected) and {o['key'] for o in verified}==selected
        assert all(o['valid'] is True for o in verified)
    if job['factor'] in ('F1','F2'):assert selected==set(json.loads((Path(job['config']['selection_cache_dir'])/'task_objects.json').read_text())['selected'])
    for obj in scene['objects']:
        old=source[obj['name']];target=obj['name'] in selected
        if job['factor']!='F1' or not target:
            for key in ('model','category','scale'):assert obj[key]==old[key]
        if job['factor']!='F3' or not target:
            for key in ('position','quaternion_xyzw'):assert np.allclose(obj[key],old[key],atol=1e-10)
        if job['factor']=='F3':assert np.isclose(obj['position'][2],old['position'][2],atol=1e-10)
        assert (root/obj['usd']).is_file()
    assert len(list((root/'orbit').glob('*.png')))==24
    assert len(list((root/'asset_previews').glob('*.png')))==len(scene['objects'])
    assert not any(p.is_symlink() for p in root.rglob('*'))


def worker(config,which,only_ids=None):
    p=Path(config).resolve();cfg=resolve_config(yaml.safe_load(p.read_text())['augmentation'],p.parent)
    work=Path(cfg['output_dir']);plan=json.loads((work/'plan.json').read_text());baseline=json.loads((work/'source_scene.json').read_text());key=credentials()
    for job in [j for j in plan['jobs'] if j['worker']==which and (only_ids is None or j['id'] in only_ids)]:
        root=Path(job['config']['output_dir']);root.mkdir(parents=True,exist_ok=True);status=root/'status.json';target=Path(job['folder'])
        if status.exists() and json.loads(status.read_text()).get('status')=='complete':continue
        atomic(status,{'status':'running','factor':job['factor'],'fresh_generation':True,'started':time.time()})
        print('START',job['name'],flush=True)
        try:
            shutil.copy2(job['reference_image'],root/'first.png')
            for name in ('prediction.json','augmentation.json'):shutil.copy2(target/name,root/name)
            result=run_augmentation(job['config'],key)
            assert len(result['scenes'])==1
            write(root/'generation.json',result)
            current=Path(result['scenes'][0]).parent
            verification=current/'reference/instance_verification.json'
            if verification.exists():
                shutil.copy2(verification,root/'instance_verification.json')
                shutil.copy2(current/'reference/verified_instances.png',root/'target_masks.png')
            for name in ('depth_yaw_registration.json','depth_calibration.json','reference_poses.json'):
                if (current/name).exists():shutil.copy2(current/name,root/name)
            package_scene(job['config'],result,root,baseline)
            if job['factor'] in ('F1','F2'):calibrate_texture_colors(root,job['config'],result)
            if job['factor']=='F1':
                ret=SAM3DAssetGenerator._run_builder(str(current/'generation/sam3d/spec.yaml'),stages='render,overview')
                assert ret==0,'Generated asset preview refresh failed'
                requests=[json.loads(p.read_text()) for p in sorted((current/'generation/sam3d').glob('remote_request_*.json'))]
                if requests:write(root/'sam3d_requests.json',requests)
            if cfg.get('create_archive', True):
                finish(root)
                with zipfile.ZipFile(root/'delivery.zip') as z:
                    assert z.testzip() is None
                    z.extractall(target)
                (root/'delivery.zip').unlink()
            else:
                finish(root, create_archive=False)
                shutil.copytree(root,target,dirs_exist_ok=True,symlinks=False,
                                ignore=shutil.ignore_patterns('_work','__pycache__','render.log',
                                                             'render_instances.npz','status.json','delivery.zip','error.log'))
            validate_job(target,job,baseline)
            atomic(status,{'status':'complete','factor':job['factor'],'fresh_generation':True,'reused_top1_scene':False,'completed':time.time(),'selected':result['selected']})
            print('COMPLETE',job['name'],flush=True)
        except Exception as exc:
            (root/'error.log').write_text(traceback.format_exc())
            atomic(status,{'status':'failed','factor':job['factor'],'error':str(exc),'fresh_generation':True})
            print('FAILED',job['name'],type(exc).__name__,exc,flush=True)


def monitor(config):
    p=Path(config).resolve();cfg=resolve_config(yaml.safe_load(p.read_text())['augmentation'],p.parent);work=Path(cfg['output_dir']);plan=json.loads((work/'plan.json').read_text());destination=Path(plan['delivery_dir']);last=None
    while True:
        results={}
        for job in plan['jobs']:
            path=Path(job['config']['output_dir'])/'status.json'
            try:state=json.loads(path.read_text())
            except (FileNotFoundError,json.JSONDecodeError):state={'status':'pending'}
            results[job['id']]=dict(state,row=job['index'],rank=job['rank'],factor=job['factor'],folder=job['name'])
        complete=sum(e['status']=='complete' for e in results.values());failed=sum(e['status']=='failed' for e in results.values())
        total=plan['n_jobs']
        atomic(destination/'manifest.json',{'total':total,'completed':complete,'failed':failed,'complete':complete==total,'fresh_generation':True,'reused_top1_scenes':0,'counts':plan['counts'],'results':results})
        fingerprint=repr([(k,v['status']) for k,v in results.items()])
        if fingerprint!=last:
            canvas=Image.new('RGB',(2048,310*((total+3)//4)),(30,30,30));draw=ImageDraw.Draw(canvas)
            for index,job in enumerate(plan['jobs']):
                x=index%4*512;y=index//4*310;state=results[job['id']]['status'];draw.text((x+8,y+5),f"{job['index']:03d} rank{job['rank']} {job['factor']} {state}",fill='white')
                preview=Path(job['folder'])/'preview.png'
                if preview.exists():canvas.paste(Image.open(preview).convert('RGB'),(x,y+25))
            temp=destination/'all_previews.tmp.jpg';canvas.save(temp,quality=90);temp.replace(destination/'all_previews.jpg');last=fingerprint
            print('Completed',complete,'of',total,'; failed',failed,flush=True)
        if complete==total:
            atomic(destination/'validation.json',{'validated':total,'camera_preserved':True,'standalone_assets':True,'fresh_generation':True,'reused_top1_scenes':0})
            break
        time.sleep(10)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--initialize',action='store_true');ap.add_argument('--worker',choices=['a','b','c','d']);ap.add_argument('--monitor',action='store_true');args=ap.parse_args()
    if args.initialize:initialize(args.config)
    elif args.monitor:monitor(args.config)
    else:worker(args.config,args.worker)
