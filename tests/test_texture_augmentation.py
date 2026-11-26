"""F2 preserves geometry and logo/pattern contrast, recoloring all task objects strongly."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import cv2
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('solid_texture_test', ROOT/'our_method/pipeline/texture_augmentation.py')
texture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(texture)


class TextureRecolorTests(unittest.TestCase):
    def test_both_task_objects_keep_patterns_and_originals_stay_unchanged(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/'original';out=root/'result';out.mkdir()
            scene={'objects':{}}
            rows=[]
            checker=np.zeros((12,12,3),np.uint8)
            checker[::2]=[255,40,10];checker[1::2]=[10,200,250]
            for name in ('milk','basket','distractor'):
                folder=source/'og_dataset/objects/object'/name/'usd'
                (folder/'textures').mkdir(parents=True)
                (folder/f'{name}.usd').write_text(f'#usda 1.0\n# unchanged mesh {name}')
                Image.fromarray(checker).save(folder/'textures'/f'{name}_albedo.png')
                scene['objects'][name]={'category':'object','model':name}
                rows.append({'category':'object','model':name,'extent':[1,1,1]})
            (source/'sam3d_assets.json').write_text(json.dumps(rows))
            rgb=np.zeros((12,24,3),np.uint8)
            rgb[:,:12]=[110,100,130];rgb[:,12:]=[10,15,12]
            Image.fromarray(rgb).save(root/'first.png')
            masks={}
            for i,name in enumerate(('milk','basket')):
                mask=np.zeros((12,24),np.uint8);mask[:,i*12:(i+1)*12]=255
                path=root/f'{name}.png';Image.fromarray(mask).save(path);masks[name]=str(path)
            ref={'image':str(root/'first.png'),'masks':masks}
            pool,changed,report=texture.retexture_objects(scene,['milk','basket'],source,ref,out)
            self.assertEqual(set(report['objects']),{'milk','basket'})
            for name,color in [('milk',[110,100,130]),('basket',[10,15,12])]:
                original=source/'og_dataset/objects/object'/name/'usd'
                copied=Path(pool)/'og_dataset/objects/object'/name/'usd'
                actual=np.array(Image.open(copied/'textures'/f'{name}_albedo.png'))
                self.assertGreater(len(np.unique(actual.reshape(-1,3),axis=0)),1)
                old_l=cv2.cvtColor(checker,cv2.COLOR_RGB2LAB)[...,0].ravel()
                new_l=cv2.cvtColor(actual,cv2.COLOR_RGB2LAB)[...,0].ravel()
                self.assertGreater(np.corrcoef(old_l,new_l)[0,1],.95)
                self.assertTrue(report['objects'][name]['pattern_preserved'])
                self.assertEqual((original/f'{name}.usd').read_bytes(),(copied/f'{name}.usd').read_bytes())
                np.testing.assert_array_equal(np.array(Image.open(original/'textures'/f'{name}_albedo.png')),checker)
            self.assertFalse((Path(pool)/'og_dataset/objects/object/distractor').exists())


if __name__=='__main__':
    unittest.main()
