"""CPU-only integration checks; no paid API calls or remote SAM3D jobs.

Run: <acdc python> tests/test_sam3d_gpt_candidates.py
"""
import base64
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gpt = load('_test_gpt_inputs', 'our_method/pipeline/gpt_image_inputs.py')
sam = load('_test_sam_generator', 'our_method/pipeline/sam3d_asset_generation.py')


class CandidateTests(unittest.TestCase):
    def test_defaults_and_bounds(self):
        self.assertFalse(gpt.gpt_image_call({})['enabled'])
        self.assertEqual(gpt.gpt_image_call({})['n_candidates'], 3)
        for n in (3, 4, 5):
            self.assertEqual(gpt.gpt_image_call({'gpt_image': {'n_candidates': n}})['n_candidates'], n)
        for n in (True, 2, 6, 3.5, '3'):
            with self.assertRaises(ValueError):
                gpt.gpt_image_call({'gpt_image': {'n_candidates': n}})

    def run_pipeline(self, enabled, n=3):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            seg = root / 'segments'
            seg.mkdir()
            original = np.zeros((24, 24), np.uint8)
            original[4:20, 7:16] = 255
            cv2.imwrite(str(seg / 'mug_0_nonprojected_mask.png'), original)
            src = root / 'rgb.png'
            cv2.imwrite(str(src), np.full((24, 24, 3), 111, np.uint8))
            det = root / 'detections.json'
            det.write_text(json.dumps({'names': ['mug_0'], 'phrases': ['white mug'], 'segmentation_dir': str(seg)}))
            step = root / 'step.json'
            step.write_text(json.dumps({'detected_categories': str(det), 'input_rgb': str(src)}))
            candidates = []
            for i in range(n):
                rgba = np.zeros((32, 32, 4), np.uint8)
                rgba[5:27, 5+i:25] = (40+i, 120, 200, 255)
                path = root / f'cand{i}.png'
                cv2.imwrite(str(path), rgba)
                candidates.append(str(path))
            choice = {'key': 'input-hash', 'best': 1, 'image': candidates[1], 'candidates': candidates,
                      'asset_name': 'white mug'}
            generated = {'mug_0': (*gpt._split_rgba(candidates[1]), choice)}
            calls = []

            def builder(spec_path, stages=None):
                spec = yaml.safe_load(Path(spec_path).read_text())
                calls.append(spec)
                pool = Path(spec['pool'])
                pool.mkdir(parents=True, exist_ok=True)
                rows = []
                for a in spec['assets']:
                    prompt = a['instance'].rsplit('_', 1)[0]
                    mask = np.load(Path(spec['sam3d_dir']) / 'sam3/scene' / f'{prompt}.npy')[0]
                    np.testing.assert_array_equal(mask, original > 127)
                    if enabled:
                        ip = Path(spec['sam3d']['object_inputs']) / prompt
                        generated_mask = np.load(ip / f'{prompt}.npy')[0]
                        idx = a['gpt_candidate_index']
                        np.testing.assert_array_equal(generated_mask, gpt._split_rgba(candidates[idx])[1])
                        self.assertEqual(a['source_detection'], 'mug_0')
                    else:
                        self.assertEqual(a['model'], 'mug0')
                        np.testing.assert_array_equal(cv2.imread(spec['sam3d']['image']), cv2.imread(str(src)))
                        self.assertFalse(list(Path(spec['sam3d']['object_inputs']).glob('*/scene.png')))
                    usd = pool / 'og_dataset/objects' / a['category'] / a['model'] / 'usd' / f"{a['model']}.encrypted.usd"
                    usd.parent.mkdir(parents=True, exist_ok=True)
                    usd.touch()
                    rows.append(a)
                (pool / 'sam3d_assets.json').write_text(json.dumps(rows))
                return 0

            with patch.dict(sys.modules, {'our_method.pipeline.gpt_image_inputs': gpt}), \
                    patch.object(gpt, 'GPTImageInputs') as api, \
                    patch.object(sam.SAM3DAssetGenerator, '_run_builder', side_effect=builder):
                api.return_value.return_value = generated
                sam.SAM3DAssetGenerator()(str(step), ['mug_0'], str(root / 'out'), str(root),
                                         str(root / 'pool'), use_cache=False,
                                         gpt_image=gpt.gpt_image_call({'gpt_image': {'enabled': enabled, 'n_candidates': n}}))
                self.assertEqual(api.call_count, int(enabled))
            assets = calls[0]['assets']
            self.assertEqual(len(assets), n if enabled else 1)
            self.assertEqual(len({a['model'] for a in assets}), len(assets))
            if enabled:
                self.assertEqual(sum(a['gpt_selected'] for a in assets), 1)
                self.assertEqual({a['gpt_candidate_index'] for a in assets}, set(range(n)))
                selected = next(a for a in assets if a['gpt_selected'])
                self.assertEqual((selected['detection'], selected['model']), ('mug_0', 'mug0'))

    def test_off_preserves_original_flow(self):
        self.run_pipeline(False)

    def test_on_builds_every_candidate(self):
        for n in (3, 4, 5):
            with self.subTest(n=n):
                self.run_pipeline(True, n)

    def test_rejects_opaque_or_empty_masks(self):
        with tempfile.TemporaryDirectory() as temp:
            path = str(Path(temp) / 'invalid.png')
            for alpha in (0, 255):
                rgba = np.zeros((10, 10, 4), np.uint8)
                rgba[:, :, 3] = alpha
                cv2.imwrite(path, rgba)
                with self.assertRaises(ValueError):
                    gpt._split_rgba(path)

    def test_changed_pixels_invalidate_sam3d_cache(self):
        with tempfile.TemporaryDirectory() as temp:
            path = str(Path(temp) / 'candidate.png')
            rgba = np.zeros((12, 12, 4), np.uint8)
            rgba[2:10, 2:10] = (10, 20, 30, 255)
            cv2.imwrite(path, rgba)
            assets = [{'detection': 'mug_0', 'instance': 'mug_0_0', 'model': 'mug0'}]
            masks = {'mug_0': np.ones((8, 8), bool)}
            choice = {'key': 'same-prompt', 'best': 0, 'candidates': [path]}
            generated = {'mug_0': (*gpt._split_rgba(path), choice)}
            first = gpt.expand_gpt_assets(assets, masks, generated)[2]['mug_0'][2]['key']
            rgba[2:10, 2:10, 0] = 100
            cv2.imwrite(path, rgba)
            second = gpt.expand_gpt_assets(assets, masks, generated)[2]['mug_0'][2]['key']
            self.assertNotEqual(first, second)

    def test_generation_failure_does_not_fall_back_to_original(self):
        instance = object.__new__(gpt.GPTImageInputs)
        instance.cfg = gpt.gpt_image_call({})
        with patch.object(instance, 'one', side_effect=RuntimeError('mock API failure')):
            with self.assertRaisesRegex(RuntimeError, 'mug_0'):
                instance(np.zeros((8, 8, 3), np.uint8), {'mug_0': np.ones((8, 8), bool)},
                         {'mug_0': 'object'}, {'mug_0': 'mug'})

    def test_api_count_and_retry_payload(self):
        instance = object.__new__(gpt.GPTImageInputs)
        instance.cfg = gpt.gpt_image_call({})
        instance.key = 'fake-key-for-tests'
        with tempfile.TemporaryDirectory() as temp:
            for name in ('ctx.png', 'cutout.png'):
                (Path(temp) / name).write_bytes(b'input-image')
            failure = types.SimpleNamespace(ok=False, status_code=503)
            success = types.SimpleNamespace(ok=True, json=lambda: {
                'data': [{'b64_json': base64.b64encode(b'png').decode()}] * 3})
            with patch.object(gpt.requests, 'post', side_effect=[failure, success]) as post:
                self.assertEqual(len(instance._images(temp, 'same exact mug instance', 3)), 3)
                self.assertEqual(post.call_args_list[0].kwargs['files'], post.call_args_list[1].kwargs['files'])
                self.assertEqual(post.call_args.kwargs['data']['n'], '3')
            with patch.object(gpt.requests, 'post', return_value=types.SimpleNamespace(
                    ok=True, json=lambda: {'data': [{'b64_json': 'cG5n'}]})):
                with self.assertRaises(RuntimeError):
                    instance._images(temp, 'same exact mug instance', 3)

    def test_failed_scene_crop_is_sent_as_third_image(self):
        instance = object.__new__(gpt.GPTImageInputs)
        instance.cfg = gpt.gpt_image_call({})
        instance.key = 'fake-key-for-tests'
        with tempfile.TemporaryDirectory() as temp:
            for name in ('ctx.png', 'cutout.png', 'reference.png'):
                (Path(temp) / name).write_bytes(name.encode())
            success = types.SimpleNamespace(ok=True, json=lambda: {'data': [{'b64_json': 'cG5n'}] * 3})
            with patch.object(gpt.requests, 'post', return_value=success) as post:
                instance._images(temp, 'use image 3 as failure reference', 3)
            files = post.call_args.kwargs['files']
            self.assertEqual([item[1][0] for item in files], ['ctx.png', 'cutout.png', 'reference.png'])
            self.assertEqual(files[2][1][1], b'reference.png')


if __name__ == '__main__':
    unittest.main()
