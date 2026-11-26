"""CPU integration: mock only task selection / remote SAM3D; no live API calls."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


aug = load('augmentation_test', 'our_method/pipeline/augmentation.py')
gpt = load('gpt_test', 'our_method/pipeline/gpt_image_inputs.py')


def fixture():
    obj = {'category': 'mug', 'model': 'original', 'scale': [1, 1, 1],
           'bbox_extent': [0.1, 0.2, 0.3], 'tf_from_cam': np.eye(4).tolist(), 'mount': {'floor': True}}
    return {'cam_pose': [[0, 0, 1], [0, 0, 0, 1]], 'resolution': [100, 100],
            'robot': {'joints': [1, 2]}, 'background': 'existing.png',
            'objects': {'mug_0': deepcopy(obj), 'distractor_0': deepcopy(obj)}}


def candidate_rows():
    return [{'source_detection': 'mug_0', 'gpt_candidate_index': i, 'category': 'mug',
             'model': f'new{i}', 'extent': [0.2, 0.2, 0.2]} for i in range(3)]


def usd(pool, category, model):
    p = Path(pool) / 'og_dataset/objects' / category / model / 'usd' / f'{model}.usd'
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text('#usda 1.0')


class AugmentationTests(unittest.TestCase):
    def test_off_is_noop(self):
        with patch.object(aug, 'read_json', side_effect=AssertionError('read')), \
                patch.object(aug, 'select_task_objects', side_effect=AssertionError('paid call')):
            self.assertEqual(aug.run_augmentation({'enabled': False}), {'enabled': False, 'scenes': []})

    def test_selection_roles_and_invalid_ids(self):
        rows = {'objects': [{'name': 'milk', 'role': 'manipulated'},
                            {'name': 'basket', 'role': 'target'}, {'name': 'can', 'role': 'unrelated'}]}
        self.assertEqual(aug.validate_selection(rows, ['milk', 'basket', 'can'], ['manipulated']), ['milk'])
        self.assertEqual(aug.validate_selection(rows, ['milk', 'basket', 'can'], ['manipulated', 'target']), ['milk', 'basket'])
        with self.assertRaises(ValueError):
            aug.validate_selection(rows, ['wrong'], ['manipulated'])

    def test_replacement_preserves_scene_and_pose(self):
        original = fixture()
        snapshot = deepcopy(original)
        results = aug.make_variants(original, ['mug_0'], candidate_rows())
        self.assertEqual(original, snapshot)
        for i, result in enumerate(results):
            self.assertEqual(result['objects']['mug_0']['model'], f'new{i}')
            np.testing.assert_allclose(result['objects']['mug_0']['scale'], [0.5, 1, 1.5])
            restored = deepcopy(result)
            for key in ('category', 'model', 'scale'):
                restored['objects']['mug_0'][key] = original['objects']['mug_0'][key]
            self.assertEqual(restored, original)

    def test_incomplete_candidates_are_rejected(self):
        with self.assertRaises(ValueError):
            aug.make_variants(fixture(), ['mug_0'], candidate_rows()[:2])

    def test_factors_have_distinct_prompts(self):
        desc = {'name': 'mug', 'description': 'white ceramic mug'}
        f1 = gpt.generation_prompt(desc, 'object', 'F1')
        f2 = gpt.generation_prompt(desc, 'object', 'F2')
        self.assertIn('Reconstruct the EXACT object', f1)
        self.assertNotIn('Change its shape', f1)
        self.assertIn('Change ONLY color', f2)
        self.assertNotEqual(f1, f2)

    def test_f1_describes_segmented_first_scene_instead_of_source_asset(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            first = np.full((40, 40, 3), (200, 30, 10), np.uint8)
            mask = np.zeros((40, 40), np.uint8)
            mask[5:35, 12:28] = 255
            cv2.imwrite(str(root/'first.png'), first)
            cv2.imwrite(str(root/'mask.png'), mask)
            rgba = np.dstack([first, mask])
            instance = object.__new__(gpt.GPTImageInputs)
            instance.cfg = gpt.gpt_image_call({'gpt_image': {
                'augmentation_factor': 'F1', 'n_candidates': 1,
                'reference_image': str(root/'first.png'), 'reference_masks': {'mug_0': str(root/'mask.png')}}})
            instance.out_dir, instance.task = str(root/'generated'), 'move the mug'
            desc = {'name': 'actual first scene object', 'description': 'reference appearance'}
            with patch.object(instance, 'describe', return_value=desc) as describe, \
                    patch.object(instance, '_images', return_value=[cv2.imencode('.png', rgba)[1].tobytes()]):
                instance.one('mug_0', np.zeros_like(first), np.ones((40,40), bool), 'object', 'old source design',
                             desc={'name': 'source asset', 'description': 'wrong design'})
            self.assertTrue(np.array_equal(describe.call_args.args[1], first))
            self.assertTrue(np.array_equal(describe.call_args.args[2], mask > 127))

    def test_enabled_flow_both_factors(self):
        for factor in ('F1', 'F2'):
            with self.subTest(factor=factor), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                scene_path = root / 'source/scene.json'
                original = fixture()
                aug.write_json(scene_path, original)
                aug.write_json(root / 'det.json', {'names': ['mug_0', 'distractor_0'], 'phrases': ['mug', 'mug']})
                (root / 'rgb.png').touch()
                (root / 'inputs').mkdir()
                (root / 'inputs/camera_depth.npy').touch()
                (root / 'inputs/camera_info.json').touch()
                aug.write_json(root / 'extraction/step.json', {'detected_categories': str(root / 'det.json'), 'input_rgb': str(root / 'rgb.png')})
                usd(root / 'source_pool', 'mug', 'original')
                calls = []

                def generate(**kwargs):
                    calls.append(kwargs)
                    pool = kwargs['pool_root']
                    for row in candidate_rows():
                        usd(pool, row['category'], row['model'])
                    aug.write_json(Path(pool) / 'sam3d_assets.json', candidate_rows())
                    return pool

                fake = types.SimpleNamespace(SAM3DAssetGenerator=lambda: generate)
                cfg = {'enabled': True, 'factor': factor, 'instruction': 'move mug', 'scene': str(scene_path),
                       'step_1': str(root / 'extraction/step.json'), 'inputs_dir': str(root / 'inputs'),
                       'source_pool': str(root / 'source_pool'), 'output_dir': str(root / 'output')}
                with patch.object(aug, 'select_task_objects', return_value=['mug_0']), \
                        patch.dict(sys.modules, {'our_method.pipeline.gpt_image_inputs': gpt,
                                                 'our_method.pipeline.sam3d_asset_generation': fake}):
                    result = aug.run_augmentation(cfg, 'test-key')
                    again = aug.run_augmentation(cfg, 'test-key')
                self.assertEqual(result, again)  # symlink pool can be reopened safely
                self.assertEqual(calls[0]['gpt_image']['augmentation_factor'], factor)
                self.assertEqual(calls[0]['gpt_image']['n_candidates'], 3)
                self.assertTrue(calls[0]['model_prefix'].startswith('aug' + factor.lower()))
                self.assertEqual(aug.read_json(scene_path), original)
                self.assertEqual(len(result['scenes']), 3)
                for i, path in enumerate(result['scenes']):
                    output = aug.read_json(path)
                    self.assertEqual(output['objects']['distractor_0'], original['objects']['distractor_0'])
                    self.assertEqual(output['objects']['mug_0']['tf_from_cam'], original['objects']['mug_0']['tf_from_cam'])
                    self.assertEqual(output['objects']['mug_0']['model'], f'new{i}')
                    linked = Path(output['asset_pool_root']) / 'og_dataset/objects/mug' / f'new{i}'
                    self.assertTrue(linked.is_dir())

    def test_pose_and_background_dispatch_never_build_assets(self):
        for factor in ('F3', 'F5'):
            with self.subTest(factor=factor), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                scene = fixture()
                aug.write_json(root / 'source/scene.json', scene)
                aug.write_json(root / 'det.json', {'names': list(scene['objects']), 'phrases': ['mug', 'mug']})
                (root / 'rgb.png').touch()
                (root / 'inputs').mkdir()
                (root / 'inputs/camera_info.json').touch()
                aug.write_json(root / 'extraction/step.json', {
                    'detected_categories': str(root / 'det.json'), 'input_rgb': str(root / 'rgb.png')})
                usd(root / 'source_pool', 'mug', 'original')
                cfg = {'enabled': True, 'factor': factor, 'instruction': 'move mug',
                       'scene': str(root / 'source/scene.json'), 'step_1': str(root / 'extraction/step.json'),
                       'inputs_dir': str(root / 'inputs'), 'source_pool': str(root / 'source_pool'),
                       'output_dir': str(root / 'output')}
                from unittest.mock import Mock
                prepare = Mock(return_value=([deepcopy(scene)] * 3, [{'validated': True}]))
                generate = Mock(return_value=([deepcopy(scene)] * 3, [{'depth_changed': False}]))
                forbidden = Mock(side_effect=AssertionError('SAM3D must not run for F3/F5'))
                with patch.object(aug, 'select_task_objects', return_value=['mug_0']) as select, \
                        patch.dict(sys.modules, {
                            'our_method.pipeline.pose_augmentation': types.SimpleNamespace(prepare_pose_variants=prepare),
                            'our_method.pipeline.background_augmentation': types.SimpleNamespace(generate_background_variants=generate),
                            'our_method.pipeline.sam3d_asset_generation': types.SimpleNamespace(SAM3DAssetGenerator=forbidden)}):
                    result = aug.run_augmentation(cfg)
                self.assertEqual(len(result['scenes']), 3)
                self.assertEqual(prepare.call_count, int(factor == 'F3'))
                self.assertEqual(generate.call_count, int(factor == 'F5'))
                self.assertEqual(select.call_count, int(factor == 'F3'))
                forbidden.assert_not_called()


if __name__ == '__main__':
    unittest.main()
