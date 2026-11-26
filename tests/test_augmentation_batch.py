"""No live VLM, SAM3, SAM3D, Depth or image generation calls."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


batch = load('batch_cpu', 'our_method/pipeline/augmentation_batch.py')
pose = load('pose_batch_cpu', 'our_method/pipeline/pose_augmentation.py')


class BatchTests(unittest.TestCase):
    def fixture(self, root):
        Image.fromarray(np.full((32, 32, 3), 100, np.uint8)).save(root / 'failed.png')
        rows = [{'이미지': 'failed.png', '추론 축': label, 'GT 축': 'F1 물체 변경'}
                for label in ('F1 물체 변경', 'F2 물체 색상', 'F3 물체 위치·자세', 'F4 배경 텍스처')]
        path = root / 'top1.json'
        path.write_text(json.dumps(rows, ensure_ascii=False))
        return {'enabled': True, 'output_dir': str(root / 'output'), 'pose': {'seed': 42}}, path, rows

    def test_map_by_semantics_and_reject_unrequested_axes(self):
        self.assertEqual(batch.inferred_factor('F4 배경 텍스처'), 'F5')
        self.assertEqual(batch.inferred_factor('F5 배경 텍스처'), 'F5')
        for label in ('F4 로봇 초기 상태', 'F6 조명 밝기', 'F7 해당 없음', 'F1', None):
            with self.assertRaises(ValueError):
                batch.inferred_factor(label)

    def test_gt_and_directory_factor_never_choose_the_augmentation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg, path, rows = self.fixture(root)
            before = deepcopy(cfg)
            plan = batch.plan_batch(cfg, path)
            self.assertEqual(plan['counts'], {'F1': 1, 'F2': 1, 'F3': 1, 'F5': 1})
            self.assertEqual(cfg, before)
            self.assertEqual(len({j['config']['output_dir'] for j in plan['jobs']}), 4)
            for row in rows:
                row['GT 축'] = 'F6 조명 밝기'
            path.write_text(json.dumps(rows, ensure_ascii=False))
            self.assertEqual(batch.plan_batch(cfg, path), plan)
            self.assertNotIn('GT 축', json.dumps(plan, ensure_ascii=False))
            self.assertEqual(plan['jobs'][1]['factor'], 'F2')
            plan['jobs'][0]['config']['pose']['seed'] = 7
            self.assertEqual(plan['jobs'][1]['config']['pose']['seed'], 42)

    def test_dry_run_and_off_never_call_generation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg, path, _ = self.fixture(root)
            runner = Mock(side_effect=AssertionError('must not run'))
            result = batch.run_batch(cfg, path, runner, dry_run=True)
            self.assertEqual(result['n_jobs'], 4)
            self.assertFalse((root / 'output').exists())
            self.assertFalse(batch.run_batch({'enabled': False}, 'does-not-exist', runner)['enabled'])
            runner.assert_not_called()

    def test_top2_generates_two_independent_jobs_per_image(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg, path, rows = self.fixture(root)
            for row in rows:
                row['추론 축'] = ['F1 물체 변경', 'F3 물체 위치·자세']
            path.write_text(json.dumps(rows))
            plan = batch.plan_batch(cfg, path)
            self.assertEqual(plan['n_jobs'], 2*len(rows))
            self.assertEqual(plan['counts'], {'F1':len(rows), 'F3':len(rows)})
            self.assertEqual(len({j['config']['output_dir'] for j in plan['jobs']}), 2*len(rows))
            self.assertEqual([j['rank'] for j in plan['jobs'][:2]], [1,2])

    def test_failure_is_journaled_and_other_jobs_continue(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg, path, _ = self.fixture(root)
            called = []
            def runner(config, api_key=None):
                called.append(config)
                if config['factor'] == 'F2':
                    raise ValueError('mock segmentation failure')
                return {'factor': config['factor'], 'scenes': ['new-scene.json']}
            result = batch.run_batch(cfg, path, runner)
            self.assertEqual(len(called), 4)
            self.assertFalse(result['complete'])
            self.assertEqual([r['status'] for r in result['results']], ['complete', 'failed', 'complete', 'complete'])
            self.assertEqual(json.loads((root / 'output/batch_manifest.json').read_text()), result)
            self.assertTrue(all(Path(c['reference_image']).is_file() for c in called))

    def test_invalid_list_is_rejected_before_any_job_executes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg, path, rows = self.fixture(root)
            runner = Mock()
            rows[-1]['추론 축'] = 'F6 조명 밝기'
            path.write_text(json.dumps(rows))
            with self.assertRaises(ValueError):
                batch.run_batch(cfg, path, runner)
            runner.assert_not_called()
            for indices in ([], [0, 0], [-1], [999]):
                with self.assertRaises(ValueError):
                    batch.plan_batch(cfg, path, indices)

    def test_reference_rgb_changes_job_cache_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg, path, _ = self.fixture(root)
            original = batch.plan_batch(cfg, path, [0])['jobs'][0]
            Image.fromarray(np.full((32, 32, 3), 150, np.uint8)).save(root / 'failed.png')
            changed = batch.plan_batch(cfg, path, [0])['jobs'][0]
            self.assertNotEqual(original['id'], changed['id'])


class ReferencePoseTests(unittest.TestCase):
    def test_reference_depth_drives_xy_without_using_vlm_yaw(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            mask = np.zeros((40, 40), np.uint8)
            mask[15:25, 10:20] = 255
            shifted = np.roll(mask, 4, axis=1)
            Image.fromarray(mask).save(root / 'obj_nonprojected_mask.png')
            Image.fromarray(shifted).save(root / 'target.png')
            (root / 'det.json').write_text(json.dumps({'segmentation_dir': str(root)}))
            T = np.eye(4)
            T[2, 3] = -1
            scene = {'cam_pose': [[0,0,0],[0,0,0,1]], 'objects': {'obj': {'tf_from_cam': T.tolist()}}}
            step = {'detected_categories': str(root / 'det.json')}
            ref = {'masks': {'obj': str(root / 'target.png')}, 'objects': [{'key': 'obj', 'yaw_delta_deg': 20}]}
            K = np.array([[20.,0,20],[0,20,20],[0,0,1]])
            transforms = pose.estimate_reference_poses(scene, ['obj'], step, ref, np.ones((40,40)), np.ones((40,40)), K)
            result = np.array(transforms['obj'])
            self.assertAlmostEqual(result[0,3], .2)
            self.assertAlmostEqual(result[1,3], 0)
            self.assertAlmostEqual(result[2,3], -1)
            self.assertAlmostEqual(np.degrees(np.arctan2(result[1,0], result[0,0])), 0)

    def test_variants_center_on_reference_pose_not_original_pose(self):
        from test_pose_background_augmentation import scene_fixture
        scene = scene_fixture()
        ref = np.eye(4)
        ref[:3,3] = [.3,.1,.05]
        sizes = {n: [.1,.1,.1] for n in scene['objects']}
        hull = np.array([[1,0,-1],[-1,0,-1],[0,1,-1],[0,-1,-1]])
        variants, report = pose.make_pose_variants(scene, ['task'], sizes, hull, {'reference_poses': {'task': ref.tolist()}})
        np.testing.assert_allclose(variants[0]['objects']['task']['tf_from_cam'], ref)
        self.assertTrue(report[0]['reference_conditioned'])
        for variant in variants[1:]:
            t = np.array(variant['objects']['task']['tf_from_cam'])
            self.assertLessEqual(np.linalg.norm(t[:2,3] - ref[:2,3]), .02 + 1e-10)


if __name__ == '__main__':
    unittest.main()
