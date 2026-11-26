"""CPU geometry/depth/background integration checks, no paid API or model download."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pose = load('pose_cpu_test', 'our_method/pipeline/pose_augmentation.py')
bg = load('background_cpu_test', 'our_method/pipeline/background_augmentation.py')


def scene_fixture():
    T = np.eye(4)
    T[:3, 3] = [0, 0, .05]
    other = T.copy()
    other[0, 3] = .8
    item = {'category': 'box', 'model': 'existing', 'scale': [1, 1, 1],
            'bbox_extent': [.1, .1, .1], 'tf_from_cam': T.tolist(), 'mount': {'floor': True}}
    distractor = deepcopy(item)
    distractor['tf_from_cam'] = other.tolist()
    return {'cam_pose': [[0, 0, 0], [0, 0, 0, 1]], 'robot': {'joints': [.5]},
            'background': 'unchanged', 'objects': {'task': item, 'other': distractor}}


class PoseTests(unittest.TestCase):
    def test_scale_is_robust_to_invalid_depth_and_outliers(self):
        gt = np.full((30, 30), 2.)
        prediction = gt / 4
        prediction[0] = 0
        prediction[1] = np.nan
        prediction[2:4] = 10
        corrected, report = pose.calibrate_depth(prediction, gt, np.ones_like(gt, bool))
        self.assertAlmostEqual(report['scale'], 4)
        self.assertLess(report['median_relative_error'], 1e-6)
        self.assertFalse(report['scene_scale_changed'])
        self.assertTrue(np.isnan(corrected[0]).all())
        np.testing.assert_allclose(corrected[4:], gt[4:])

    def test_calibration_rejects_bad_correspondences(self):
        with self.assertRaises(ValueError):
            pose.calibrate_depth(np.ones((10, 10)), np.ones((9, 10)), np.ones((10, 10)))
        with self.assertRaises(ValueError):
            pose.calibrate_depth(np.zeros((20, 20)), np.ones((20, 20)), np.ones((20, 20)))

    def test_same_view_workspace_is_in_scene_coordinates(self):
        K = np.array([[20, 0, 10], [0, 20, 10], [0, 0, 1]])
        cam = [[0, 0, 1], Rotation.from_euler('x', 180, degrees=True).as_quat().tolist()]
        equations = pose.workspace_from_depth(np.ones((21, 21)), np.ones((21, 21), bool), K, cam)
        self.assertTrue(np.all(equations[:, 2] < 0))
        self.assertTrue(np.any(np.array([2, 2]) @ equations[:, :2].T + equations[:, 2] > 0))

    def test_pose_changes_only_selected_transform(self):
        scene = scene_fixture()
        original = deepcopy(scene)
        bounds = np.array([[1, 0, -1], [-1, 0, -1], [0, 1, -1], [0, -1, -1]])
        sizes = {n: [.1, .1, .1] for n in scene['objects']}
        variants, reports = pose.make_pose_variants(scene, ['task'], sizes, bounds, {})
        self.assertEqual(scene, original)
        self.assertEqual(len(variants), 3)
        for variant in variants:
            T = np.array(variant['objects']['task']['tf_from_cam'])
            self.assertAlmostEqual(T[2, 3], .05)
            self.assertGreaterEqual(np.linalg.norm(T[:2, 3]), .03 - 1e-10)
            self.assertLessEqual(np.linalg.norm(T[:2, 3]), .10 + 1e-10)
            variant['objects']['task']['tf_from_cam'] = original['objects']['task']['tf_from_cam']
            self.assertEqual(variant, original)
        self.assertEqual(len(reports), 3)

    def test_pose_rejects_impossible_workspace_and_stacked_objects(self):
        scene = scene_fixture()
        sizes = {n: [.1, .1, .1] for n in scene['objects']}
        bounds = np.array([[1, 0, -.01], [-1, 0, -.01], [0, 1, -.01], [0, -1, -.01]])
        with self.assertRaises(RuntimeError):
            pose.make_pose_variants(scene, ['task'], sizes, bounds, {'max_trials': 5})
        with self.assertRaises(ValueError):
            pose.make_pose_variants(scene, ['task'], sizes, bounds, {}, {'task': {'objOnTop': ['child']}})


class BackgroundTests(unittest.TestCase):
    def test_generated_texture_uses_existing_depth_without_object_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'original'
            source.mkdir()
            rgb = np.full((16, 16, 3), 100, np.uint8)
            Image.fromarray(rgb).save(source / 'background_rgb.png')
            depth = np.ones((16, 16), np.float32)
            np.save(source / 'background_depth.npy', depth)
            (root / 'camera_info.json').write_text('{"intrinsics":{"matrix":[[10,0,8],[0,10,8],[0,0,1]],"image_width":16,"image_height":16}}')
            scene = scene_fixture()
            original = deepcopy(scene)
            edits = []

            def edit(rgb, mask, prompt, model, api_key=None):
                edits.append(prompt)
                return np.full_like(rgb, 120 + len(edits))

            mesh = load('mesh_cpu_test', 'our_method_test/background_mesh.py')
            editor = types.SimpleNamespace(inpaint=edit)
            def tool(name):
                return mesh if name == 'background_mesh' else editor
            cfg = {'source_dir': str(source), 'prompts': ['oak', 'stone', 'walnut']}
            with patch.object(bg, 'load_background_tool', side_effect=tool):
                variants, reports = bg.generate_background_variants(scene, root, root / 'out', cfg, 'fake-key')
                bg.generate_background_variants(scene, root, root / 'out', cfg, 'fake-key')
            self.assertEqual(len(edits), 3)  # second run uses generated texture cache
            self.assertEqual(scene, original)
            for i, variant in enumerate(variants):
                path = Path(variant.pop('background_dir'))
                mesh_dir = Path(variant.pop('background_mesh_dir'))
                self.assertEqual(variant, original)
                np.testing.assert_array_equal(np.load(path / 'background_depth.npy'), depth)
                self.assertEqual((path / 'background_depth.npy').read_bytes(), (source / 'background_depth.npy').read_bytes())
                np.testing.assert_array_equal(np.array(Image.open(path / 'background_rgb.png')), np.full_like(rgb, 121+i))
                self.assertGreater(len(np.load(mesh_dir / 'parts.npz')['input_faces']), 0)
            np.testing.assert_array_equal(np.array(Image.open(source / 'background_rgb.png')), rgb)
            self.assertTrue(all(not r['depth_changed'] for r in reports))


if __name__ == '__main__':
    unittest.main()
