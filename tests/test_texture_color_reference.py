"""CPU regressions for stable color targets and pose-aware preview caches."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'our_method_test'))
from match_scene_texture_colors import (
    COLOR_MATCH_METHOD, color_match_ready, color_renders_ready, fit_gamma, scene_previews_ready,
)


class ColorReferenceTests(unittest.TestCase):
    def test_target_is_independent_of_render_brightness(self):
        rng = np.random.default_rng(7)
        reference = rng.integers(0, 256, (24, 24, 3), dtype=np.uint8)
        mask = np.ones((24, 24), bool)
        render_a = rng.integers(0, 256, reference.shape, dtype=np.uint8)
        render_b = np.clip(render_a.astype(float) * .4 + 120, 0, 255).astype(np.uint8)
        np.testing.assert_array_equal(fit_gamma(reference, render_a, mask)[1],
                                      fit_gamma(reference, render_b, mask)[1])

    def test_identical_images_need_no_color_change(self):
        image = np.random.default_rng(2).integers(0, 256, (24, 24, 3), dtype=np.uint8)
        np.testing.assert_allclose(fit_gamma(image, image, np.ones((24, 24), bool))[0], 1)

    def test_insufficient_overlap_is_rejected(self):
        with self.assertRaises(ValueError):
            fit_gamma(np.zeros((8, 8, 3), np.uint8), np.zeros((8, 8, 3), np.uint8),
                      np.ones((8, 8), bool))


class PoseCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.scene = self.root / 'step_3_output/scene_0/scene_0_info.json'
        self.scene.parent.mkdir(parents=True)
        self.scene.write_text(json.dumps({'objects': {'obj': {
            'category': 'thing', 'model': 'thing0', 'tf_from_cam': np.eye(4).tolist(),
        }}}))
        self.tex = self.root / 'sam3d_pool/og_dataset/objects/thing/thing0/usd/textures/thing0_albedo.png'
        self.tex.parent.mkdir(parents=True)
        cv2.imwrite(str(self.tex), np.zeros((8, 8, 3), np.uint8))
        self.config = self.root / 'config.yaml'
        self.config.write_text('pipeline:\n  TextureColorMatcher:\n    call:\n      enabled: true\n')
        report = self.root / 'color_match/report.json'
        report.parent.mkdir()
        report.write_text(json.dumps({
            'complete': True, 'objects': ['obj'], 'method': COLOR_MATCH_METHOD,
            'scene_sha256': hashlib.sha256(self.scene.read_bytes()).hexdigest(),
            'texture_sha256': {'obj': hashlib.sha256(self.tex.read_bytes()).hexdigest()},
        }))

    def make_file(self, relative, timestamp):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'preview fixture')
        os.utime(path, (timestamp, timestamp))
        return path

    def test_pose_change_invalidates_color_calibration(self):
        self.assertTrue(color_match_ready(self.root, self.config))
        scene = json.loads(self.scene.read_text())
        scene['objects']['obj']['tf_from_cam'][0][3] = .03
        self.scene.write_text(json.dumps(scene))
        self.assertFalse(color_match_ready(self.root, self.config))

    def test_pose_change_invalidates_composites_without_texture_change(self):
        os.utime(self.tex, (50, 50))
        os.utime(self.scene, (100, 100))
        paths = [self.make_file(p, 80) for p in
                 ['scene_render/twin.png', 'scene_bg/composite/composite_input.png']]
        self.assertFalse(color_renders_ready(self.root))
        for path in paths:
            os.utime(path, (200, 200))
        self.assertTrue(color_renders_ready(self.root))

    def test_all_orbit_frames_must_be_current(self):
        os.utime(self.tex, (50, 50))
        os.utime(self.scene, (100, 100))
        for p in ['scene_render/twin.png', 'step_3_output/scene_0/scene_0_visualization.png',
                  'step_3_output/scene_0/visualization_video.mp4']:
            self.make_file(p, 200)
        frames = [self.make_file(f'step_3_output/scene_0/scene_visualization/vis_frame_{i}.png', 200)
                  for i in range(110)]
        self.assertTrue(scene_previews_ready(self.root))
        os.utime(frames[0], (80, 80))
        self.assertFalse(scene_previews_ready(self.root))


if __name__ == '__main__':
    unittest.main()
